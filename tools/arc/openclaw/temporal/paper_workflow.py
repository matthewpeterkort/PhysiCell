"""Temporal's deterministic scheduler for a single paper study."""

import asyncio
import hashlib
import json
import re
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

LABEL = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def queue(allocation, role):
    return f"paper-{allocation}-{role}"


@workflow.defn
class PaperStudy:
    def __init__(self):
        self.allocation = None
        self.drained = set()
        self.replies = {}
        self.questions = {}
        self.cancelled = False
        self.phase = "intake"
        self.pending = {}
        self.results = {}
        self.decisions = []
        self.manager_metrics = []
        self.dispositions = {}
        self.last_error = None
        self.inventory = None

    @workflow.signal
    def attach(self, allocation: dict):
        if allocation["id"] in self.drained:
            return
        if self.allocation is None or allocation["epoch"] > self.allocation["epoch"]:
            self.allocation = allocation

    @workflow.signal
    def drain(self, allocation_id: str):
        self.drained.add(allocation_id)

    @workflow.signal
    def stop(self):
        self.cancelled = True

    @workflow.update
    def answer(self, reply: dict) -> dict:
        key = reply.get("id")
        value = reply.get("answer")
        if (key not in self.questions or not isinstance(value, str)
                or not value.strip() or len(value) > 4000):
            return {"accepted": False, "reason": "Provide an open question ID and a nonempty answer"}
        if key in self.replies:
            return {"accepted": self.replies[key] == value, "id": key}
        self.replies[key] = value
        return {"accepted": True, "id": key}

    @workflow.query
    def progress(self) -> dict:
        return {
            "phase": self.phase,
            "allocation": self.allocation,
            "waiting_for_allocation": not self.attached(),
            "pending": {key: item["kind"] for key, item in self.pending.items()},
            "results": {key: item["status"] for key, item in self.results.items()},
            "questions": {key: question for key, question in self.questions.items() if key not in self.replies},
            "decisions": len(self.decisions),
            "timing": {"manager": self.manager_metrics, "work": {
                key: item["metrics"] for key, item in self.results.items() if "metrics" in item}},
            "claim_inventory": self.inventory,
            "detail": self.last_error,
        }

    def attached(self):
        return self.allocation is not None and self.allocation["id"] not in self.drained

    def ready(self, item):
        return all(self.results.get(key, {}).get("status") in {"passed", "reused", "reported"}
                   for key in item.get("requires", [])) and all(
                       key in self.replies for key in item.get("needs_answers", []))

    def admit(self, proposal):
        known = set(self.pending) | set(self.results)
        questions = set(self.questions) | {question["id"] for question in proposal["questions"]}
        for item in proposal["work"]:
            key = item["id"]
            if key in known:
                raise ValueError(f"Work ID {key} already exists")
            if not set(item["requires"]) <= known or not set(item["needs_answers"]) <= questions:
                raise ValueError(f"Work {key} references an unknown or unordered prerequisite")
            known.add(key)
        for item in proposal["work"]:
            self.pending[item["id"]] = item
        for question in proposal["questions"]:
            self.questions.setdefault(question["id"], question)
        if proposal.get("inventory") is not None:
            self.inventory = proposal["inventory"]

    def start(self, kind, body, allocation, timeout):
        role = {"source": "analysis", "prepare": "simulation", "archive": "analysis",
                "release": "analysis"}.get(kind, kind)
        if kind == "manager" and not allocation["reserved_manager"]:
            role = "research"
        return workflow.start_activity(
            kind, body, task_queue=queue(allocation["id"], role),
            start_to_close_timeout=timedelta(seconds=timeout),
            schedule_to_close_timeout=timedelta(seconds=2 * timeout + 60),
            heartbeat_timeout=timedelta(seconds=45),
            retry_policy=RetryPolicy(maximum_attempts=2),
            cancellation_type=workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
        )

    @workflow.run
    async def run(self, request: dict) -> dict:
        work = {}
        prepared = {}
        unpublished = {}
        initial_source = None
        manager = None
        manager_epoch = None
        decisions = 0
        issued = set()
        snapshot = None
        planning_retry = False
        deadline = workflow.now() + timedelta(seconds=request["budget_seconds"])
        study_id = workflow.info().workflow_id
        while not self.cancelled and workflow.now() < deadline:
            completed = False
            epoch = self.allocation["id"] if self.attached() else None
            if initial_source is not None and initial_source.done():
                try:
                    self.results["primary-source"] = initial_source.result()
                except (Exception, asyncio.CancelledError) as error:
                    self.results["primary-source"] = {"status": "source-unavailable", "detail": str(error)}
                initial_source = None
            if self.attached() and "primary-source" not in self.results and initial_source is None:
                initial_source = self.start("source", request, self.allocation, min(request["turn_timeout"], 300))
            if manager is not None and not manager.done() and manager_epoch != epoch:
                manager.cancel()
            for handle, _, active_epoch in work.values():
                if not handle.done() and active_epoch != epoch:
                    handle.cancel()
            if manager is not None and manager.done():
                try:
                    decision = manager.result()
                    self.admit(decision)
                    self.dispositions.update(decision["dispositions"])
                    self.decisions.append(decision["summary"])
                    self.manager_metrics.append(decision.get("metrics", {}))
                    self.phase = "research"
                    self.last_error = None
                    planning_retry = False
                except (Exception, asyncio.CancelledError) as error:
                    self.last_error = f"Manager turn failed: {error}"
                    if manager_epoch != epoch or not planning_retry:
                        snapshot = None
                        planning_retry = manager_epoch == epoch
                manager = None
                completed = True

            for key, (handle, kind, active_epoch) in list(work.items()):
                if handle.done():
                    try:
                        result = handle.result()
                    except (Exception, asyncio.CancelledError) as error:
                        result = {"status": "execution-error", "detail": str(error)}
                        if kind != "simulation" and active_epoch != epoch:
                            del work[key]
                            completed = True
                            continue
                    if kind == "prepare" and result["status"] == "prepared":
                        prepared[key] = (active_epoch, result)
                        del work[key]
                        completed = True
                        continue
                    if kind == "simulation" and result.get("receipt"):
                        unpublished[key] = result["receipt"]
                        del work[key]
                        completed = True
                        continue
                    self.results[key] = result
                    prepared.pop(key, None)
                    unpublished.pop(key, None)
                    self.pending.pop(key)
                    del work[key]
                    completed = True

            if self.attached():
                allocation = self.allocation
                used = {role: sum(epoch == allocation["id"] and
                                  (active_role == role or role == "simulation" and active_role == "prepare"
                                   or role == "analysis" and active_role in {"release", "archive"})
                                  for _, active_role, epoch in work.values())
                        for role in ("research", "simulation", "analysis")}
                evidence = identity([self.results, self.replies])
                shared = allocation.get("share_gpu", False)
                if (initial_source is None and manager is None and decisions < request["manager_turns"] and snapshot != evidence
                        and not (shared and used["simulation"])
                        and (allocation["reserved_manager"] or used["research"] < allocation["research"])):
                    fresh = {key: result for key, result in self.results.items() if key not in self.dispositions}
                    manager = self.start("manager", {"study": request, "study_id": study_id,
                        "inventory": self.inventory, "evidence": fresh, "prior_decisions": self.decisions[-6:],
                        "question_answers": self.replies, "pending": list(self.pending),
                        "prior_work": list(self.results), "planning_feedback": self.last_error,
                        "turn": decisions}, allocation, request["turn_timeout"])
                    manager_epoch = allocation["id"]
                    decisions += 1
                    snapshot = evidence
                if manager is not None and not allocation["reserved_manager"]:
                    used["research"] += 1

                for key, item in self.pending.items():
                    kind = item["kind"]
                    publication = key in unpublished
                    capacity = "analysis" if publication or kind == "release" else kind
                    saved_build = prepared.get(key)
                    continuation = publication or saved_build is not None and saved_build[0] == allocation["id"]
                    if (key in work or key not in issued and len(issued) >= request["work_limit"]
                            or used[capacity] >= allocation[capacity]
                            or shared and kind == "research" and used["simulation"]
                            or shared and capacity == "simulation" and used["research"]
                            or not self.ready(item)):
                        continue
                    argument = {"study": request, "study_id": study_id, "allocation": allocation["id"],
                                "work": item, "inputs": {dep: self.results[dep] for dep in item["requires"]},
                                "question_answers": {dep: self.replies[dep] for dep in item["needs_answers"]}}
                    duration = request["turn_timeout"] if kind == "research" else request["trial_timeout"]
                    step = kind
                    if publication:
                        argument["receipt"] = unpublished[key]
                        step = "archive"
                    elif kind == "simulation":
                        if continuation:
                            argument["prepared"] = saved_build[1]
                        else:
                            step = "prepare"
                    handle = self.start(step, argument, allocation, duration)
                    work[key] = (handle, step, allocation["id"])
                    used[capacity] += 1
                    issued.add(key)

            if (not work and manager is None and (len(issued) >= request["work_limit"]
                    or decisions >= request["manager_turns"])):
                self.last_error = "Study used its configured work or manager-turn budget"
                break
            if (self.attached() and not work and manager is None
                    and snapshot == identity([self.results, self.replies])
                    and not (self.questions.keys() - self.replies.keys())):
                self.last_error = self.last_error or "No eligible work or outstanding operator input was identified"
                break
            if completed:
                continue
            allocation = self.allocation
            attached = self.attached()
            replies = len(self.replies)
            try:
                await workflow.wait_condition(
                    lambda: self.cancelled or self.allocation != allocation or self.attached() != attached
                    or len(self.replies) != replies or (manager is not None and manager.done())
                    or (initial_source is not None and initial_source.done())
                    or any(handle.done() for handle, _, _ in work.values()),
                    timeout=deadline - workflow.now(),
                )
            except TimeoutError:
                self.last_error = "Study wall-clock budget expired"
                break

        active = [handle for handle, _, _ in work.values()]
        if manager is not None:
            active.append(manager)
        if initial_source is not None:
            active.append(initial_source)
        for handle in active:
            handle.cancel()
        if active:
            await workflow.wait_condition(lambda: all(handle.done() for handle in active))
        self.phase = "stopped" if self.cancelled else "incomplete"
        return self.progress()
