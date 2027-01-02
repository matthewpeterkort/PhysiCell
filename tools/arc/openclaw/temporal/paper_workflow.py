"""Temporal's deterministic scheduler for a single paper study."""

import asyncio
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone

from temporalio import workflow
from temporalio.common import RetryPolicy

LABEL = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")
DOI = re.compile(r"(?:https://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[-._;()/:a-z0-9]+)\Z", re.I)
STUDY_FIELDS = ("allocation", "replies", "questions", "phase", "pending", "results",
                "decisions", "manager_metrics", "dispositions", "last_error", "inventory", "checkpoints",
                "adopted", "acceptance", "requirements", "invalidated", "primary_evidence")
ANALYSIS_ACTIVITIES = {
    "analysis", "archive", "release", "source", "review", "finding", "promote", "accept", "lookup_trial",
    "invalidate_evidence",
}


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def queue(allocation, role):
    return f"paper-{allocation}-{role}"


def affected_work(root, prerequisites):
    affected = {root}
    while True:
        added = {work for work, inputs in prerequisites.items() if affected.intersection(inputs)} - affected
        if not added:
            return affected
        affected.update(added)


def initial_source_routes(request):
    source = request["source"]
    match = DOI.fullmatch(source)
    doi = match[1].lower() if match else None
    routes = []
    if doi:
        routes.append({"method": "imported", "doi": doi})
        routes.extend({"method": "provider", "provider": provider, "index": index, "doi": doi}
                      for index in range(3) for provider in ("openalex", "crossref"))
    else:
        routes.append({"method": "direct", "url": source})
    routes.extend({"method": "discover", "provider": provider, "query": doi or request["title"], "doi": doi}
                  for provider in ("EuropePMC", "Crossref", "OpenAlex", "SemanticScholar") if doi or
                  provider != "SemanticScholar")
    return routes


@workflow.defn
class PaperStudy:
    @workflow.init
    def __init__(self, request: dict):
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
        self.checkpoints = {}
        self.adopted = None
        self.acceptance = None
        self.requirements = {}
        self.invalidated = {}
        self.invalidating = set()
        self.primary_evidence = "primary-source"
        checkpoint = request.get("checkpoint") or {}
        for field in STUDY_FIELDS:
            if field in checkpoint:
                setattr(self, field, checkpoint[field])
        self.drained = set(checkpoint.get("drained", []))

    @workflow.signal
    def attach(self, allocation: dict):
        if allocation["id"] in self.drained:
            return
        if self.allocation is None or allocation["epoch"] > self.allocation["epoch"]:
            self.allocation = allocation

    @workflow.signal
    def drain(self, allocation_id: str):
        self.drained.add(allocation_id)

    @workflow.update
    async def drain_and_checkpoint(self, allocation_id: str) -> dict:
        if allocation_id in self.checkpoints:
            return self.checkpoints[allocation_id]
        if self.allocation is None or self.allocation["id"] != allocation_id:
            return {"status": "allocation-ended", "allocation": allocation_id}
        self.drained.add(allocation_id)
        if not self.allocation.get("checkpoint"):
            return {"status": "drained", "allocation": allocation_id}
        await workflow.wait_condition(lambda: allocation_id in self.checkpoints or self.allocation["id"] != allocation_id)
        return self.checkpoints.get(allocation_id, {"status": "allocation-ended", "allocation": allocation_id})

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

    @workflow.update
    async def invalidate(self, correction: dict) -> dict:
        key, reason = correction.get("id"), correction.get("reason")
        if (not isinstance(key, str) or key not in self.results or not isinstance(reason, str)
                or not reason.strip() or len(reason) > 4000):
            return {"status": "invalid-request", "detail": "Name a completed work item and explain the correction"}
        if key in self.invalidated:
            return {"status": "invalidated", "affected": sorted(affected_work(key, self.requirements))}
        if not self.attached():
            return {"status": "allocation-ended", "detail": "An attached worker must persist the correction"}
        affected = affected_work(key, self.requirements)
        if affected & self.invalidating:
            return {"status": "correction-in-progress"}
        self.invalidating.update(affected)
        try:
            entries = [self.results[item]["evidence_entry"] for item in sorted(affected)
                       if item in self.results and self.results[item].get("evidence_entry")]
            runs = [(self.results[item].get("fact") or {})["evidence_entry"] for item in sorted(affected)
                    if self.results.get(item, {}).get("status") == "passed"
                    and (self.results[item].get("fact") or {}).get("evidence_entry")]
            result = await self.start(
                "invalidate_evidence", {"study_id": workflow.info().workflow_id, "reason": reason,
                                       "affected": sorted(affected), "reviews": entries, "runs": runs},
                self.allocation, 90,
            )
            if result["status"] != "invalidated":
                return result
            for work_id in sorted(affected):
                self.invalidated[work_id] = reason
                prior = self.results.get(work_id, {})
                self.results[work_id] = dict(prior, status="superseded", previous_status=prior.get("status"),
                                            detail=reason)
                self.dispositions.pop(work_id, None)
            if result.get("adopted"):
                self.adopted = result["adopted"]
            return result
        finally:
            self.invalidating.difference_update(affected)

    @workflow.query
    def progress(self) -> dict:
        return {
            "phase": self.phase,
            "allocation": self.allocation,
            "waiting_for_allocation": not self.attached(),
            "pending": {key: item["kind"] for key, item in self.pending.items()},
            "results": {key: item["status"] for key, item in self.results.items()},
            "errors": {key: item["detail"] for key, item in self.results.items() if item.get("detail")},
            "questions": {key: question for key, question in self.questions.items() if key not in self.replies},
            "decisions": len(self.decisions),
            "timing": {"manager": self.manager_metrics, "work": {
                key: item["metrics"] for key, item in self.results.items() if "metrics" in item}},
            "claim_inventory": self.inventory,
            "checkpoints": self.checkpoints,
            "adopted_candidate": self.adopted,
            "acceptance": self.acceptance,
            "superseded": self.invalidated,
            "primary_evidence": self.primary_evidence,
            "detail": self.last_error,
        }

    def attached(self):
        return self.allocation is not None and self.allocation["id"] not in self.drained

    def ready(self, item):
        inputs = self.requirements.get(item["id"], item.get("requires", []))
        return (item["id"] not in self.invalidated and item["id"] not in self.invalidating
                and not self.invalidating.intersection(inputs) and all(self.results.get(key, {}).get("status") in {
                       "passed", "reused", "reported", "reviewed", "finding", "discovered", "promoted"}
                   for key in inputs) and all(key in self.replies for key in item.get("needs_answers", [])))

    def record_source(self, route, result, routes, attempts):
        if result["status"] == "reported":
            self.results["primary-source"] = dict(result, attempts=attempts)
            return
        attempts.append({"route": route, "status": result["status"], "detail": result.get("detail")})
        if result["status"] == "no-candidate":
            routes[:] = [entry for entry in routes if not (
                entry["method"] == "provider" and entry.get("provider") == route.get("provider"))]
        if result["status"] == "discovered":
            urls = {entry["url"] for entry in routes if "url" in entry} | {
                entry["route"]["url"] for entry in attempts if "url" in entry["route"]}
            links = []
            for record in result["records"]:
                if not route.get("doi") and record["score"] < 0.9:
                    continue
                for url in record["fulltext"]:
                    if url not in urls:
                        links.append({"method": "direct", "url": url, "doi": record.get("doi")})
                        urls.add(url)
            routes[:0] = links[:3]
        if not routes:
            self.results["primary-source"] = {"status": "source-unavailable", "attempts": attempts}

    def admit(self, proposal):
        known = set(self.pending) | set(self.results)
        questions = set(self.questions) | {question["id"] for question in proposal["questions"]}
        for item in proposal["work"]:
            key = item["id"]
            if key in known:
                raise ValueError(f"Work ID {key} already exists")
            if not set(item["requires"]) <= known or not set(item["needs_answers"]) <= questions:
                raise ValueError(f"Work {key} references an unknown or unordered prerequisite")
            if set(item["requires"]).intersection(self.invalidated):
                raise ValueError(f"Work {key} references superseded evidence")
            if item["kind"] in {"review", "promote", "accept"} or "final" in item["payload"]:
                if self.results.get(self.primary_evidence, {}).get("status") != "reported":
                    raise ValueError(f"Work {key} needs a current verified primary source")
            known.add(key)
        for item in proposal["work"]:
            key = item["id"]
            self.pending[key] = item
            inputs = list(item["requires"])
            if item["kind"] in {"review", "promote", "accept"} or "final" in item["payload"]:
                inputs = list(dict.fromkeys([*inputs, self.primary_evidence]))
            self.requirements[key] = inputs
        for question in proposal["questions"]:
            self.questions.setdefault(question["id"], question)
        if proposal.get("inventory") is not None:
            self.inventory = proposal["inventory"]

    def start(self, kind, body, allocation, timeout, *, lane=None):
        role = "analysis" if kind in ANALYSIS_ACTIVITIES else "simulation" if kind == "prepare" else kind
        recovery = kind == "reconcile_gpu"
        return workflow.start_activity(
            kind, body, task_queue=queue(allocation["id"], lane or role),
            start_to_close_timeout=timedelta(seconds=timeout),
            schedule_to_close_timeout=timedelta(seconds=180 if recovery else 2 * timeout + 60),
            heartbeat_timeout=timedelta(seconds=45),
            retry_policy=RetryPolicy(initial_interval=timedelta(seconds=3 if recovery else 1),
                                     maximum_attempts=4 if recovery else 2),
            cancellation_type=workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
        )

    def start_checkpoint(self, study_id, allocation):
        return self.start("checkpoint", {"study_id": study_id, "allocation": allocation["id"]}, allocation, 210)

    def record_checkpoint(self, allocation_id, handle):
        try:
            result = handle.result()
        except (Exception, asyncio.CancelledError) as error:
            cause = getattr(error, "cause", None) or error
            result = {"status": "checkpoint-failed", "allocation": allocation_id, "detail": str(cause)}
        self.checkpoints[allocation_id] = result

    @workflow.run
    async def run(self, request: dict) -> dict:
        checkpoint = request.get("checkpoint") or {}
        request = {key: value for key, value in request.items() if key != "checkpoint"}
        work = {}
        prepared = checkpoint.get("prepared", {})
        unpublished = checkpoint.get("unpublished", {})
        checked_reuse = set(checkpoint.get("checked_reuse", []))
        recovering = set(checkpoint.get("recovering", []))
        redispatched = set(checkpoint.get("redispatched", []))
        initial_source = None
        checkout_backup = None
        backup_epoch = None
        source_epoch = None
        source_routes = checkpoint.get("source_routes", initial_source_routes(request))
        source_attempts = checkpoint.get("source_attempts", [])
        manager = None
        manager_epoch = None
        manager_lane = None
        decisions = checkpoint.get("turns", len(self.decisions))
        issued = set(checkpoint.get("issued", []))
        snapshot = checkpoint.get("evidence_snapshot")
        planning_retry = checkpoint.get("planning_retry", False)
        deadline = (datetime.fromisoformat(checkpoint["deadline"]) if checkpoint.get("deadline")
                    else workflow.now() + timedelta(seconds=request["budget_seconds"]))
        study_id = workflow.info().workflow_id
        while not self.cancelled and workflow.now() < deadline:
            completed = False
            rotating = workflow.info().is_continue_as_new_suggested()
            if self.attached() and self.allocation.get("expires_at", float("inf")) <= workflow.now().timestamp():
                self.drained.add(self.allocation["id"])
            epoch = self.allocation["id"] if self.attached() else None
            if checkout_backup is not None and checkout_backup.done():
                self.record_checkpoint(backup_epoch, checkout_backup)
                checkout_backup = None
            if initial_source is not None and not initial_source.done() and source_epoch != epoch:
                initial_source.cancel()
            if initial_source is not None and initial_source.done():
                try:
                    result = initial_source.result()
                except (Exception, asyncio.CancelledError) as error:
                    if source_epoch == epoch:
                        self.record_source(source_routes.pop(0), {"status": "unavailable", "detail": str(error)},
                                           source_routes, source_attempts)
                else:
                    self.record_source(source_routes.pop(0), result, source_routes, source_attempts)
                initial_source = None
            if (rotating and checkout_backup is None and initial_source is None and manager is None
                    and not work and workflow.all_handlers_finished()):
                state = {field: getattr(self, field) for field in STUDY_FIELDS}
                state.update(drained=sorted(self.drained), prepared=prepared, unpublished=unpublished,
                             checked_reuse=sorted(checked_reuse), recovering=sorted(recovering),
                             redispatched=sorted(redispatched),
                             source_routes=source_routes, source_attempts=source_attempts, turns=decisions,
                             issued=sorted(issued), evidence_snapshot=snapshot, planning_retry=planning_retry,
                             deadline=deadline.isoformat())
                workflow.continue_as_new(dict(request, checkpoint=state))
            if (not rotating and self.attached() and "primary-source" not in self.results
                    and initial_source is None and source_routes):
                bibliographic = {key: request[key] for key in ("title", "source")}
                initial_source = self.start("source", {"paper": bibliographic, "route": source_routes[0]},
                                            self.allocation, min(request["turn_timeout"], 180))
                source_epoch = epoch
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
                        if kind == "simulation":
                            result["status"] = "launch-unconfirmed"
                    if key in self.invalidated:
                        if kind == "simulation" and result.get("receipt"):
                            unpublished[key] = result["receipt"]
                        else:
                            self.pending.pop(key, None)
                            prepared.pop(key, None)
                            unpublished.pop(key, None)
                            recovering.discard(key)
                            checked_reuse.discard(key)
                        del work[key]
                        completed = True
                        continue
                    if kind in {"prepare", "prepare-cpu"} and result["status"] == "prepared":
                        prepared[key] = (active_epoch, result)
                        checked_reuse.discard(key)
                        del work[key]
                        completed = True
                        continue
                    if kind == "lookup_trial" and result["status"] == "cache-miss":
                        checked_reuse.add(key)
                        del work[key]
                        completed = True
                        continue
                    if kind == "simulation" and result["status"] == "reuse-required":
                        checked_reuse.discard(key)
                        del work[key]
                        completed = True
                        continue
                    if kind in {"simulation", "prepare"} and result["status"] == "launch-unconfirmed":
                        recovering.add(key)
                        del work[key]
                        completed = True
                        continue
                    if kind == "reconcile_gpu":
                        recovering.discard(key)
                        if result["status"] == "ready" and key not in redispatched:
                            redispatched.add(key)
                            del work[key]
                            completed = True
                            continue
                        if result["status"] == "reconciled":
                            result = result["result"]
                            kind = "simulation"
                        elif result["status"] == "ready":
                            result = {"status": "execution-error", "detail": "No GPU launch after one safe redispatch"}
                        else:
                            question = "gpu-recovery-" + identity([self.allocation["id"], key])[:16]
                            self.questions.setdefault(question, {
                                "id": question, "question": "Can you confirm the previous GPU attempt ended or attach a replacement allocation?",
                                "attempted": result.get("detail", "Temporal could not verify the terminal GPU receipt."),
                                "affected": [key],
                            })
                            result["status"] = "launch-unconfirmed"
                    if kind == "simulation" and result.get("receipt"):
                        unpublished[key] = result["receipt"]
                        del work[key]
                        completed = True
                        continue
                    self.results[key] = result
                    if (kind == "source" and result["status"] == "reported" and result.get("source_sha256")
                            and self.pending[key]["payload"].get("replacement_for") == self.primary_evidence
                            and self.primary_evidence in self.invalidated):
                        self.primary_evidence = key
                    if kind == "promote" and result["status"] == "promoted":
                        candidate = result["candidate"]
                        if self.adopted is None or self.adopted["generation"] < candidate["generation"]:
                            self.adopted = candidate
                    if kind == "accept" and result["status"] == "accepted":
                        self.acceptance = result
                    prepared.pop(key, None)
                    checked_reuse.discard(key)
                    redispatched.discard(key)
                    unpublished.pop(key, None)
                    self.pending.pop(key)
                    del work[key]
                    completed = True

            for key in list(self.pending):
                if key in self.invalidated and key not in work and key not in unpublished:
                    self.pending.pop(key)
                    prepared.pop(key, None)
                    recovering.discard(key)
                    checked_reuse.discard(key)

            if self.acceptance is not None:
                break
            if (checkout_backup is None and not self.attached() and initial_source is None and manager is None
                    and not work and self.allocation and self.allocation.get("checkpoint")
                    and self.allocation["id"] not in self.checkpoints):
                backup_epoch = self.allocation["id"]
                checkout_backup = self.start_checkpoint(study_id, self.allocation)

            if self.attached() and not rotating:
                allocation = self.allocation
                used = {role: sum(epoch == allocation["id"] and
                                  (active_role == role or role == "simulation" and active_role in {"prepare", "reconcile_gpu"}
                                   or role == "analysis" and active_role in ANALYSIS_ACTIVITIES | {"prepare-cpu"})
                                  for _, active_role, epoch in work.values())
                        for role in ("research", "shared-research", "simulation", "analysis")}
                limits = {"research": allocation["research"], "shared-research": allocation.get("shared_research", 0),
                          "simulation": allocation["simulation"], "analysis": allocation["analysis"]}
                if manager is not None and manager_epoch == allocation["id"] and manager_lane in used:
                    used[manager_lane] += 1
                evidence = identity([self.results, self.replies])
                decision_lane = ("manager" if allocation["reserved_manager"] else
                                 "research" if limits["research"] else "shared-research")
                if ("primary-source" in self.results and manager is None
                        and decisions < request["manager_turns"] and snapshot != evidence
                        and not (decision_lane == "shared-research" and used["simulation"])
                        and (decision_lane == "manager" or used[decision_lane] < limits[decision_lane])):
                    fresh = {key: result for key, result in self.results.items() if key not in self.dispositions}
                    manager = self.start("manager", {"study": request, "study_id": study_id,
                        "inventory": self.inventory, "evidence": fresh, "prior_decisions": self.decisions[-6:],
                        "primary_evidence": self.primary_evidence,
                        "adopted_candidate": self.adopted,
                        "question_answers": self.replies, "pending": list(self.pending),
                        "prior_work": list(self.results), "planning_feedback": self.last_error,
                        "turn": decisions}, allocation, request["turn_timeout"], lane=decision_lane)
                    manager_epoch = allocation["id"]
                    manager_lane = decision_lane
                    if decision_lane in used:
                        used[decision_lane] += 1
                    decisions += 1
                    snapshot = evidence
                ready_simulation = bool(recovering) or any(item["kind"] == "simulation" and key not in work and key not in unpublished
                                       and (key in prepared or item["payload"].get("check_engine") is True)
                                       and self.ready(item) and (key in issued or len(issued) < request["work_limit"])
                                       for key, item in self.pending.items())
                for key, item in self.pending.items():
                    kind = item["kind"]
                    publication = key in unpublished
                    saved_build = prepared.get(key)
                    built_here = saved_build is not None and saved_build[0] == allocation["id"]
                    recover = key in recovering
                    experiment = saved_build[1].get("experiment") if built_here else None
                    reusable = bool(experiment) and not any(item["payload"].get(field)
                                for field in ("fresh_reason", "regression_reason", "final"))
                    lookup = kind == "simulation" and not publication and not recover and reusable and key not in checked_reuse
                    cpu_build = (kind == "simulation" and not publication and not recover and not built_here
                                 and item["payload"].get("check_engine") is not True)
                    capacity = "analysis" if publication or lookup or cpu_build or kind in ANALYSIS_ACTIVITIES else kind
                    if (kind == "research" and used["research"] >= limits["research"]
                            and not ready_simulation and not used["simulation"]):
                        capacity = "shared-research"
                    if (key in work or key not in issued and len(issued) >= request["work_limit"]
                            or used[capacity] >= limits[capacity]
                            or capacity == "simulation" and used["shared-research"]
                            or capacity == "simulation" and recovering and not recover
                            or not publication and not self.ready(item)):
                        continue
                    if reusable and not lookup and not recover and not publication and any(
                            other != key and other in prepared and prepared[other][1].get("experiment") == experiment
                            and (active_kind in {"simulation", "archive", "reconcile_gpu"})
                            for other, (_, active_kind, _) in work.items()):
                        continue
                    argument = {"study": request, "study_id": study_id, "allocation": allocation["id"],
                                "work": item, "inputs": {dep: self.results[dep] for dep in item["requires"]},
                                "evidence_keys": self.requirements.get(key, item["requires"]),
                                "question_answers": {dep: self.replies[dep] for dep in item["needs_answers"]}}
                    duration = request["turn_timeout"] if kind == "research" else request["trial_timeout"]
                    step = kind
                    if publication:
                        argument["receipt"] = unpublished[key]
                        step = "archive"
                    elif recover:
                        step = "reconcile_gpu"
                        duration = 45
                    elif lookup:
                        step = "lookup_trial"
                        argument["prepared"] = saved_build[1]
                    elif kind == "simulation":
                        if built_here:
                            argument["prepared"] = saved_build[1]
                        else:
                            step = "prepare"
                            if "final" in item["payload"]:
                                argument["adopted"] = self.adopted
                                argument["source_sha256"] = self.results.get(self.primary_evidence, {}).get("source_sha256")
                    elif kind == "source":
                        argument = item["payload"]
                    handle = self.start(step, argument, allocation, duration, lane=capacity)
                    active_kind = "prepare-cpu" if cpu_build else capacity if capacity == "shared-research" else step
                    work[key] = (handle, active_kind, allocation["id"])
                    used[capacity] += 1
                    issued.add(key)

            outstanding = self.questions.keys() - self.replies.keys()
            if (not work and manager is None and not outstanding and not self.invalidating
                    and (len(issued) >= request["work_limit"]
                    or decisions >= request["manager_turns"])):
                self.last_error = "Study used its configured work or manager-turn budget"
                break
            if (self.attached() and not work and manager is None
                    and snapshot == identity([self.results, self.replies])
                    and not outstanding and not self.invalidating):
                self.last_error = self.last_error or "No eligible work or outstanding operator input was identified"
                break
            if completed:
                continue
            allocation = self.allocation
            attached = self.attached()
            replies = len(self.replies)
            invalidation_count = len(self.invalidated)
            in_progress_corrections = len(self.invalidating)
            wake_at = deadline
            if attached and allocation.get("expires_at"):
                wake_at = min(deadline, datetime.fromtimestamp(allocation["expires_at"], timezone.utc))
            try:
                await workflow.wait_condition(
                    lambda: self.cancelled or self.allocation != allocation or self.attached() != attached
                    or len(self.replies) != replies or len(self.invalidated) != invalidation_count
                    or len(self.invalidating) != in_progress_corrections
                    or (manager is not None and manager.done())
                    or (initial_source is not None and initial_source.done())
                    or (checkout_backup is not None and checkout_backup.done())
                    or any(handle.done() for handle, _, _ in work.values()),
                    timeout=wake_at - workflow.now(),
                )
            except TimeoutError:
                if workflow.now() >= deadline:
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
        if checkout_backup is not None:
            await workflow.wait_condition(checkout_backup.done)
            self.record_checkpoint(backup_epoch, checkout_backup)
        closing_allocation = self.allocation
        if (closing_allocation and closing_allocation.get("checkpoint")
                and closing_allocation["id"] not in self.checkpoints):
            checkout_backup = self.start_checkpoint(study_id, closing_allocation)
            await workflow.wait_condition(checkout_backup.done)
            self.record_checkpoint(closing_allocation["id"], checkout_backup)
        await workflow.wait_condition(workflow.all_handlers_finished)
        self.phase = "complete" if self.acceptance is not None else "stopped" if self.cancelled else "incomplete"
        return self.progress()
