"""Workflow checks with Temporal and stand-ins for the sandbox Activities."""

import asyncio
import unittest
from contextlib import AsyncExitStack

from temporalio import activity
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from paper_workflow import PaperStudy, affected_work, queue


class TestPaperStudy(unittest.IsolatedAsyncioTestCase):
    def test_measurement_correction_follows_evidence_dependencies(self):
        prerequisites = {"measure": ["run"], "review": ["measure"], "promote": ["review"],
                         "other-review": ["other-measure"]}
        self.assertEqual(affected_work("measure", prerequisites), {"measure", "review", "promote"})

    async def test_operator_answer_releases_only_its_dependency(self):
        release = asyncio.Event()
        seen = []

        @activity.defn(name="manager")
        async def manager(data: dict) -> dict:
            return {"summary": "Plan from evidence", "dispositions": {key: "used" for key in data["evidence"]},
                    "work": [
                        {"id": "independent", "kind": "research", "payload": {}, "requires": [], "needs_answers": []},
                        {"id": "dependent", "kind": "simulation", "payload": {}, "requires": ["independent"],
                         "needs_answers": ["methods"]},
                    ] if data["turn"] == 0 else [], "questions": [
                        {"id": "methods", "question": "Which supplement contains the methods?",
                         "attempted": "Checked DOI", "affected": ["dependent"]},
                    ] if data["turn"] == 0 else []}

        @activity.defn(name="research")
        async def research(data: dict) -> dict:
            seen.append(data["work"]["id"])
            return {"status": "reported"}

        @activity.defn(name="prepare")
        async def prepare(data: dict) -> dict:
            seen.append("prepare")
            self.assertEqual(data["question_answers"], {"methods": "Supplement A"})
            return {"status": "prepared", "identity": "checked-binary", "experiment": "trial-key"}

        @activity.defn(name="lookup_trial")
        async def lookup_trial(data: dict) -> dict:
            seen.append("lookup")
            self.assertEqual(data["prepared"]["experiment"], "trial-key")
            return {"status": "cache-miss"}

        @activity.defn(name="simulation")
        async def simulation(data: dict) -> dict:
            seen.append("simulation")
            self.assertEqual(data["prepared"]["identity"], "checked-binary")
            return {"status": "launch-unconfirmed"}

        @activity.defn(name="reconcile_gpu")
        async def reconcile_gpu(data: dict) -> dict:
            seen.append("reconcile")
            self.assertEqual(data["work"]["id"], "dependent")
            return {"status": "reconciled", "result": {"status": "passed", "receipt": "raw-run"}}

        @activity.defn(name="archive")
        async def archive(data: dict) -> dict:
            seen.append("archive")
            self.assertEqual(data["receipt"], "raw-run")
            release.set()
            return {"status": "passed"}

        @activity.defn(name="source")
        async def source(data: dict) -> dict:
            route = data["route"]
            seen.append(route["method"])
            if route["method"] == "imported":
                return {"status": "unavailable"}
            if route["provider"] == "openalex":
                return {"status": "no-candidate"}
            return {"status": "reported"}

        @activity.defn(name="checkpoint")
        async def checkpoint(data: dict) -> dict:
            seen.append("checkpoint")
            return {"status": "saved", "allocation": data["allocation"]}

        async with await WorkflowEnvironment.start_local() as env, AsyncExitStack() as stack:
            await stack.enter_async_context(Worker(env.client, task_queue=queue("example", "workflow"),
                                                   workflows=[PaperStudy]))
            await stack.enter_async_context(Worker(env.client, task_queue=queue("arc-1", "research"),
                                                   activities=[manager, research]))
            await stack.enter_async_context(Worker(env.client, task_queue=queue("arc-1", "analysis"),
                                                   activities=[source, archive, prepare, lookup_trial]))
            await stack.enter_async_context(Worker(env.client, task_queue=queue("arc-1", "simulation"),
                                                   activities=[simulation, reconcile_gpu]))
            await stack.enter_async_context(Worker(env.client, task_queue=queue("arc-1", "checkpoint"),
                                                   activities=[checkpoint]))
            handle = await env.client.start_workflow(PaperStudy.run,
                {"budget_seconds": 120, "manager_turns": 8, "work_limit": 8,
                 "turn_timeout": 60, "trial_timeout": 60, "source": "10.1234/example", "title": "Example paper"},
                id="example", task_queue=queue("example", "workflow"))
            await handle.signal(PaperStudy.attach, {"id": "arc-1", "epoch": 1, "reserved_manager": False,
                                                   "research": 2, "analysis": 1, "simulation": 1, "checkpoint": True})
            async with asyncio.timeout(20):
                while not (await handle.query(PaperStudy.progress))["questions"] or "independent" not in seen:
                    await asyncio.sleep(.05)
                self.assertEqual(seen, ["imported", "provider", "provider", "independent"])
                self.assertEqual(await handle.execute_update(PaperStudy.answer,
                    {"id": "methods", "answer": "Supplement A"}), {"accepted": True, "id": "methods"})
                await release.wait()
                result = await handle.result()
            self.assertEqual(result["results"],
                             {"primary-source": "reported", "independent": "reported", "dependent": "passed"})
            self.assertEqual(seen, ["imported", "provider", "provider", "independent",
                                    "prepare", "lookup", "simulation", "reconcile", "archive", "checkpoint"])
            self.assertFalse(result["questions"])
            self.assertEqual(result["checkpoints"]["arc-1"]["status"], "saved")

    async def test_simulation_preserves_dedicated_inference_capacity(self):
        dedicated = asyncio.Event()
        shared = asyncio.Event()
        seen = []

        @activity.defn(name="manager")
        async def manager(data: dict) -> dict:
            work = [{"id": key, "kind": kind, "payload": payload, "requires": [], "needs_answers": []}
                    for key, kind, payload in (("gpu", "simulation", {"check_engine": True}),
                                                ("dedicated", "research", {}), ("shared", "research", {}))]
            return {"summary": "One simulation and two investigations",
                    "dispositions": {key: "used" for key in data["evidence"]},
                    "questions": [], "work": work if data["turn"] == 0 else []}

        @activity.defn(name="research")
        async def research(data: dict) -> dict:
            if data["work"]["id"] == "dedicated":
                dedicated.set()
                await shared.wait()
            else:
                seen.append("shared")
                shared.set()
            return {"status": "reported"}

        @activity.defn(name="prepare")
        async def prepare(_: dict) -> dict:
            return {"status": "prepared"}

        @activity.defn(name="simulation")
        async def simulation(_: dict) -> dict:
            await dedicated.wait()
            seen.append("simulation")
            return {"status": "passed"}

        @activity.defn(name="source")
        async def source(_: dict) -> dict:
            return {"status": "reported"}

        async with await WorkflowEnvironment.start_local() as env, AsyncExitStack() as stack:
            await stack.enter_async_context(Worker(env.client, task_queue=queue("example", "workflow"),
                                                   workflows=[PaperStudy]))
            for role, activities in (("manager", [manager]), ("research", [research]),
                                     ("shared-research", [research]), ("analysis", [source]),
                                     ("simulation", [prepare, simulation])):
                await stack.enter_async_context(Worker(env.client, task_queue=queue("arc-1", role),
                                                       activities=activities))
            handle = await env.client.start_workflow(PaperStudy.run,
                {"budget_seconds": 120, "manager_turns": 8, "work_limit": 8, "turn_timeout": 60,
                 "trial_timeout": 60, "source": "10.1234/example", "title": "Example paper"},
                id="example", task_queue=queue("example", "workflow"))
            await handle.signal(PaperStudy.attach, {"id": "arc-1", "epoch": 1, "reserved_manager": True,
                                                   "research": 1, "shared_research": 1, "analysis": 1,
                                                   "simulation": 1})
            async with asyncio.timeout(20):
                await handle.result()
            self.assertEqual(seen, ["simulation", "shared"])


if __name__ == "__main__":
    unittest.main()
