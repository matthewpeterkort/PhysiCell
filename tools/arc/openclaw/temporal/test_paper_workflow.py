"""Workflow checks with Temporal and stand-ins for the sandbox Activities."""

import asyncio
import unittest
from contextlib import AsyncExitStack

from temporalio import activity
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from paper_workflow import PaperStudy, queue


class TestPaperStudy(unittest.IsolatedAsyncioTestCase):
    async def test_operator_answer_releases_only_its_dependency(self):
        release = asyncio.Event()
        seen = []

        @activity.defn(name="manager")
        async def manager(data: dict) -> dict:
            return {"summary": "Plan from evidence", "dispositions": {key: "used" for key in data["evidence"]},
                    "work": [
                        {"id": "independent", "kind": "research", "payload": {}, "requires": [], "needs_answers": []},
                        {"id": "dependent", "kind": "research", "payload": {}, "requires": ["independent"],
                         "needs_answers": ["methods"]},
                    ] if data["turn"] == 0 else [], "questions": [
                        {"id": "methods", "question": "Which supplement contains the methods?",
                         "attempted": "Checked DOI", "affected": ["dependent"]},
                    ] if data["turn"] == 0 else []}

        @activity.defn(name="research")
        async def research(data: dict) -> dict:
            seen.append(data["work"]["id"])
            if data["work"]["id"] == "dependent":
                self.assertEqual(data["question_answers"], {"methods": "Supplement A"})
                release.set()
            return {"status": "reported"}

        @activity.defn(name="source")
        async def source(data: dict) -> dict:
            return {"status": "reported"}

        async with await WorkflowEnvironment.start_local() as env, AsyncExitStack() as stack:
            await stack.enter_async_context(Worker(env.client, task_queue=queue("example", "workflow"),
                                                   workflows=[PaperStudy]))
            await stack.enter_async_context(Worker(env.client, task_queue=queue("arc-1", "research"),
                                                   activities=[manager, research]))
            await stack.enter_async_context(Worker(env.client, task_queue=queue("arc-1", "analysis"),
                                                   activities=[source]))
            handle = await env.client.start_workflow(PaperStudy.run,
                {"budget_seconds": 120, "manager_turns": 8, "work_limit": 8,
                 "turn_timeout": 60, "trial_timeout": 60}, id="example", task_queue=queue("example", "workflow"))
            await handle.signal(PaperStudy.attach, {"id": "arc-1", "epoch": 1, "reserved_manager": False,
                                                   "research": 2, "analysis": 1, "simulation": 1})
            async with asyncio.timeout(20):
                while not (await handle.query(PaperStudy.progress))["questions"] or not seen:
                    await asyncio.sleep(.05)
                self.assertEqual(seen, ["independent"])
                self.assertEqual(await handle.execute_update(PaperStudy.answer,
                    {"id": "methods", "answer": "Supplement A"}), {"accepted": True, "id": "methods"})
                await release.wait()
                result = await handle.result()
            self.assertEqual(result["results"],
                             {"primary-source": "reported", "independent": "reported", "dependent": "reported"})
            self.assertFalse(result["questions"])


if __name__ == "__main__":
    unittest.main()
