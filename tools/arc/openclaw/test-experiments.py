"""Migration, delivery, identity and outcome tests using real SQLite and private Git refs."""
from contextlib import closing
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from experiment_plan import (admit_planned_run, admit_proposals, arrange_queue, attach_inventory,
                             engine_investigation, evidence_error, experiment_id, request_batch)
from experiment_store import ExperimentStore


def task(name, **extra):
    return dict(id=name, benchmark="curve", decision="Check " + name, criterion="Measure the difference",
                next_action="Compute", **extra)


def queue():
    return dict(ready=[], active=None, deferred={}, decided={}, evidence_names={}, last_decision=None,
                wake=None, reviewed_prior_regressions=True)


def event(*proposals):
    return dict(goal=1, queue=dict(version=2, proposals=list(proposals)),
                benchmarks=dict(states={"curve": "open"}))


class StoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = ExperimentStore(self.root)
        self.work = queue()
        self.state = dict(session_id="original", session_key="agent:main:one", work_queue=self.work,
                          run_id="delivery-1", payload={"idempotencyKey": "delivery-1"},
                          needs_send=True, sent_at=7, brief={"id": "pilot"})

    def test_status_separates_completed_runs_from_scientific_movement(self):
        for name, timestamp in (("old", 1), ("earlier", 90000), ("recent", 99000)):
            self.work["decided"][name] = task(name, decided_at=timestamp, evidence=dict(entry=name),
                panel_change=dict(status="unchanged"), verdict="ruled out", receipts={"one": dict(
                    status="completed", finished=timestamp, runs=[dict(status="passed"), dict(status="reused")])})
        self.work["decided"]["earlier"].update(
            panel_change=dict(status="improved", entered=1), engine_trial=dict(run="earlier"),
            comparison=dict(direction="closer"))
        self.store.save(self.state)
        progress = self.store.progress(now=100000)
        hour, day = progress["last_hour"], progress["last_24h"]
        self.assertEqual((day["completed_batches"], day["fresh_runs_in_batches"]), (2, 2))
        self.assertEqual((day["tested_engine_changes"], day["closer_engine_trials"]), (1, 1))
        self.assertEqual((day["archived_decisions"], day["points_entered_tolerance"]), (2, 1))
        self.assertEqual((hour["completed_batches"], hour["unchanged_panels"], hour["improved_panels"]), (1, 1, 0))
        self.assertEqual(self.store.load()["generation"], 1)

    def test_restart_uses_database_and_same_outbox(self):
        self.work["active"] = task("pilot")
        self.work["ready"] = [task("next", requires=["pilot"])]
        self.store.save(self.state)
        self.assertEqual(self.store.load(), self.state)
        self.assertEqual(self.store.path.stat().st_mode & 0o777, 0o600)
        loaded = self.store.load()
        loaded["needs_send"] = False
        self.store.save(loaded)
        with closing(self.store.connect(readonly=True)) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
            self.assertEqual(db.execute("SELECT run_id,pending FROM deliveries").fetchall(), [("delivery-1", 0)])
            self.assertEqual(db.execute("SELECT owner,target FROM prerequisites").fetchall(), [("next", "pilot")])
        with self.assertRaisesRegex(ValueError, "stale"):
            self.store.save(self.state)
        self.assertEqual(self.store.load(), loaded)

    def test_rollback_at_boundary_preserves_previous_generation_and_batch(self):
        self.work["active"] = task("pilot")
        self.work["batch"] = dict(id="pilot", batch="trial", configs=["first.yaml"])
        self.store.save(self.state)
        original = self.store.load()
        self.work["ready"] = [task("next")]
        self.work["batch"]["configs"] = ["different.yaml"]
        with self.assertRaisesRegex(ValueError, "different request"):
            self.store.save(self.state)
        self.assertEqual(self.store.load(), original)
        original["work_queue"]["active"]["receipts"] = {
            "trial": dict(batch="trial", status="completed", path="result.json", evidence_entry="private")}
        original["work_queue"].pop("batch")
        item = original["work_queue"].pop("active")
        item.update(dependency="independent.csv", dependency_kind="file", dependency_stamp=0)
        original["work_queue"].update(active=None, deferred={"pilot": item})
        self.store.save(original)
        self.assertEqual(self.store.load(), original)
        with closing(self.store.connect(readonly=True)) as db:
            self.assertEqual(db.execute("SELECT status, evidence_entry FROM batches").fetchall(),
                             [("completed", "private")])
            self.assertEqual(db.execute("SELECT phase FROM transitions ORDER BY sequence").fetchall(),
                             [("active",), ("waiting",)])
            self.assertEqual(db.execute("SELECT count(*) FROM conclusions").fetchone(), (0,))

    def test_rejected_preflight_can_be_fixed_without_replacing_a_run(self):
        active = self.work["active"] = task("pilot")
        before = self.work["batch"] = dict(id="pilot", batch="retry", configs=["missing.yaml"])
        self.store.save(self.state)
        active["rejected_request"] = self.work.pop("batch")
        self.store.save(self.state)
        corrected = self.work["batch"] = dict(before, configs=["real.yaml"])
        self.store.save(self.state)
        with closing(self.store.connect(readonly=True)) as db:
            status, raw = db.execute("SELECT status, request FROM batches").fetchone()
            self.assertEqual((status, json.loads(raw)), ("pending", corrected))
        self.work["batch"] = before
        with self.assertRaisesRegex(ValueError, "different request"):
            self.store.save(self.state)
        self.assertEqual(self.store.load()["work_queue"]["batch"], corrected)

    def test_distinct_verified_inputs_can_motivate_an_alternative_engine_test(self):
        score = dict(largest_gap="condition", error_pct=20, measured=1)
        view = dict(benchmarks=dict(states={"curve": "open"}, scores={"curve": score}),
                    latest_binary="binary", engine_source="source")

        def finding(label, fingerprint):
            run = dict(status="passed", experiment=fingerprint, binary="binary")
            receipt = dict(evidence_entry=label, status="completed", runs=[run])
            self.work["decided"][label] = task(label, verdict="Still out of tolerance",
                                               baseline_source="source", evidence=dict(entry=label),
                                               score_before=score, score_after=score,
                                               artifacts={}, receipts={"trial": receipt})
            return run

        for label in ("a", "b", "c"):
            finding(label, label)
        old = engine_investigation(self.work, view)
        self.work["deferred"][old["id"]] = dict(old, reason="No independent input", dependency="paper.pdf")
        self.assertIsNone(engine_investigation(self.work, view))
        finding("d", "new-1")
        finding("intervening-replay", "a")
        finding("e", "new-2")
        last = finding("f", "b")
        self.assertIsNone(engine_investigation(self.work, view))
        last.update(experiment="new-3", status="reused")
        self.assertIsNone(engine_investigation(self.work, view))
        last.update(status="passed", binary="stale")
        self.assertIsNone(engine_investigation(self.work, view))
        last["binary"] = "binary"
        followup = engine_investigation(self.work, view)
        self.assertNotEqual(followup["id"], old["id"])
        self.assertEqual(followup["previous_test"]["id"], old["id"])
        self.assertEqual([row["id"] for row in followup["prior_findings"]], ["d", "e", "f"])
        self.work["deferred"][followup["id"]] = followup
        self.assertIsNone(engine_investigation(self.work, view))

    def test_invalid_producer_cannot_park_other_proposals(self):
        source = task("source")
        del source["criterion"]
        current = event(task("analysis", requires=["experiment"]),
                        task("experiment", requires=["source"]), source, task("independent"))
        result = admit_proposals(self.work, current, {}, current["benchmarks"]["states"])
        self.assertEqual([item["id"] for item in self.work["ready"]], ["independent"])
        self.assertEqual(len(result["reasons"]), 3)
        request = dict(id="extra", benchmark="curve", status="run", next_action="Measure",
                       requires=["source"], configs=["model.yaml"])
        admit_planned_run(self.work, dict(update=request), current["benchmarks"]["states"])
        self.assertEqual([item["id"] for item in self.work["ready"]], ["independent"])

    def test_independent_request_is_durable_before_rpc_and_immutable_until_rejoined(self):
        with patch.dict(os.environ, ARC_OPENCLAW_BASE=str(self.root)):
            script = runpy.run_path(str(Path(__file__).with_name("visible-work-loop.py")))
        self.work["active"] = dict(task("lead"), benchmark="other")
        update = dict(id="test", benchmark="curve", status="run", next_action="Measure", configs=["first.yaml"])
        self.state["event"] = dict(event(), queue=dict(update=update))
        launch = script["launch_independent_batch"]
        sent = []

        def send(*args, **kwargs):
            with closing(self.store.connect(readonly=True)) as db:
                row = db.execute("SELECT request,status FROM batches WHERE experiment='test'").fetchone()
            self.assertEqual((json.loads(row[0]), row[1]), (json.loads(args[2]), "pending"))
            sent.append(json.loads(args[2]))
            if len(sent) == 1:
                raise TimeoutError("reply lost")
            return {"status": "running"}

        launch.__globals__["sandbox"] = send
        with self.assertRaises(TimeoutError):
            launch(self.state)
        resumed = self.store.load()
        resumed["event"]["queue"]["update"]["configs"] = ["different.yaml"]
        launch(resumed)
        launch(self.store.load())
        self.assertEqual([req["configs"] for req in sent], [["first.yaml"], ["first.yaml"]])
        self.assertEqual(len({req["batch"] for req in sent}), 1)

    def test_score_host_ignores_worker_verdict_and_preserves_comparison(self):
        with patch.dict(os.environ, ARC_OPENCLAW_BASE=str(self.root)):
            script = runpy.run_path(str(Path(__file__).with_name("visible-work-loop.py")))
        score = script["score_event"]
        data = {"curve": dict(source="Table", coverage_complete=True,
                              curve_points={"a": dict(target=20, observations=[21, 24], evidence="x"),
                                            "b": dict(target=10, observations=[10], evidence="y")})}

        def evaluate(row):
            raw = dict(catalog_text=json.dumps(row), benchmarks=dict(states={"curve": "closed"}))
            result = score(raw)
            self.assertNotIn("catalog_text", result)
            self.state["event"] = result
            self.store.save(self.state)
            return result["benchmarks"]["states"]["curve"]

        self.assertEqual(evaluate(data), "open")
        self.assertEqual(evaluate({}), "invalid")
        changed = deepcopy(data)
        del changed["curve"]["curve_points"]["a"]
        self.assertEqual(evaluate(changed), "invalid")
        changed["curve"]["provisional"] = True
        self.assertEqual(evaluate(changed), "invalid")
        data["curve"]["curve_points"]["a"]["observations"] = [21]
        self.assertEqual(evaluate(data), "invalid")
        data["curve"]["curve_points"]["a"]["observations"] = [21, 19]
        self.assertEqual(evaluate(data), "closed")
        self.assertEqual(score({"catalog_text": "{"})["benchmarks"].keys(), {"error"})
        bad = '{"huge":{"target":1e-900,"observations":[1],"evidence":"file","source":"paper"}}'
        self.assertEqual(score({"catalog_text": bad})["benchmarks"]["states"]["huge"], "invalid")

    def test_migration_and_restart_do_not_reimport_an_old_handoff(self):
        with patch.dict(os.environ, ARC_OPENCLAW_BASE=str(self.root)):
            script = runpy.run_path(str(Path(__file__).with_name("visible-work-loop.py")))
        pointer = script["STATE"]
        self.work["decided"]["prior"] = task("prior", verdict="measured", evidence={"entry": "a"},
                                              artifacts={"research/a_finding.md": "sha"})
        self.work["deferred"]["pending"] = task("pending", requires=["a"], gate="prerequisite")
        pointer.write_text(json.dumps(self.state))
        inventory = dict(entries={"a": "prior"}, names={"a": {"prior": {"entry": "a", "digest": "sha"}}},
                         batches=[], errors={})
        calls = []

        def fetch(*args, **kwargs):
            calls.append(args)
            self.assertEqual(args[2], "--inventory")
            return inventory

        script["load_state"].__globals__["sandbox"] = fetch
        first = script["load_state"]()
        self.assertEqual(first["work_queue"]["ready"][0]["requires"], ["prior"])
        self.assertEqual(script["load_state"](), first)
        self.assertEqual(len(calls), 1)
        self.assertTrue((self.root / "visible-work-state.before-sqlite.json").is_file())
        self.assertNotIn("work_queue", json.loads(pointer.read_text()))
        pointer.write_text(json.dumps({"session_id": "wrong", "work_queue": {}}))
        self.assertEqual(script["load_state"](), first)
        self.assertEqual(json.loads(pointer.read_text())["session_id"], "original")

    def test_automatic_id_is_stable_across_retries_and_duplicate_plans(self):
        item = task("pilot")
        del item["id"]
        label = experiment_id(item)
        self.assertTrue(label.startswith("exp-"))
        self.assertEqual(experiment_id(dict(item, next_action="Try a new method")), label)
        current = event(item)
        for _ in range(3):
            admit_proposals(self.work, current, {}, current["benchmarks"]["states"])
        self.assertEqual([i["id"] for i in self.work["ready"]], [label])

    def test_unresolved_references_can_be_corrected_without_dropping_a_real_requirement(self):
        old = task("pending", requires=["source", "typo"], gate="prerequisite")
        self.work["deferred"]["pending"] = old
        for k in ("source", "base"):
            self.work["decided"][k] = task(k, evidence={"entry": k}, verdict="done")
        for deps, accepted in ((["base"], False), (["source", "base"], True)):
            current = event(task("pending", requires=deps))
            admit_proposals(self.work, current, {}, current["benchmarks"]["states"])
            arrange_queue(self.work, current)
            self.assertEqual(bool(self.work["ready"]), accepted)
        self.assertEqual(self.work["ready"][0]["requires"], ["source", "base"])

    def test_unresolved_reference_cannot_create_a_permanent_wait(self):
        current = event(task("x", requires=["made-up"]))
        result = admit_proposals(self.work, current, {}, current["benchmarks"]["states"])
        self.assertIn("made-up", result["reasons"][0])
        self.assertFalse(self.work["ready"] or self.work["deferred"])
        self.work["active"] = task("pilot")
        update = dict(status="defer", dependency="new-plan", dependency_kind="experiment", reason="needs control")
        self.assertIn("producer", evidence_error(current, self.work, update))
        self.work["ready"].append(task("new-plan"))
        self.assertIsNone(evidence_error(current, self.work, update))

    def test_only_verified_reductions_admit_a_provisional_result_and_only_once(self):
        work = self.work
        view = event()
        view["benchmarks"]["gaps"] = {"curve": dict(unmeasured=["early"])}
        view["artifacts"] = {"research/result.md": "hash"}
        work["deferred"]["next"] = task("next", requires=["pilot"], gate="prerequisite", goal=1)
        fact = dict(id="pilot", benchmark="curve", status="completed", path="result.json",
                    evidence_entry="entry", runs=[{"analysis": "hash"}])
        pilot = task("pilot", finalize_only=True, batch_receipt="result.json", baseline_finished=True,
                     baseline_point="early", goal=1, receipts={"one": fact})
        update = dict(id="pilot", status="decide", outcome="provisional", verdict="Measured",
                      action_taken="Saved", limitation="Unknown units", artifacts=["research/result.md"])
        for change in (dict(id="wrong"), dict(benchmark="other"), dict(status="analysis-failed"),
                       dict(evidence_entry=None), dict(runs=[{"status": "passed"}]), dict(runs=[])):
            with patch.dict(fact, change):
                work["active"] = pilot
                self.assertTrue(evidence_error(view, work, update))
        for change in (dict(kind="engine-test"), dict(kind="benchmark-review"), dict(score_before={"points": 9})):
            work["active"] = dict(pilot, **change)
            self.assertTrue(evidence_error(view, work, update))
        work["active"] = None
        work["deferred"]["pilot"] = pilot
        arrange_queue(work, view)
        self.assertTrue(work["ready"][0]["observation_review"])
        work["deferred"]["pilot"] = work["ready"].pop()
        arrange_queue(work, view)
        self.assertEqual(work["ready"], [])

    def test_ambiguous_or_unverified_name_does_not_unlock(self):
        for mode in ("ambiguous", "wrong-file", "verified"):
            work = queue()
            for name in ("left", "right"):
                work["decided"][name] = task(name, evidence={"entry": name}, artifacts={"note": "sha"})
            work["deferred"]["next"] = task("next", requires=["alias"], gate="prerequisite")
            names = {"left": dict(entry="left", digest="sha" if mode != "wrong-file" else "changed")}
            if mode == "ambiguous":
                names["right"] = dict(entry="right", digest="sha")
            attach_inventory(work, dict(entries={"left": "left", "right": "right"},
                                        names={"alias": names}, batches=[], errors={}))
            arrange_queue(work, event())
            self.assertEqual(bool(work["ready"]), mode == "verified")


class PreflightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        script = runpy.run_path(str(Path(__file__).with_name("research-batch.py")))
        self.check = script["check_contrast"]
        self.check.__globals__.update(WORKSPACE=self.root, RESEARCH=self.root)

    def test_selected_records_and_identical_controls(self):
        path = self.root / "trial.yaml"
        path.write_text("records:\n  first: {options: {seed: 5}}\n  second: {options: {seed: 8}}\n")
        first, second = (str(path) + "#" + record for record in ("first", "second"))
        self.check(dict(configs=[first, second]))
        with self.assertRaisesRegex(ValueError, "identical"):
            self.check(dict(configs=[first, first]))
        self.check(dict(configs=[first, first], fresh_reason="repeatability"))
        with self.assertRaisesRegex(ValueError, "selected model"):
            self.check(dict(configs=[first, str(path) + "#missing"]))

    def test_inactive_parameter_rejected_before_submission(self):
        def model(duration, response):
            path = self.root / f"test-{duration}-{response}.yaml"
            path.write_text(json.dumps(dict(cells=[dict(temporal_chemotaxis=dict(
                adaptation_time=duration, tumble_response=response))])))
            return str(path)

        control, candidate = model(1, 0), model(2, 0)
        update = dict(configs=[candidate], baseline_config=control, output_gib=1)
        with self.assertRaisesRegex(ValueError, "inactive adaptation_time"):
            self.check(request_batch(task("test"), update))
        self.check(request_batch(task("test"), dict(update, invariance_reason="negative control")))
        self.check(dict(configs=[model(1, 1), model(2, 1)]))


class ArchivedEvidenceTests(unittest.TestCase):
    def test_provisional_decision_cannot_cite_another_observation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            subprocess.run(["git", "init", "-q", root], check=True)
            record = runpy.run_path(str(Path(__file__).with_name("decision_evidence.py")))["record"]
            record.__globals__.update(RESEARCH=root, WORKSPACE=root)
            (root / "reduction.json").write_text("[1, 2]")
            analysis = {"research/reduction.json": hashlib.sha256(b"[1, 2]").hexdigest()}
            shared = dict(id="pilot", benchmark="curve", batch_receipt="batches/test/result.json", artifacts=analysis)
            observed = record(dict(shared, status="observed", result_kind="completed"))
            outcome = dict(shared, status="decide", provisional_result={"observation": observed["entry"],
                                                                        "limitation": "units unconfirmed"})
            with self.assertRaisesRegex(ValueError, "does not match"):
                record(dict(outcome, id="other"))
            self.assertEqual(record(outcome)["status"], "recorded")
    def test_declared_owner_is_required_and_reuse_does_not_steal_the_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            subprocess.run(["git", "init", "-q", root], check=True)
            api = runpy.run_path(str(Path(__file__).with_name("decision_evidence.py")))
            api["record"].__globals__.update(RESEARCH=root, WORKSPACE=root)
            path = root / "trial_01_finding.md"
            path.write_text("Assignment " + chr(96) + "trial-01" + chr(96) + ".\n")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            for name in ("trial-01", "follow-up"):
                api["record"](dict(id=name, status="decide", artifacts={"research/" + path.name: digest}))
            path.unlink()
            index = api["inventory"]()
            self.assertEqual(list(index["names"]["trial_01"]), ["trial-01"])
            self.assertEqual(index["names"]["trial_01"]["trial-01"]["digest"], digest)


if __name__ == "__main__":
    unittest.main()
