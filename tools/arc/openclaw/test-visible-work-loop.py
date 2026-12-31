"""Regression checks for ARC research turn admission."""
from argparse import Namespace
from contextlib import chdir
import json
import hashlib
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile
import time
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("visible-work-loop.py")


def install_helper(directory, name):
    for filename in ("research_ids.py", name):
        (directory / filename).write_bytes(SCRIPT.with_name(filename).read_bytes())
    return directory / name

# Observed stops: a paper URL failed and metadata was mistaken for all available
# evidence; later a known local scan was abandoned after reading the wrong axis.
PAST_BLOCKERS = ("Berg & Brown full text unavailable", "Figure 5 axis unreadable")


class ControllerTests(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        with patch.dict(os.environ, ARC_OPENCLAW_BASE=self.directory.name):
            self.step = runpy.run_path(str(SCRIPT))["step"]
        self.module = self.step.__globals__
        self.current = dict(goal=10, handoff=20, mode="ready", wake=0)
        self.state = dict(session_id="primary-id", run_id="prior-turn", event=self.current)
        self.rows = [dict(key="agent:main:main", sessionId="primary-id", hasActiveRun=False)]
        self.sends = []
        self.briefs = []
        self.in_flight_run = None
        self.created = []
        self.compactions = []
        self.compaction_reply = {"ok": True, "compacted": False}
        self.module["sandbox"] = self.sandbox
        self.module["call"] = self.gateway

    def sandbox(self, *args, **kwargs):
        if args[1:3] == ("-c", self.module["PUBLISH_BRIEF"]):
            brief = json.loads("".join(args[3:]))
            self.briefs.append(brief)
            return True
        if len(args) > 1 and args[1].endswith("/decision_evidence.py"):
            return {"status": "recorded", "entry": "fixture", "commit": "a" * 40}
        if args[:3] == ("openclaw", "sessions", "compact"):
            self.assertFalse(self.sends)
            self.compactions.append(args[3])
            if self.compaction_reply.get("compacted"):
                self.rows[0] = dict(self.rows[0], totalTokens=self.compaction_reply["result"]["tokensAfter"])
            return self.compaction_reply
        return self.current

    def gateway(self, method, params):
        if method == "sessions.list":
            return {"sessions": self.rows}
        if method == "chat.send":
            self.sends.append(params)
            return {"runId": params["idempotencyKey"], "status": "started"}
        if method == "sessions.create":
            self.created.append(params)
            return {"ok": True}
        if method != "chat.history":
            self.fail(f"Unexpected gateway method: {method}")
        if params["sessionKey"] == self.state.get("session_key", "agent:main:main"):
            return {"sessionId": "primary-id",
                    "inputReceipts": [{"runId": self.state["run_id"], "state": "consumed"}],
                    "inFlightRun": self.in_flight_run}
        if self.created and params["sessionKey"] == self.created[-1]["key"]:
            return {"sessionId": "replacement-id"}
        self.fail(f"Unexpected history lookup for {params['sessionKey']}")

    def test_past_blockers_each_trigger_a_fresh_review(self):
        for blocker in PAST_BLOCKERS:
            with self.subTest(blocker=blocker):
                self.sends.clear()
                self.state.pop("review_episode", None)
                self.current = dict(goal=10, handoff=30, mode="blocked", wake=0, milestone=blocker)
                self.step(self.state)
                self.assertEqual(len(self.sends), 1)
                self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")
                self.assertIn("sessions_spawn", self.sends[0]["message"])
                self.assertIn("different source or method", self.sends[0]["message"])
                self.step(self.state)
                self.assertEqual(len(self.sends), 1, "Do not duplicate a pending independent review")

    def test_parent_owns_review_and_does_not_restart_it_for_same_blocker(self):
        self.current = dict(goal=10, handoff=30, mode="blocked", wake=0)
        self.step(self.state)
        self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")
        self.assertIn("completion announcement", self.sends[0]["message"])
        self.assertFalse(self.created)
        self.rows.append(dict(key="agent:main:subagent:review", hasActiveRun=True))
        self.current = dict(self.current, wake=51, wake_file="figure-5-verified.md")
        self.step(self.state)
        self.assertEqual(len(self.sends), 1, "A new wake must wait for the active child")
        self.rows.pop()
        self.current = dict(self.current, wake=0, handoff=30, wake_file=None)
        self.current = dict(self.current, handoff=50, next_action="Still blocked")
        self.step(self.state)
        self.assertEqual(len(self.sends), 1, "Rewording the same blocker must not restart it")
        self.current = dict(self.current, wake=51, wake_file="figure-5-verified.md")
        self.step(self.state)
        self.assertEqual(len(self.sends), 2, "New evidence must still wake the lead")

    def test_waiting_for_a_job_does_not_start_a_review(self):
        self.current = dict(goal=10, handoff=30, mode="waiting", wake=0, wake_file="test-done.json")
        self.step(self.state)
        self.assertFalse(self.sends)
        self.current["wake"] = 31
        self.step(self.state)
        self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")

    def test_awaited_result_resumes_same_chat_once_after_restart(self):
        self.current = dict(self.current, mode="waiting", wake_file="trial-1/result.json",
                            cuda_runner_active=True)
        self.step(self.state)
        self.assertFalse(self.sends)
        self.current.update(wake=31, run_status="passed", cuda_runner_active=False)
        self.step(self.state)
        self.assertIn("trial-1/result.json", self.sends[0]["message"])
        self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")
        saved = self.module["load_state"]()
        self.step(saved)
        self.assertEqual(len(self.sends), 1)

    def test_interrupted_attempt_wakes_lead_with_specific_recovery(self):
        self.current = dict(self.current, mode="waiting", wake_file="trial-1/result.json",
                            wake=31, run_status="interrupted")
        self.step(self.state)
        self.assertIn("ended without a result record", self.sends[0]["message"])
        self.assertIn("trial-1/result.json", self.sends[0]["message"])

    def start_queue(self):
        proposals = [
            dict(id=name, benchmark=name, decision=f"Resolve {name}", criterion="Cited conclusion",
                 next_action="Check the existing evidence")
            for name in ("figure-five", "figure-six")
        ]
        self.current = dict(self.current, queue=dict(version=2, proposals=proposals))
        self.step(self.state)

    def test_queue_accepts_artifact_and_advances(self):
        self.start_queue()
        self.current["queue"]["update"] = dict(id="figure-five", status="decide",
                                               verdict="Mismatch", action_taken="Dropped the hypothesis",
                                               artifacts=["research/verdict.md"])
        self.current["artifacts"] = {"research/verdict.md": "digest"}
        self.step(self.state)
        status = self.state["work_queue"]
        self.assertEqual(status["last_decision"]["id"], "figure-five")
        self.assertEqual(status["active"]["id"], "figure-six")
        self.assertIn("figure-six", self.sends[-1]["message"])

    def test_compact_turn_does_not_repeat_prior_findings_or_drop_the_full_criterion(self):
        self.stagnant_queue()
        self.step(self.state)
        sent = self.sends[-1]["message"]
        brief = self.briefs[-1]
        self.assertLessEqual(len(sent), 360)
        self.assertIn("current-work.json", sent)
        self.assertNotIn(brief["criterion"], sent)
        self.assertEqual(brief["criterion"], self.state["work_queue"]["active"]["criterion"])
        self.assertNotIn("No improvement", sent)
        self.assertTrue(brief["related"])
        self.assertEqual(self.module["load_state"]()["brief"], brief)
        self.in_flight_run = {"events": [{"stream": "compaction", "data": {"phase": "start"}}]}
        self.step(self.state)
        self.assertEqual(len(self.briefs), 1)
        self.assertEqual(len(self.sends), 1)

    def test_ready_queue_requires_actual_prerequisites_and_drops_report_work(self):
        for allowed in (False, True):
            self.stagnant_queue()
            work = self.state["work_queue"]
            history = work["decided"]
            history.clear()
            history["earlier"] = dict(id="earlier", benchmark="duration", kind="engine-test",
                                      decision="test", evidence={"entry": "saved"}, comparison=dict(direction="closer"),
                                      engine_result="tested-change-retained" if allowed else "tested-change-reverted")
            plan = self.current["queue"]["proposals"]
            example = plan[1]
            plan[0] = dict(example, id="refresh-7", decision="Audit STATUS.md and acceptance_evidence_package.md")
            plan.append(dict(example, id="replicate", decision="Check an independent replicate", requires=["earlier"]))
            plan.append(dict(example, id="legacy", decision="Verify another condition. Gated on earlier."))
            self.step(self.state)
            saved = self.state["work_queue"]
            self.assertEqual(saved["active"]["id"], "replicate" if allowed else "extend-grid")
            self.assertEqual("legacy" in saved["deferred"], not allowed)
            if not allowed:
                self.assertEqual(saved["deferred"]["replicate"]["gate"], "prerequisite")
            self.assertNotIn("refresh-7", [x["id"] for x in saved["ready"]])

    def test_completed_batch_gets_one_record_only_repair_without_a_gpu_rerun(self):
        self.start_queue()
        queue = self.state["work_queue"]
        entry, queue["active"] = queue["active"], None
        receipt = "batches/batch-" + "1" * 24 + "/result.json"
        entry.update(batch_receipt=receipt, goal=10, reason="Provide verdict", reviewed_runs=["seed"])
        queue["deferred"][entry["id"]] = entry
        self.current.update(completed_batches={entry["id"]: receipt},
                            outcomes={entry["id"]: [[22, "seed", "passed", None]]})
        self.step(self.state)
        self.assertIn(receipt, self.sends[-1]["message"])
        self.assertTrue(self.state["work_queue"]["active"]["finalize_only"])
        self.current["queue"]["update"] = dict(id=entry["id"], status="run", batch="repeat",
                                               configs=["repeat.yaml"], next_action="Repeat", output_gib=1)
        self.step(self.state)
        self.assertNotIn("batch", self.state["work_queue"])
        self.assertIn("without another run", self.sends[-1]["message"])
        self.current["queue"]["update"] = dict(id=entry["id"], status="decide", artifacts=["research/final.md"],
                                               verdict="No benefit", action_taken="Kept baseline")
        self.current["artifacts"] = {"research/final.md": "recorded"}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["last_decision"]["id"], entry["id"])
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-six")

    def test_unarchived_decision_cannot_release_snapshots_or_advance(self):
        self.start_queue()
        work = self.state["work_queue"]
        work["active"]["batch_receipt"] = "batches/batch-abc/result.json"
        note = "research/summary.md"
        self.current.update(artifacts={note: "a" * 64}, raw_outputs={"batch-abc-01": 10})
        self.current["queue"]["update"] = dict(id="figure-five", status="decide", verdict="Mismatch",
                                               action_taken="Measured", artifacts=[note],
                                               release_after_analysis=note)
        operations = []

        def run(*args, **kwargs):
            if args[1].endswith("/decision_evidence.py"):
                operations.append("record")
                return {"status": "error", "detail": "File changed after verification"}
            if args[1] == self.module["BATCH_SCRIPT"]:
                operations.append("release")
                return {"status": "released"}
            return self.sandbox(*args, **kwargs)

        self.module["sandbox"] = run
        self.step(self.state)
        self.assertEqual(operations, ["record"])
        self.assertFalse(self.state["work_queue"]["decided"])
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-five")
        self.assertIn("File changed", self.sends[-1]["message"])

    def test_restored_bundle_keeps_both_versions_of_a_reused_note_without_staging(self):
        top = Path(self.directory.name).resolve()
        repo, research = top / "workspace", top / "research"
        repo.mkdir()
        research.mkdir()
        def git(*args, cwd=repo):
            return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.PIPE)

        git("init", "-q")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org",
            "commit", "-qm", "baseline", "--allow-empty")
        (repo / "tracked").write_text("staged")
        git("add", "tracked")
        (repo / "tracked").write_text("working")
        initial = git("rev-parse", "HEAD"), git("write-tree"), git("status", "--porcelain")
        helper = install_helper(research, "decision_evidence.py")
        note = research / "dose_response_seed_stability_decision.md"
        (research / "scratch.md").write_text("unrelated")
        (research / "handoff.json").write_text("{}")
        (research / "snapshot.mat").write_text("raw")

        def sandbox(*args, **kwargs):
            if args[1].endswith("/decision_evidence.py"):
                return json.loads(subprocess.check_output(
                    [sys.executable, str(helper), *args[2:]], cwd=repo, text=True))
            return self.sandbox(*args, **kwargs)

        self.module["sandbox"] = sandbox
        self.start_queue()
        versions = [("figure-five", b"original measurement"), ("figure-six", b"new measurement")]
        for work_id, data in versions:
            note.write_bytes(data)
            self.current["queue"]["update"] = dict(id=work_id, status="decide",
                                                   verdict="Mismatch", action_taken="Recorded",
                                                   artifacts=[str(note)])
            self.current["artifacts"] = {str(note): hashlib.sha256(data).hexdigest()}
            self.step(self.state)
        self.assertEqual(initial, (git("rev-parse", "HEAD"), git("write-tree"), git("status", "--porcelain")))
        note.unlink()
        backup = top / "repo.tar.gz"
        subprocess.run(["bash", str(SCRIPT.with_name("pack-repo-backup.sh")), str(backup)],
                       check=True, cwd=repo, capture_output=True)
        with tarfile.open(backup) as archive:
            bundle = top / "repository.bundle"
            bundle.write_bytes(archive.extractfile("repository.bundle").read())
        ref = "refs/reproduction/evidence"
        self.assertIn(ref.encode(), git("bundle", "list-heads", str(bundle)))
        restore = top / "restored"
        git("clone", "-q", str(bundle), str(restore))
        git("fetch", "-q", str(bundle), f"{ref}:{ref}", cwd=restore)
        for work_id, data in versions:
            receipt = self.state["work_queue"]["decided"][work_id]["evidence"]
            key = receipt["entry"]
            saved = json.loads(git("show", f"{ref}:{key}/decision.json", cwd=restore))
            self.assertEqual(saved["id"], work_id)
            self.assertEqual(git("show", f"{ref}:{key}/research/{note.name}", cwd=restore), data)
        paths = git("ls-tree", "--name-only", "-r", ref, cwd=restore).splitlines()
        self.assertEqual(len(paths), 4, paths)
        self.assertEqual(git("status", "--porcelain", cwd=restore), b"")
        totals = json.loads(subprocess.check_output([sys.executable, str(helper), "--verify"], cwd=restore))
        self.assertEqual((totals["entries"], totals["files"]), (2, 2))

    def test_archival_checks_bytes_and_scope_and_can_replay_after_cleanup(self):
        top = Path(self.directory.name).resolve()
        repo, research = top / "workspace", top / "research"
        repo.mkdir()
        research.mkdir()
        subprocess.run(["git", "init", "-q"], check=True, cwd=repo)
        helper = install_helper(research, "decision_evidence.py")
        note = research / "finding.md"
        note.write_bytes(b"measurement")
        digest = hashlib.sha256(note.read_bytes()).hexdigest()
        (research / "alias.md").symlink_to(note)
        (research / "handoff.json").write_bytes(note.read_bytes())
        (research / "raw.mat").write_bytes(note.read_bytes())
        (repo / "code.py").write_bytes(note.read_bytes())

        def save(name, expected=digest):
            item = {"id": "pr76-figure5-serine-g15-C0.05-bigdomain", "benchmark": "curve",
                    "status": "decide", "artifacts": {name: expected}}
            return json.loads(subprocess.check_output([sys.executable, str(helper), json.dumps(item)], cwd=repo))

        for forbidden in ("research/alias.md", "research/handoff.json", "research/raw.mat",
                          "workspace/.git/config", "research/../workspace/code.py", "/sandbox/.openclaw/openclaw.json"):
            with self.subTest(path=forbidden):
                self.assertEqual(save(forbidden)["status"], "error")
        self.assertIn("changed", save(str(note), "0" * 64)["detail"])
        self.assertEqual(subprocess.check_output(["git", "for-each-ref"], cwd=repo), b"")
        first = save(str(note))
        self.assertEqual(first["status"], "recorded")
        note.unlink()
        self.assertEqual(save("research/finding.md"), first)
        self.assertEqual(subprocess.check_output(["git", "ls-files"], cwd=repo), b"")

    def test_new_raw_outputs_get_one_review_with_no_disk_target(self):
        self.start_queue()
        self.current.update(raw_outputs={"legacy": 10}, workspace_free_bytes=220 * 1024**3,
                            artifacts={"research/finding.md": "evidence"})
        self.current["queue"]["update"] = dict(id="figure-five", status="decide",
                                               verdict="Mismatch", action_taken="Recorded",
                                               artifacts=["research/finding.md"])
        self.step(self.state)
        self.assertIn("Close out 1", self.sends[-1]["message"])
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-five")
        self.state = self.module["load_state"]()
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-six")
        self.current["queue"]["update"]["id"] = "figure-six"
        self.step(self.state)
        self.assertEqual(sum("Close out" in send["message"] for send in self.sends), 1)
        self.assertEqual(len(self.state["work_queue"]["decided"]), 2)
        self.assertEqual(json.loads(self.module["STATUS"].read_text())["raw_run_directories"], 1)

    def test_keep_for_named_analysis_then_review_after_its_decision(self):
        self.start_queue()
        self.state["work_queue"]["active"]["batch_receipt"] = "batches/batch-abc/result.json"
        self.current.update(raw_outputs={"batch-abc-01": 10}, artifacts={"research/verdict.json": "data"})
        self.current["queue"]["update"] = dict(id="figure-five", status="decide", verdict="Settled",
                                               action_taken="Compared", artifacts=["research/verdict.json"],
                                               retain_for="figure-six")
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-six")
        self.assertIn("figure-six", self.state["work_queue"]["retained_for"])
        self.current["queue"]["update"] = dict(id="figure-six", status="decide", verdict="Settled",
                                               action_taken="Compared", artifacts=["research/verdict.json"])
        self.step(self.state)
        self.assertIn("Close out 1", self.sends[-1]["message"])
        self.current["raw_outputs"] = {}
        self.step(self.state)
        self.assertFalse(self.state["work_queue"]["retained_for"])
        self.assertEqual(len(self.state["work_queue"]["decided"]), 2)

    def test_confirmed_release_skips_review_only_for_its_own_batch(self):
        review = self.module["review_outputs"]
        active = dict(id="job", batch_receipt="batches/batch-abc/result.json")
        work = dict(active=active, ready=[])
        released = dict(status="released", runs=1)
        event = dict(raw_outputs={"batch-abc-01": 10})
        self.assertIsNone(review(work, event, {}, released))
        event = dict(raw_outputs={"batch-abc-01": 10, "older": 15})
        self.assertIn("Close out 1", review(work, event, {}, released))
        self.assertIsNone(review(work, event, {}, released))
        work["active"] = dict(id="next")
        self.assertIsNone(review(work, event, {}, None))
        self.assertIn("Close out 1", review(work, dict(raw_outputs={"older": 16}), {}, None))

    def test_release_does_not_retry_payload_removed_by_an_earlier_audit(self):
        release = self.module["release_processed_batch"]
        active = dict(id="trial", batch_receipt="batches/batch-abc/result.json")
        update = dict(release_after_analysis="research/curve.json")
        with patch.dict(self.module, sandbox=lambda *a, **kw: self.fail("unexpected deletion")):
            result = release(active, update, {"research/curve.json": "verified"}, {"unrelated": 42}, {})
        self.assertEqual(result["status"], "no-raw-outputs")

    def test_release_uses_cited_research_path_across_absolute_and_relative_spellings(self):
        release = self.module["release_processed_batch"]
        active = dict(id="trial", batch_receipt="batches/batch-abc/result.json")
        paths = ["research/curve.md", "/sandbox/.openclaw/research/curve.md"]
        captured = []
        def submit(*args, **kwargs):
            captured.append(json.loads(args[-1]))
            return {"status": "released"}
        with patch.dict(self.module, sandbox=submit):
            for cited, requested in (paths, paths[::-1]):
                answer = release(active, {"release_after_analysis": requested}, {cited: "digest"},
                                 {"batch-abc-01": 1}, {"entry": "verified"})
                self.assertEqual(answer["status"], "released")
            for invalid in ("workspace/curve.md", "research/../curve.md", "/tmp/curve.md", "research/other.md"):
                answer = release(active, {"release_after_analysis": invalid}, {paths[0]: "digest"},
                                 {"batch-abc-01": 1}, {"entry": "verified"})
                self.assertEqual(answer["status"], "retained")
        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0], captured[1])
        self.assertEqual(captured[0]["sha256"], "digest")

    def test_allocation_is_visible_in_assignment_and_status(self):
        end = 1799638199
        with patch.dict(self.module, ALLOCATION_END=end, BACKUP_TIME=end - 600):
            self.start_queue()
        status = json.loads(self.module["STATUS"].read_text())
        self.assertEqual(status["allocation"]["end"], "2027-01-11T03:29:59Z")
        self.assertEqual(status["allocation"]["backup_window"], "2027-01-11T03:19:59Z")
        self.assertEqual(self.briefs[-1]["backup"], "2027-01-11 03:19 UTC")

    def test_inventory_citation_does_not_use_up_scientific_evidence(self):
        self.start_queue()
        self.current["artifacts"] = {"research/finding.md": "shared"}
        for name in ("figure-five", "figure-six"):
            self.current["queue"]["update"] = dict(id=name, status="decide",
                                                   verdict="Outcome verified", action_taken="Recorded",
                                                   artifacts=["research/finding.md"])
            self.step(self.state)
        self.assertEqual(len(self.state["work_queue"]["decided"]), 2)
        self.assertEqual(self.state["work_queue"]["recoveries"], 0)

    def test_queue_batch_survives_controller_restart_and_reports_one_completion(self):
        self.start_queue()
        update = dict(id="figure-five", status="run", batch="dose", output_gib=1,
                      configs=["research/one.yaml", "research/two.yaml"], next_action="Measure means")
        self.current["queue"]["update"] = update
        submissions = []

        def sandbox(*args, **kwargs):
            if args[1] != self.module["BATCH_SCRIPT"]:
                return self.sandbox(*args, **kwargs)
            submissions.append(json.loads(args[2]))
            if len(submissions) == 1:
                raise subprocess.TimeoutExpired("submit", 30)
            if len(submissions) == 2:
                return {"status": "running"}
            return {"status": "completed", "path": "batches/dose/result.json"}

        self.module["sandbox"] = sandbox
        with self.assertRaises(subprocess.TimeoutExpired):
            self.step(self.state)
        self.state = self.module["load_state"]()
        self.current = dict(self.current, queue={"version": 2})
        self.step(self.state)
        self.assertEqual(len(self.sends), 1)
        self.step(self.state)
        self.assertEqual(submissions[0], submissions[1])
        self.assertEqual(submissions[0], submissions[2])
        self.assertEqual(submissions[0]["benchmark"], "figure-five")
        self.assertIn("batches/dose/result.json", self.sends[1]["message"])
        self.assertIn("Measure means", self.sends[1]["message"])
        self.assertEqual(self.state["work_queue"]["batches_finished"], 1)
        self.current["queue"]["update"] = update
        self.step(self.state)
        self.assertEqual(len(submissions), 3)
        self.assertEqual(self.state["work_queue"]["batches_finished"], 1)

    def test_scientific_labels_survive_a_followup_that_omits_proposals(self):
        proposals = [dict(id=label, benchmark="curve", decision="Measure " + label,
                          criterion="Estimate", next_action="Compare") for label in
                     ("test-L", "seed-C512", "../invalid", "bad/id", "a" * 65)]
        self.state["event"] = dict(self.current, queue={"version": 2, "proposals": proposals})
        self.current.update(queue={"version": 2, "proposals": [proposals[0]]})
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertEqual(work["active"]["id"], "test-L")
        self.assertEqual([x["id"] for x in work["ready"]], ["seed-C512"])
        self.current["queue"] = dict(version=2, update=dict(
            id="test-L", status="decide", verdict="Measured", action_taken="Recorded",
            artifacts=["research/finding.md"]))
        self.current["artifacts"] = {"research/finding.md": "verified"}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "seed-C512")
        self.assertFalse(self.state["work_queue"]["ready"])

    def test_decimal_proposals_in_the_stalled_overnight_queue_are_admitted_once(self):
        ids = ["pr76-figure5-serine-C0.05-bigdomain", "pr76-figure6-serine-inhibition-km",
               "pr76-figure5-serine-g15-C0.05-bigdomain"]
        proposals = [dict(id=name, benchmark="curve", decision="Compare " + name,
                          criterion="Measure", next_action="Prepare the comparison") for name in ids]
        plan = {"states": {"curve": "open"}, "scores": {"curve": {"provisional": True}}}
        self.state["work_queue"] = dict(
            ready=[], active=None, decided={}, wake=None, planning_goal=[10, 0, 1, plan],
            deferred={ids[1]: dict(proposals[1], goal=10, dependency="missing.json")},
            recoveries=0, completion_wakes=0, rejected_updates=0, recovery=False)
        self.current.update(benchmarks=plan, queue=dict(version=2, proposals=proposals))
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertIsNotNone(work["active"], "Two executable decimal-labelled proposals were silently dropped")
        self.assertEqual(work["active"]["id"], ids[0])
        self.assertEqual([x["id"] for x in work["ready"]], [ids[2]])
        self.state = self.module["load_state"]()
        self.current["queue"]["update"] = dict(
            id=ids[0], status="decide", verdict="Compared", action_taken="Saved",
            artifacts=["research/a.json"])
        self.current["artifacts"] = {"research/a.json": "digest"}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], ids[2])
        self.assertEqual(self.state["work_queue"]["ready"], [])
        self.assertEqual(len(self.sends), 2)

    def test_planning_turn_can_submit_runs_and_a_backlog_together(self):
        update = {"status": "run", "id": "dose", "metric": "curve", "total_output_gib": 9,
                  "batch": [{"config": "research/one.yaml", "run_dir": "/ignored"},
                            {"config": "research/two.yaml"}],
                  "next_action": "Compare peak height across seeds"}
        followup = dict(id="independent", benchmark="curve", decision="Compare decline",
                        criterion="Test uncertainty", next_action="Use existing plots")
        self.current = dict(self.current, benchmarks={"states": {"curve": "open"}},
                            queue={"version": 2, "proposals": [followup], "update": update})
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertEqual(work["active"]["id"], "dose")
        self.assertEqual(work["batch"]["configs"], ["research/one.yaml", "research/two.yaml"])
        self.assertEqual(work["batch"]["output_gib"], 9)
        self.assertEqual([i["id"] for i in work["ready"]], ["independent"])
        self.assertFalse(self.sends)

    def test_oversized_batch_gets_one_cleanup_then_reopens_only_when_it_fits(self):
        self.start_queue()
        self.current["queue"]["update"] = dict(id="figure-five", status="run", batch="pilot",
                                              configs=["research/pilot.yaml"], output_gib=3,
                                              next_action="Verify the mean")
        self.current["workspace_free_bytes"] = 1024**3

        def sandbox(*args, **kwargs):
            if args[1] == self.module["BATCH_SCRIPT"]:
                return {"status": "needs-space", "required_bytes": 3 * 1024**3,
                        "available_bytes": 1024**3}
            return self.sandbox(*args, **kwargs)

        self.module["sandbox"] = sandbox
        self.step(self.state)
        self.assertIn("pending batch needs 3.0 GiB", self.sends[-1]["message"])
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-six")
        self.assertEqual(self.state["work_queue"]["deferred"]["figure-five"]["gate"], "space")
        self.current["workspace_free_bytes"] = 4 * 1024**3
        self.current["queue"]["update"] = dict(id="figure-six", status="decide",
                                               verdict="Validated", action_taken="Recorded",
                                               artifacts=["research/comparison.md"])
        self.current["artifacts"] = {"research/comparison.md": "test-digest"}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["batch"]["batch"], "pilot")
        self.assertEqual(len(self.sends), 3)

    def test_914_character_analysis_submits_even_after_a_prior_recovery(self):
        self.stagnant_queue()
        self.step(self.state)
        queue = self.state["work_queue"]
        queue["recovery"] = True
        active = queue["active"]
        analysis = "After the two runs, compare both matched conditions. ".ljust(914, "x")
        update = dict(id=active["id"], status="run", batch="engine-persistence-spread-test",
                      configs=["research/control.yaml", "research/prototype.yaml"], output_gib=4.4,
                      analyzer="research/measure.py", next_action=analysis)
        self.current["queue"]["update"] = update
        calls = []

        def sandbox(*args, **kwargs):
            if args[1] == self.module["BATCH_SCRIPT"]:
                calls.append(json.loads(args[2]))
                return {"status": "running"}
            return self.sandbox(*args, **kwargs)

        self.module["sandbox"] = sandbox
        self.step(self.state)
        self.assertEqual([x["batch"] for x in calls], [update["batch"]])
        self.assertIs(calls[0].get("check_engine"), True)
        saved = self.module["load_state"]()["work_queue"]
        self.assertEqual(saved["active"]["next_action"], analysis)
        self.assertEqual(saved["active"]["id"], active["id"])
        self.assertEqual(len(self.sends), 1)

    def test_previous_unsubmitted_run_can_rejoin_once_without_reopening_real_gates(self):
        self.stagnant_queue()
        self.step(self.state)
        queue = self.state["work_queue"]
        entry, queue["active"] = queue["active"], None
        update = dict(id=entry["id"], status="run", batch="corrected-1", output_gib=1,
                      configs=["research/trial.yaml"], next_action="Measure both." * 72)
        retry = self.module["admit_planned_run"]
        for extra in (dict(dependency="missing"), dict(gate="space"), dict(delivered_batches=["earlier"]),
                      dict(revised=True)):
            queue["deferred"][entry["id"]] = dict(entry, **extra)
            retry(queue, {"update": update}, {"duration": "open"})
            self.assertIn(entry["id"], queue["deferred"])
        queue["deferred"][entry["id"]] = entry
        retry(queue, {"update": update}, {"duration": "open"},
              {"outcomes": {entry["id"]: [[1, "run1", "passed", None]]}})
        self.assertIn(entry["id"], queue["deferred"])
        for _ in range(2):
            retry(queue, {"update": update}, {"duration": "open"})
        self.assertNotIn(entry["id"], queue["deferred"])
        selected = [x for x in queue["ready"] if x["id"] == entry["id"]]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["kind"], "engine-test")
        self.assertEqual(selected[0]["request"]["batch"], "corrected-1")

    def test_independent_batch_joins_once_while_lead_runs_and_waits_through_compaction(self):
        self.start_queue()
        request = dict(id="other", status="run", metric="other-metric", configs=["research/one.yaml"],
                       batch="pilot", output_gib=1, next_action="Measure the new run")
        self.state["event"] = dict(self.current, queue={"version": 2, "update": request},
                                   benchmarks={"states": {"other-metric": "open"}})
        submissions = []

        def sandbox(*args, **kwargs):
            if args[1] == self.module["BATCH_SCRIPT"]:
                submissions.append(json.loads(args[2]))
                return {"status": "running"}
            return self.sandbox(*args, **kwargs)

        self.module["sandbox"] = sandbox
        self.in_flight_run = {"events": [{"stream": "compaction", "data": {"phase": "start"}}]}
        self.step(self.state)
        self.assertFalse(submissions)
        self.in_flight_run = {"events": []}
        self.step(self.state)
        self.state = self.module["load_state"]()
        self.step(self.state)
        self.assertEqual([x["id"] for x in submissions], ["other"])
        self.assertEqual(len(self.sends), 1)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-five")

    def test_live_reader_accepts_absolute_sandbox_evidence(self):
        root = Path(self.directory.name).resolve()
        research = root / "research"
        research.mkdir()
        install_helper(research, "decision_evidence.py")
        evidence = research / "review.md"
        evidence.write_text("Evidence and verdict\n")
        handoff = research / "handoff.json"
        handoff.write_text(json.dumps({"version": 2, "update": {"artifacts": [str(evidence)]}}))
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                        "commit", "-qm", "fixture", "--allow-empty"], cwd=root, check=True)
        reader = self.module["READ_HANDOFF"].replace("/sandbox/.openclaw", str(root))
        result = json.loads(subprocess.check_output([sys.executable, "-c", reader], cwd=root))
        self.assertIn(str(evidence), result["artifacts"])
        self.assertEqual(result["handoff"], handoff.stat().st_mtime_ns)
        handoff.write_text(json.dumps({"version": 2, "update": {"next_action": "a" * 16384}}))
        oversized = json.loads(subprocess.check_output([sys.executable, "-c", reader], cwd=root))
        self.assertIsNone(oversized["queue"])
        self.assertIn("16 KiB", oversized["handoff_error"])
        handoff.write_text('{"version":2,"update":{"output_gib":1e400}}')
        malformed = json.loads(subprocess.check_output([sys.executable, "-c", reader], cwd=root))
        self.assertIsNone(malformed["queue"])
        self.assertIn("Repair handoff", malformed["handoff_error"])

    def test_queue_rejects_missing_artifact_and_advances_after_one_recovery(self):
        self.start_queue()
        self.current["queue"]["update"] = dict(id="figure-five", status="decide",
                                               verdict="Done", action_taken="Checked",
                                               artifacts=["research/missing.md"])
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["recoveries"], 1)
        self.assertIn("research/missing.md", self.sends[-1]["message"])
        self.step(self.state)
        queue = self.state["work_queue"]
        self.assertEqual(queue["active"]["id"], "figure-six")
        self.assertIn("figure-five", queue["deferred"])
        self.assertFalse(queue["decided"])

    def test_repair_of_one_step_does_not_discard_a_later_experiment(self):
        self.stagnant_queue()
        self.step(self.state)
        work_id = self.state["work_queue"]["active"]["id"]
        handoff = self.current["queue"]
        handoff["update"] = dict(id=work_id, status="defer", reason="See review", dependency="review.md",
                                 artifacts=["research/review.md"])
        self.step(self.state)
        self.assertIn("actual missing input", self.sends[-1]["message"])
        self.state = self.module["load_state"]()
        handoff["update"] = dict(id=work_id, status="run", configs=["research/candidate.yaml"],
                                 batch="engine-trial", output_gib=1, next_action="Compare with baseline")
        def invalid_batch(*args, **kwargs):
            if args[1] == self.module["BATCH_SCRIPT"]:
                return dict(status="invalid-request", detail="Missing input research/candidate.yaml")
            return self.sandbox(*args, **kwargs)

        self.module["sandbox"] = invalid_batch
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], work_id)
        self.assertIn("Missing input research/candidate.yaml", self.sends[-1]["message"])
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "extend-grid")
        self.assertIn(work_id, self.state["work_queue"]["deferred"])
        self.step(self.state)
        self.assertIn(work_id, self.state["work_queue"]["deferred"], "Do not replay the same failed request")

    def test_an_engine_trial_owns_the_build_until_its_decision(self):
        self.stagnant_queue()
        self.step(self.state)
        work_id = self.state["work_queue"]["active"]["id"]
        prior = dict(id="extend-grid", status="run", configs=["research/other.yaml"],
                     batch="other", output_gib=1, next_action="Test another metric")
        self.state["event"]["queue"]["update"] = prior
        self.in_flight_run = {"events": []}
        calls = []

        def sandbox(*args, **kwargs):
            if args[1] == self.module["BATCH_SCRIPT"]:
                calls.append(args[2])
                return dict(status="running")
            return self.sandbox(*args, **kwargs)

        self.module["sandbox"] = sandbox
        self.step(self.state)
        self.assertFalse(calls)
        self.assertEqual(self.state["work_queue"]["active"]["id"], work_id)

    def test_agent_proposed_change_gets_the_same_engine_checks_as_a_controller_assignment(self):
        self.current.update(engine_source="before", latest_binary="original")
        self.start_queue()
        self.current = dict(self.current, engine_source="after",
                            references={"figure-five": dict(point="condition", target="0.4")})
        self.current["queue"]["update"] = dict(id="figure-five", status="run", configs=["research/a.yaml"],
                                               batch="agent-prototype", output_gib=1, next_action="Measure")
        def submit(*args, **kwargs):
            if args[1] == self.module["BATCH_SCRIPT"]:
                self.assertTrue(json.loads(args[2]).get("check_engine"))
                return {"status": "running"}
            return self.sandbox(*args, **kwargs)
        self.module["sandbox"] = submit
        self.step(self.state)
        item = self.state["work_queue"]["active"]
        self.assertEqual(item["kind"], "engine-test")
        self.assertEqual(item["baseline_source"], "before")
        self.assertEqual(item["reference"]["target"], "0.4")
        self.assertEqual(item["id"], "figure-five")

    def test_queue_checks_regression_credit_before_assigning_work(self):
        self.current["benchmarks"] = dict(states={"figure-five": "closed", "figure-six": "open"},
                                          credits=[])
        self.start_queue()
        queue = self.state["work_queue"]
        self.assertIn("figure-five", queue["deferred"])
        self.assertEqual(queue["active"]["id"], "figure-six")
        queue["deferred"]["figure-five"]["regression"] = True
        self.current["benchmarks"]["credits"] = ["figure-six"]
        self.current["queue"]["update"] = dict(id="figure-six", status="decide",
                                               verdict="Within tolerance", action_taken="Freeze",
                                               artifacts=["research/comparison.md"])
        self.current["artifacts"] = {"research/comparison.md": "result-digest"}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-five")
        self.assertIn("--regression-reason", self.sends[-1]["message"])

    def test_direct_run_cannot_turn_a_declined_regression_into_a_decision(self):
        self.start_queue()
        self.current.update(outcomes={"figure-five": [[21, "try1", "regression-deferred", None]]},
                            artifacts={"research/direct.log": "direct-run"})
        self.current["queue"]["update"] = dict(id="figure-five", status="decide",
                                               verdict="Passed", action_taken="Ran directly",
                                               artifacts=["research/direct.log"])
        self.step(self.state)
        queue = self.state["work_queue"]
        self.assertNotIn("figure-five", queue["decided"])
        self.assertIn("figure-five", queue["deferred"])
        self.assertEqual(queue["active"]["id"], "figure-six")

    def test_queue_wakes_matching_attempt_once_across_restart(self):
        self.start_queue()
        self.current["queue"]["update"] = dict(id="figure-five", status="wait",
                                               wake_file="attempt-1/result.json")
        self.current.update(wake_file="attempt-1/result.json", cuda_runner_active=True)
        self.step(self.state)
        self.assertEqual(len(self.sends), 1)
        self.state = self.module["load_state"]()
        self.current.update(wake=31, cuda_runner_active=False, run_status="passed",
                            run_work_id="figure-five")
        self.step(self.state)
        self.assertEqual(len(self.sends), 2)
        self.assertIn("attempt-1/result.json", self.sends[-1]["message"])
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["completion_wakes"], 1)
        self.assertEqual(self.sends[-1]["sessionKey"], "agent:main:main")

    def test_openclaw_yield_waits_for_analysis_then_consumes_completed_runs(self):
        self.start_queue()
        self.current["outcomes"] = {"figure-five": [[31, "seed7", "passed", None]]}
        gateway = self.gateway
        info = dict(waitingForBackgroundProcess=True, backgroundProcessCount=1,
                    yieldWaitReasons=["background-command"])

        def call(method, params):
            response = gateway(method, params)
            if method == "chat.history":
                response.update(sessionInfo=info, pendingInputs={"items": [], "total": 28, "queuedCount": 0})
            return response

        self.module["call"] = call
        for _ in range(3):
            self.step(self.state)
        self.assertEqual(len(self.sends), 1)
        self.assertEqual(self.state["work_queue"]["recoveries"], 0)
        self.assertNotEqual(self.state.get("last_cleanup_run_id"), self.state["run_id"])
        info.clear()
        self.step(self.state)
        self.assertIn("seed7/result.json", self.sends[-1]["message"])
        self.assertEqual(len(self.sends), 2)
        self.assertEqual(self.state["work_queue"]["recoveries"], 0)

    def test_queue_defers_until_dependency_changes_without_replaying_closed_decision(self):
        self.start_queue()
        self.current["queue"]["update"] = dict(id="figure-five", status="defer",
                                               reason="Missing source transcription",
                                               dependency="transcription.md")
        self.current["dependencies"] = {"transcription.md": 10}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-six")
        self.current["queue"]["update"] = dict(id="figure-six", status="decide", verdict="Mismatch",
                                               action_taken="Removed unsuitable estimator",
                                               artifacts=["research/estimator.md"])
        self.current["artifacts"] = {"research/estimator.md": "digest"}
        self.step(self.state)
        self.assertIsNone(self.state["work_queue"]["active"])
        self.current["dependencies"]["transcription.md"] = 15
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-five")
        self.assertIn("figure-six", self.state["work_queue"]["decided"])

    def test_defer_preserves_an_804_character_reason_with_a_real_wake_dependency(self):
        self.start_queue()
        reason = "Missing a legible source. ".ljust(803, "x") + "."
        self.current["queue"]["update"] = dict(id="figure-five", status="defer", reason=reason,
                                               dependency="source-scan.png", artifacts=["research/finding.md"])
        self.current["artifacts"] = {"research/finding.md": "verified-finding"}
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertIn("figure-five", work["deferred"])
        self.assertEqual(work["deferred"]["figure-five"]["reason"], reason)
        self.assertEqual(work["deferred"]["figure-five"]["finding"]["entry"], "fixture")
        self.assertEqual(work["active"]["id"], "figure-six")

    def test_own_findings_note_cannot_be_its_own_external_wake_condition(self):
        self.start_queue()
        note = "angle_finding.md"
        update = dict(id="figure-five", status="defer", reason="Missing a legible source.",
                      dependency=note, artifacts=["/sandbox/.openclaw/research/" + note])
        self.current["queue"]["update"] = update
        self.current["dependencies"] = {note: 172}
        self.current["artifacts"] = {update["artifacts"][0]: "verified-finding"}
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertNotIn("figure-five", work["deferred"])
        self.assertIn("actual missing input", work["last_issue"])
        update["dependency"] = "source-scan.png"
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["deferred"]["figure-five"]["dependency"], "source-scan.png")

    def test_compaction_holds_new_handoff_until_run_has_finished(self):
        self.current = dict(self.current, handoff=30)
        # The session list can report idle while chat.history still has the run.
        compaction = {"stream": "compaction", "data": {"phase": "start"}, "ts": 1000}
        self.in_flight_run = {"events": [compaction]}
        self.step(self.state)
        self.assertFalse(self.sends)
        status = json.loads((Path(self.directory.name) / "research-status.json").read_text())
        self.assertEqual(status["phase"], "compacting")
        self.in_flight_run["events"].append(
            {"stream": "compaction", "data": {"phase": "end"}, "ts": 1010}
        )
        self.step(self.state)
        self.assertFalse(self.sends, "The same turn resumes after compaction")
        self.in_flight_run = None
        self.step(self.state)
        self.assertEqual(len(self.sends), 1)

    def test_continuation_stays_on_replacement_session(self):
        self.state["session_key"] = "agent:main:pr76-resumed"
        self.rows[0]["key"] = self.state["session_key"]
        self.current = dict(self.current, handoff=30)
        self.step(self.state)
        self.assertEqual(self.sends[0]["sessionKey"], self.state["session_key"])

    def test_disk_full_suppresses_dispatch_until_space_returns(self):
        self.current = dict(self.current, mode="blocked", workspace_free_bytes=0)
        for _ in range(2):
            self.step(self.state)
        self.assertEqual(len(self.sends), 1)
        self.assertIn("workspace NVMe", self.sends[0]["message"])
        status = json.loads((Path(self.directory.name) / "research-status.json").read_text())
        self.assertEqual(status["phase"], "waiting-for-disk-space")
        self.current = dict(self.current, disk_recovery="continue", handoff_digest="more-to-clean")
        self.step(self.state)
        self.step(self.state)
        self.assertEqual(len(self.sends), 2)
        self.current = dict(self.current, disk_recovery="exhausted", handoff_digest="no-more-candidates")
        self.step(self.state)
        self.assertEqual(len(self.sends), 2)
        self.current["workspace_free_bytes"] = 497 * 1024 ** 2
        self.step(self.state)
        self.assertEqual(len(self.sends), 3)
        self.assertNotIn("waiting_for_disk", self.state)

    def test_turn_scratch_cleanup_waits_for_workers_and_runs_once(self):
        cleanups = []

        def sandbox(*args):
            if args[-1] == self.module["CLEAN_TURN_SCRATCH"]:
                cleanups.append(self.state["run_id"])
                return {"cleaned": True}
            return self.current

        self.module["sandbox"] = sandbox
        self.rows.append(dict(key="agent:main:subagent:reader", hasActiveRun=True))
        self.step(self.state)
        self.assertFalse(cleanups)
        self.rows.pop()
        self.step(self.state)
        self.step(self.state)
        self.assertEqual(cleanups, ["prior-turn"])

    def test_full_disk_releases_controller_reserve(self):
        reserve = self.module["RECOVERY_RESERVE"]
        reserve.touch()
        with patch.object(self.module["shutil"], "disk_usage", return_value=type("Usage", (), {"free": 0})()):
            self.module["maintain_recovery_reserve"]()
        self.assertFalse(reserve.exists())

    def test_failed_compaction_backs_off_without_opening_a_chat(self):
        self.current = dict(self.current, handoff=30)
        self.rows[0].update(totalTokens=448437, contextTokens=500000,
                            model="muse", modelProvider="muse-main", thinkingLevel="ultra")
        self.in_flight_run = {"events": [{"stream": "compaction", "data": {"phase": "start"}}]}
        self.step(self.state)
        self.assertFalse(self.created)
        self.assertFalse(self.compactions)
        self.in_flight_run = None
        with patch.object(self.module["time"], "time", return_value=1000):
            self.step(self.state)
        self.assertEqual(self.compactions, ["agent:main:main"])
        self.assertFalse(self.created)
        self.assertFalse(self.sends)
        self.assertEqual(self.state["session_id"], "primary-id")
        with patch.object(self.module["time"], "time", return_value=1030):
            self.step(self.state)
        self.assertEqual(len(self.compactions), 1)
        self.compaction_reply = {"ok": True, "compacted": True, "key": "agent:main:main",
                                 "result": {"tokensBefore": 448437, "tokensAfter": 8309}}
        with patch.object(self.module["time"], "time", return_value=1061):
            self.step(self.state)
        self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")

    def test_compaction_rpc_failure_preserves_the_session(self):
        self.current = dict(self.current, handoff=30)
        self.rows[0].update(totalTokens=350403, contextTokens=500000)

        def fail_compaction(*args, **kwargs):
            if args[:3] == ("openclaw", "sessions", "compact"):
                raise subprocess.CalledProcessError(1, args)
            return self.sandbox(*args, **kwargs)

        self.module["sandbox"] = fail_compaction
        self.step(self.state)
        self.assertFalse(self.sends)
        self.assertFalse(self.created)
        self.assertIn("compaction_retry_at", self.state)

    def test_requested_compaction_runs_below_the_automatic_threshold(self):
        self.rows[0].update(totalTokens=80000, contextTokens=500000)
        self.module["COMPACT_REQUEST"].touch()
        self.compaction_reply = {"ok": True, "compacted": True, "key": "agent:main:main",
                                 "result": {"tokensBefore": 80000, "tokensAfter": 5000}}
        self.step(self.state)
        self.assertEqual(self.compactions, ["agent:main:main"])
        self.assertFalse(self.sends)
        self.step(self.state)
        self.assertEqual(len(self.compactions), 1)

    def test_fresh_paper_starts_once_and_resumes_the_saved_session(self):
        args = Namespace(init="fresh-paper", title="A different paper", source="/sandbox/paper.pdf",
                         revision="a" * 40, gpu_uuid="GPU-11111111-1111-1111-1111-111111111111")
        self.module["SANDBOX"] = "fresh-paper-sandbox"
        seeded = []

        def sandbox(*command):
            if command[2] == self.module["INITIALIZE_SANDBOX"]:
                self.assertTrue(all(len(arg.encode()) < 32768 for arg in command[3:]))
                seeded.append(json.loads("".join(command[3:])))
                return {"initialized": True}
            return self.current

        self.module["sandbox"] = sandbox
        state = self.module["initialize"](args)
        self.assertEqual(self.module["initialize"](args), state)
        self.assertEqual(len(seeded), 1)
        project, files = seeded[0]
        self.assertEqual(project["source"], args.source)
        self.assertEqual(project["sandbox"], "fresh-paper-sandbox")
        self.assertEqual(json.loads(files["research/paper-benchmarks.json"]), {})
        self.assertEqual(files["research/decision_evidence.py"], SCRIPT.with_name("decision_evidence.py").read_text())
        self.assertEqual(files["research/research_ids.py"], SCRIPT.with_name("research_ids.py").read_text())
        self.assertEqual(len(self.sends), 1)
        self.assertEqual(self.sends[0]["sessionKey"], "agent:main:fresh-paper")
        self.assertTrue(self.sends[0]["idempotencyKey"].startswith("fresh-paper-visible-"))
        with self.assertRaisesRegex(ValueError, "different reproduction"):
            self.module["initialize"](Namespace(**{**vars(args), "source": "another.pdf"}))

    def test_empty_benchmark_catalog_reports_no_metrics(self):
        runner = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))
        catalog = Path(self.directory.name) / "paper-benchmarks.json"
        catalog.write_text("{}\n")
        self.assertEqual(runner["benchmark_status"](catalog), {})

    def test_fresh_broken_engine_routes_to_diagnosis_and_keeps_paper_intake(self):
        args = Namespace(init="fresh", title="Paper", source="10.1000/trial",
                         revision="a" * 40, gpu_uuid="GPU-11111111-1111-1111-1111-111111111111")
        self.module["SANDBOX"] = "fresh-sandbox"
        with patch.dict(os.environ, ARC_ENGINE_STARTUP_FAILURE="1"):
            state = self.module["initialize"](args)
        self.assertEqual(state["work_queue"]["active"]["id"], "engine-startup")
        self.assertEqual(state["work_queue"]["ready"][0]["id"], "paper-intake")
        self.assertEqual(len(self.sends), 1)
        self.assertIn("engine-check/baseline", self.briefs[-1]["next_action"])

    def test_curve_needs_complete_comparable_coverage_and_every_point_to_close(self):
        runner = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))
        path = Path(self.directory.name) / "paper-benchmarks.json"
        series = {"source": "Figure 2", "curve_points": {
            "early": {"target": 0.4, "observations": [0.42, 0.38], "evidence": "a.md"},
            "late": {"target": 0.2, "observations": [0.24], "evidence": "b.md"},
        }}

        def plan():
            path.write_text(json.dumps({"series": series}))
            return runner["benchmark_plan"](path)

        self.assertEqual(plan()["states"]["series"], "open")
        self.assertEqual(plan()["scores"]["series"]["largest_gap"], "late")
        self.assertEqual(plan()["scores"]["series"]["error_pct"], 20)
        self.assertEqual(plan()["scores"]["series"]["within"], 1)
        series["curve_points"]["late"]["observations"] = [0.2]
        self.assertEqual(plan()["states"]["series"], "open")
        series.update(coverage_complete=True, provisional=True)
        self.assertEqual(plan()["states"]["series"], "open")
        series["provisional"] = False
        self.assertEqual(plan()["states"]["series"], "closed")
        series["curve_points"]["zero"] = {"target": 0, "observations": [0.01], "evidence": "z.md"}
        self.assertEqual(plan()["states"]["series"], "open")
        self.assertIsNone(plan()["scores"]["series"]["error_pct"])

    def test_open_measured_gap_is_ranked_ahead_of_smaller_gap(self):
        self.current["benchmarks"] = {
            "states": {"figure-five": "open", "figure-six": "open"},
            "scores": {"figure-five": {"error_pct": 7}, "figure-six": {"error_pct": 24}},
        }
        self.start_queue()
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-six")
        self.assertEqual(self.briefs[-1]["score"]["error_pct"], 24)

    def read_curve(self, series):
        catalog = Path(self.directory.name) / "paper-benchmarks.json"
        catalog.write_text(json.dumps({"duration": series}))
        runner = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))
        plan = runner["benchmark_plan"](catalog)
        self.current.update(panels=plan.pop("panels"), targets=plan.pop("targets"),
                            references=plan.pop("references"), benchmarks=plan)
        return plan

    def unscored_curve(self):
        self.stagnant_queue()
        self.current["queue"] = dict(version=2, proposals=[])
        series = dict(source="paper", provisional=True, curve_points={
            "early": dict(target=10, observations=[]), "late": dict(target=15, observations=[])})
        score = self.read_curve(series)["scores"]["duration"]
        for d in self.state["work_queue"]["decided"].values():
            d.update(score_before=score, score_after=score, panel_change=dict(status="unchanged", compared=0))
        return series

    def test_unscored_curve_preempts_a_prepared_sweep_once_and_survives_restart(self):
        series = self.unscored_curve()
        self.current["queue"]["update"] = dict(id="sweep", metric="duration", status="run",
                                               batch="scan", configs=["scan.yaml"], next_action="Inspect")
        self.step(self.state)
        brief = self.briefs[-1]
        self.assertEqual(brief["kind"], "benchmark-review")
        self.assertEqual(brief["scoring_gap"]["unmeasured"], ["early", "late"])
        self.assertIn("before_run", brief)
        self.assertFalse(self.state["work_queue"].get("batch"))
        self.state = self.module["load_state"]()
        self.current["queue"] = dict(version=2, update=dict(
            id=brief["id"], status="defer", dependency="units.pdf", reason="No comparison scale"))
        series["curve_points"] = dict(reversed(list(series["curve_points"].items())))
        self.read_curve(series)
        self.step(self.state)
        self.assertEqual(self.briefs[-1]["source_check"], "units.pdf")
        self.assertEqual(self.briefs[-1]["id"], brief["id"])
        self.assertIn("paper_search", self.briefs[-1]["next_action"])
        self.state = self.module["load_state"]()
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertIn(brief["id"], work["deferred"])
        self.assertEqual(work["active"]["id"], "sweep")
        self.assertFalse(work.get("batch"))
        self.assertEqual(work["stalled"]["duration"]["review"], brief["id"])
        self.assertEqual(sum("source_check" in b for b in self.briefs), 1)

    def test_source_lookup_yields_to_an_independent_scoreable_task(self):
        self.unscored_curve()
        self.step(self.state)
        key = self.briefs[-1]["id"]
        self.current["benchmarks"]["states"]["other"] = "open"
        proposal = dict(id="control", benchmark="other", decision="Test control", criterion="Result",
                        next_action="Reduce a comparable control")
        self.current["queue"] = dict(version=2, proposals=[proposal], update=dict(
            id=key, status="defer", dependency="mapping.pdf", reason="Input unavailable"))
        self.step(self.state)
        self.assertEqual(self.briefs[-1]["id"], "control")
        self.assertIn(key, self.state["work_queue"]["deferred"])
        self.current["queue"] = dict(version=2, update=dict(
            id="control", status="decide", artifacts=["research/control.json"],
            verdict="Control confirmed", action_taken="Compared"))
        self.current["artifacts"] = {"research/control.json": "recorded"}
        self.step(self.state)
        self.assertEqual(self.briefs[-1]["id"], key)
        self.assertEqual(self.briefs[-1]["source_check"], "mapping.pdf")

    def test_score_distinguishes_missing_target_measurement_verification_and_fit(self):
        series = dict(source="paper", curve_points={"unknown": dict(target=None),
                      "given": dict(target=10), "outside": dict(target=1, observations=[1.5], evidence="a")})
        plan = self.read_curve(series)
        self.assertEqual(plan["gaps"]["duration"], dict(missing_targets=["unknown"], unmeasured=["given"],
                                                        unverified=False, incomplete_coverage=True))
        self.assertEqual(plan["scores"]["duration"]["largest_gap"], "outside")
        for row in series["curve_points"].values():
            row.update(target=20, observations=[21], evidence="verified.json")
        series.update(coverage_complete=True, provisional=True)
        plan = self.read_curve(series)
        self.assertEqual(plan["states"]["duration"], "open")
        self.assertTrue(plan["gaps"]["duration"]["unverified"])
        series["provisional"] = False
        plan = self.read_curve(series)
        self.assertEqual(plan["states"]["duration"], "closed")
        self.assertFalse(plan["gaps"])

    def test_stalled_comparison_does_not_start_an_unscored_batch_during_other_work(self):
        self.unscored_curve()
        self.step(self.state)
        work = self.state["work_queue"]
        work["active"] = dict(id="other", benchmark="different")
        self.state["event"]["queue"] = dict(version=2, update=dict(
            id="scan", benchmark="duration", status="run", batch="again",
            configs=["scan.yaml"], output_gib=1, next_action="Scan more"))
        self.in_flight_run = {"events": []}
        self.step(self.state)
        self.assertNotIn("overlap_turn", work)
        self.assertFalse(work.get("batch"))

    def test_scoring_review_wakes_on_evidence_and_keeps_existing_regression_rules(self):
        series = self.unscored_curve()
        self.step(self.state)
        key = self.briefs[-1]["id"]
        self.current["queue"]["update"] = dict(
            id=key, status="defer", dependency="mapping.pdf", reason="No units in original")
        self.step(self.state)
        self.assertEqual(self.briefs[-1]["source_check"], "mapping.pdf")
        self.step(self.state)
        self.assertIn(key, self.state["work_queue"]["deferred"])
        self.current["dependencies"] = {"mapping.pdf": 100}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], key)
        self.assertEqual(self.state["work_queue"]["active"]["kind"], "benchmark-review")
        for row in series["curve_points"].values():
            row.update(observations=[row["target"]], evidence="measurement.json")
        series.update(coverage_complete=True, provisional=False)
        path = Path(self.directory.name) / "paper-benchmark-progress.json"
        path.write_text(json.dumps(dict(credited_closed_metrics=["already-closed"])))
        plan = self.read_curve(series)
        self.current["queue"]["update"] = dict(id=key, status="decide", verdict="Verified conditions",
            action_taken="Measured both", artifacts=["research/paper-benchmarks.json", "research/measurement.json"])
        self.current["artifacts"] = {"research/paper-benchmarks.json": "new", "research/measurement.json": "data"}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["decided"][key]["metric_state"], "closed")
        self.assertEqual(plan["credits"], ["duration"])
        eligible = self.module["regression_eligible"]
        self.assertFalse(eligible(dict(benchmark="duration", regression=True), plan))
        self.assertTrue(eligible(dict(benchmark="different", regression=True), plan))

    def test_scoring_review_needs_changed_measurement_and_support_but_keeps_uncertainty(self):
        series = self.unscored_curve()
        self.step(self.state)
        key = self.briefs[-1]["id"]
        paths = ["research/paper-benchmarks.json", "research/reduction.json"]
        self.current["queue"]["update"] = dict(id=key, status="decide", verdict="Measured",
                                               action_taken="Aligned units", artifacts=paths)
        self.current["artifacts"] = dict(zip(paths, ["catalog", "support"]))
        self.step(self.state)
        self.assertIn("scoring gap is unchanged", self.sends[-1]["message"])
        self.assertNotIn(key, self.state["work_queue"]["decided"])
        series["curve_points"]["early"].update(observations=[10.4], evidence="reduction.json")
        plan = self.read_curve(series)
        self.step(self.state)
        item = self.state["work_queue"]["decided"][key]
        self.assertTrue(item["resolved_gap"])
        self.assertEqual(item["panel_change"]["added"], 1)
        self.assertTrue(item["score_after"]["provisional"])
        self.assertEqual(item["metric_state"], "open")
        self.assertEqual(plan["credits"], [])
        self.assertNotIn("duration", self.state["work_queue"]["stalled"])

    def test_review_cannot_count_a_changed_target_removed_point_or_lost_replicate(self):
        series = self.unscored_curve()
        series["curve_points"]["early"].update(observations=[10, 11], evidence="summary.json")
        self.read_curve(series)
        self.step(self.state)
        work = self.state["work_queue"]
        resolved = self.module["resolved_gap"]
        series["curve_points"]["late"].update(observations=[15], evidence="late.json")
        self.read_curve(series)
        self.assertTrue(resolved(work, self.current))
        for point, patch_data in (("late", dict(target=20)), ("early", dict(observations=[10])),
                                  ("early", dict(unit="minutes"))):
            with patch.dict(series["curve_points"][point], patch_data):
                self.read_curve(series)
                self.assertFalse(resolved(work, self.current))
        del series["curve_points"]["early"]
        self.read_curve(series)
        self.assertFalse(resolved(work, self.current))

    def test_saved_measurement_can_inform_research_without_closing_paper_comparison(self):
        self.unscored_curve()
        work = self.state["work_queue"]
        work["decided"] = {}
        fact = dict(id="measurement", benchmark="duration", status="completed", path="batches/test/result.json",
                    evidence_entry="archived", runs=[dict(status="passed", analysis="digest")])
        work["deferred"] = {
            "measurement": dict(id="measurement", benchmark="duration", decision="Where is the simulated peak?",
                                criterion="Locate peak", next_action="Review", baseline_point="early",
                                baseline_finished=True, finalize_only=True, batch_receipt=fact["path"],
                                goal=10, receipts={"one": fact}),
            "next": dict(id="next", benchmark="duration", decision="Does the peak move?", criterion="Measure",
                         next_action="Check", goal=10, gate="prerequisite", requires=["measurement"])}
        self.step(self.state)
        self.assertIn("outcome=provisional", self.briefs[-1]["measurement"])
        self.assertEqual(self.briefs[-1]["id"], "measurement")
        step = dict(id="measurement", status="decide", outcome="provisional",
                    verdict="Early peak", action_taken="Recorded model result", artifacts=["research/peak.json"])
        self.current["artifacts"] = {"research/peak.json": "new"}
        self.current["queue"]["update"] = step
        self.step(self.state)
        self.assertIn("limitation", self.sends[-1]["message"])
        step["limitation"] = "No verified unit conversion"
        self.state = self.module["load_state"]()
        self.step(self.state)
        resumed = self.module["load_state"]()["work_queue"]
        row = resumed["decided"]["measurement"]
        self.assertEqual(row["provisional_result"]["observation"], "archived")
        self.assertEqual(row["metric_state"], "open")
        self.assertEqual(row["score_after"]["measured"], 0)
        self.assertFalse(row.get("resolved_gap"))
        self.assertEqual(resumed["active"]["id"], "next")
        self.assertEqual(self.briefs[-1]["provisional_inputs"]["measurement"], step["limitation"])
        self.assertEqual(self.module["STORE"].progress()["last_hour"]["provisional_findings"], 1)
        self.assertFalse(resumed.get("batch"))

    def test_unscored_baseline_requires_point_and_evidence_and_must_then_be_scored(self):
        series = self.unscored_curve()
        self.step(self.state)
        key = self.briefs[-1]["id"]
        update = dict(id=key, status="run", configs=["sample.yaml"], batch="baseline",
                      output_gib=1, next_action="Compare point")
        self.current["queue"]["update"] = update
        self.step(self.state)
        self.assertIn("update.point", self.sends[-1]["message"])
        update.update(point="early", artifacts=["research/map.json"])
        self.current["artifacts"] = {"research/map.json": "scale"}
        calls = []

        def submit(*args, **kwargs):
            if args[1] == self.module["BATCH_SCRIPT"]:
                calls.append(json.loads(args[2]))
                return {"status": "completed", "path": "batches/test/result.json"}
            return self.sandbox(*args, **kwargs)

        self.module["sandbox"] = submit
        self.step(self.state)
        self.assertEqual(len(calls), 1)
        update["batch"] = "repeat"
        self.step(self.state)
        self.assertEqual(len(calls), 1)
        self.assertIn("completed baseline", self.sends[-1]["message"])
        series["curve_points"]["late"].update(observations=[15], evidence="unrelated.json")
        self.read_curve(series)
        self.assertFalse(self.module["resolved_gap"](self.state["work_queue"], self.current))

    def test_cycle_can_be_replanned_without_waiving_other_prerequisites(self):
        self.start_queue()
        first = self.state["work_queue"]["active"]
        second = self.state["work_queue"]["ready"][0]
        second.update(requires=[first["id"], "other-input"])
        self.current["queue"] = dict(version=2, update=dict(
            id=first["id"], status="defer", dependency=second["id"], reason="Needs the control"))
        self.step(self.state)
        self.assertEqual(set(self.briefs[-1]["cycle"]), {first["id"], second["id"]})
        proposal = self.briefs[-1]["proposals"][0]
        self.state = self.module["load_state"]()
        self.current["queue"] = dict(version=2, proposals=[dict(proposal, requires=[],
            next_action="Test original inputs", independent_because="Control uses baseline")])
        self.step(self.state)
        self.assertIn(second["id"], self.state["work_queue"]["deferred"])
        self.assertEqual(sum("cycle" in b for b in self.briefs), 1)
        self.current["queue"]["proposals"][0]["requires"] = ["other-input"]
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertFalse(work["dependency_cycle"])
        self.assertEqual(work["deferred"][second["id"]]["requires"], ["other-input"])
        self.assertFalse(work["decided"])
        work["decided"]["other-input"] = dict(id="other-input", benchmark="external",
                                              evidence={"entry": "recorded"}, decision="Check")
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], second["id"])
        self.current["queue"] = dict(version=2, update=dict(
            id=second["id"], status="decide", artifacts=["research/control.json"],
            verdict="Control measured", action_taken="Registered"))
        self.current["artifacts"] = {"research/control.json": "control"}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], first["id"])
        self.assertNotIn(first["id"], self.state["work_queue"]["decided"])

    def test_moving_from_one_of_29_to_two_of_34_can_be_coverage_only(self):
        runner = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))
        path = Path(self.directory.name) / "paper-benchmarks.json"
        points = {str(i): dict(target=100, observations=[100 if i == 0 else 120], evidence="initial")
                  for i in range(29)}

        def read():
            path.write_text(json.dumps({"figure-five": dict(source="paper", provisional=True, curve_points=points)}))
            plan = runner["benchmark_plan"](path)
            self.current.update(panels=plan.pop("panels"), benchmarks=plan)
            return plan["scores"]["figure-five"]["within"]

        self.assertEqual(read(), 1)
        self.start_queue()
        points.update({str(i): dict(target=100, observations=[100 if i == 29 else 120], evidence="controls")
                       for i in range(29, 34)})
        self.assertEqual(read(), 2)
        self.current["queue"]["update"] = dict(id="figure-five", status="decide", verdict="Added controls",
                                               action_taken="Registered controls", artifacts=["research/comparison.json"])
        self.current["artifacts"] = {"research/comparison.json": "digest"}
        self.step(self.state)
        change = self.state["work_queue"]["decided"]["figure-five"]["panel_change"]
        self.assertEqual(change["status"], "coverage-only")
        self.assertEqual((change["compared"], change["added"], change["entered"]), (29, 5, 0))
        self.assertEqual((change["improved"], change["worsened"]), (0, 0))
        self.assertTrue(change["provisional"])

    def test_fixed_comparisons_detect_regression_or_altered_reference(self):
        runner = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))
        path = Path(self.directory.name) / "paper-benchmarks.json"
        points = dict(a=dict(target=100, observations=[120, 105], evidence="A"),
                      b=dict(target=0, observations=[0], evidence="B"))
        metric = dict(source="paper", unit="seconds", coverage_complete=True, curve_points=points)

        def panel():
            path.write_text(json.dumps({"curve": metric}))
            return runner["benchmark_plan"](path)["panels"]["curve"]

        before = panel()
        change = lambda: self.module["panel_change"](before, panel())
        points["a"]["observations"] = [103, 105]
        self.assertEqual(change()["status"], "improved")
        self.assertEqual(change()["entered"], 1)
        points["b"]["observations"] = [0.01]
        self.assertEqual(change()["status"], "mixed")
        self.assertEqual(change()["left"], 1)
        points["a"]["observations"] = [120, 105]
        self.assertEqual(change()["status"], "regressed")
        points["b"]["observations"] = [0]
        self.assertEqual(change()["status"], "unchanged")
        for attr, value in (("target", 120), ("observations", [105]), ("unit", "hours"), ("source", "other")):
            with patch.dict(points["a"], {attr: value}):
                self.assertEqual(change()["status"], "reference-changed", attr)
        del points["a"]
        self.assertEqual(change()["status"], "reference-changed")

    def stagnant_queue(self):
        score = dict(points=34, measured=34, within=2, largest_gap="control/0.5",
                     error_pct=192.42424, provisional=True)
        plan = dict(states={"duration": "open", "response": "open"}, scores={"duration": score})
        history = {}
        for name in ("control-check", "sensitivity", "gap-fit"):
            history[name] = dict(id=name, benchmark="duration", decision=name, verdict="No improvement",
                                 score_before=score, score_after=score, artifacts={f"research/{name}.md": name})
        self.state["work_queue"] = dict(ready=[], deferred={}, decided=history, active=None, wake=None,
                                        planning_goal=None, recoveries=0, completion_wakes=0,
                                        rejected_updates=0, recovery=False)
        proposals = [dict(id="refresh-5", benchmark="engine-candidate", decision="Refresh acceptance package",
                          criterion="Check report", next_action="Rewrite status"),
                     dict(id="extend-grid", benchmark="response", decision="Extend parameter grid",
                          criterion="Measure baseline", next_action="Prepare more configs")]
        self.current.update(benchmarks=plan, engine_source="original", latest_binary="old-bin",
                            queue=dict(version=2, proposals=proposals))

    def test_engine_investigation_does_not_repeat_across_renamed_decisions_or_legacy_job_ids(self):
        self.stagnant_queue()
        ref = dict(point="control/0.5", target="0.2", observations=["0.58", "0.57"],
                   provisional=True, source="Paper", evidence="prior.json")
        self.current["references"] = {"duration": ref}
        self.step(self.state)
        work = self.state["work_queue"]
        previous = work["active"]
        self.assertEqual(previous["kind"], "engine-test")
        self.current["queue"]["update"] = dict(id=previous["id"], status="defer",
                                               dependency="source.pdf", reason="Source needed")
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertEqual(work["active"]["id"], "extend-grid")
        investigate = self.module["engine_investigation"]
        work["decided"]["one-more"] = dict(work["decided"]["gap-fit"], id="one-more")
        self.assertIsNone(investigate(work, self.current))
        old = work["deferred"].pop(previous["id"])
        old["id"] = "engine-former-id"
        work["deferred"][old["id"]] = old
        self.current["references"]["duration"] = dict(ref, observations=["0.57", "0.58"], evidence="renamed.json")
        self.assertIsNone(investigate(work, self.current))
        self.current["engine_source"] = "different"
        self.assertNotEqual(investigate(work, self.current)["id"], previous["id"])
        self.current["engine_source"] = "original"
        self.current["references"]["duration"]["target"] = "0.3"
        self.assertNotEqual(investigate(work, self.current)["id"], previous["id"])

    def test_before_build_exclusion_is_evidence_but_never_a_tested_engine_dependency(self):
        self.stagnant_queue()
        self.step(self.state)
        investigation = self.state["work_queue"]["active"]["id"]
        self.assertIn("ruled-out", self.briefs[-1]["before_edit"])
        self.current["artifacts"] = {"research/bound.json": "new-study"}
        handoff = self.current["queue"]
        handoff["update"] = dict(id=investigation, status="decide", outcome="ruled-out",
                                  artifacts=["research/bound.json"], verdict="Bound below observed gap",
                                  action_taken="Calculated the largest possible effect")
        handoff["proposals"].append(dict(id="uses-candidate", benchmark="duration", requires=[investigation],
                                         decision="Use candidate", criterion="Check result",
                                         next_action="Sample the change"))
        self.step(self.state)
        work = self.module["load_state"]()["work_queue"]
        finding = work["decided"][investigation]
        self.assertEqual(finding["engine_result"], "ruled-out-by-analysis")
        self.assertNotIn("engine_trial", finding)
        self.assertEqual(work["deferred"]["uses-candidate"]["gate"], "prerequisite")
        self.assertEqual(work["active"]["id"], "extend-grid")
        totals = self.module["STORE"].progress()["last_hour"]
        self.assertEqual(totals["ruled_out_by_analysis"], 1)
        self.assertEqual(totals["tested_engine_changes"], 0)
        self.assertEqual(totals["improved_panels"], 0)

    def test_prebuild_finding_cannot_bypass_a_comparison_or_change_the_target(self):
        self.stagnant_queue()
        self.step(self.state)
        item = self.state["work_queue"]["active"]
        rule = self.module["rule_out_error"]
        update = dict(artifacts=["research/bound.json"])
        self.assertIsNone(rule(item, self.current, update, None))
        cases = [dict(engine_source="changed"), dict(latest_binary="new-bin"),
                 dict(outcomes={item["id"]: [[10, "trial", "passed", None]]}),
                 dict(benchmarks={"scores": {"duration": {"within": 3}}})]
        for changed in cases:
            self.assertTrue(rule(item, dict(self.current, **changed), update, None))
        self.assertTrue(rule(dict(item, comparison_review=True), self.current, update, None))
        self.assertTrue(rule(item, self.current, dict(artifacts=["research/paper-benchmarks.json"]), None))

    def test_stagnant_measured_gap_preempts_sweeps_and_ignores_report_refresh(self):
        self.stagnant_queue()
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertEqual(work["active"]["benchmark"], "duration")
        self.assertEqual(work["active"]["kind"], "engine-test")
        self.assertIn("control/0.5", self.sends[-1]["message"])
        self.assertIn("sensitivity.md", json.dumps(self.briefs[-1]["related"]))
        self.assertNotIn("sensitivity.md", self.sends[-1]["message"])
        self.assertEqual([x["id"] for x in work["ready"]], ["extend-grid"])
        work_id = work["active"]["id"]
        self.current["artifacts"] = {"research/verdict.md": "file"}
        self.current["queue"]["update"] = dict(id=work_id, status="decide", artifacts=["research/verdict.md"],
                                               verdict="Still open", action_taken="Wrote summary")
        self.step(self.state)
        self.assertNotIn(work_id, self.state["work_queue"]["decided"])
        self.assertIn("engine", self.state["work_queue"]["last_issue"])
        self.current.update(engine_source="changed", engine_runs={
            work_id: [["run1", "changed", "new-bin", ["duration"], None]]})
        self.assertIsNone(self.module["tested_engine_change"](work["active"], self.current))
        self.current["gpu_checks"] = {"run1": 62}
        self.step(self.state)
        updated = self.state["work_queue"]
        self.assertEqual(updated["decided"][work_id]["engine_trial"]["gpu_tests_passed"], 62)
        self.assertEqual(updated["active"]["id"], "extend-grid")
        self.assertEqual(updated["decided"][work_id]["engine_result"], "tested-change-retained")
        self.assertEqual(updated["decided"][work_id]["metric_state"], "open")

    def test_reverted_trial_with_a_missing_scan_returns_once_for_numerical_review(self):
        self.stagnant_queue()
        self.step(self.state)
        work = self.state["work_queue"]
        entry, work["active"] = work["active"], None
        work_id = entry["id"]
        entry.update(dependency="unavailable-scan.png", goal=10, reason="Moved away from 0.326")
        work["deferred"][work_id] = entry
        self.current.update(engine_runs={work_id: [["run1", "new", "new-bin", ["duration"], None]]},
                            gpu_checks={"run1": 62}, references={"duration": dict(
                                point="control/0.5", target="0.198", observations=["0.5778"],
                                evidence="initial.json", provisional=True)})
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], work_id)
        self.assertEqual(self.briefs[-1]["reference"]["target"], "0.198")
        self.assertEqual(self.briefs[-1]["reference"]["evidence"], "initial.json")
        self.assertIn("run1", self.briefs[-1]["runs"])
        self.current["queue"]["update"] = dict(id=work_id, status="compare",
                                               artifacts=["research/initial.json", "research/after.json"],
                                               path=["up", "empirical", "0.5"])
        self.current["artifacts"] = {"research/initial.json": "initial", "research/after.json": "candidate"}
        self.current["comparison"] = dict(baseline="0.577815746", candidate="0.528621698", run="run1")
        self.step(self.state)
        trial = self.state["work_queue"]["active"]
        self.assertEqual(trial["comparison"]["direction"], "closer")
        self.assertEqual(trial["comparison"]["target"], "0.198")
        self.assertAlmostEqual(trial["comparison"]["gap_reduction_pct"], 12.95, places=2)
        self.assertFalse(trial["engine_trial"]["retained"])
        self.assertTrue(trial["comparison"]["provisional"])
        self.assertIn("closer", self.sends[-1]["message"])
        self.assertEqual(self.state["work_queue"]["active"]["id"], work_id)
        self.state = self.module["load_state"]()
        self.current["queue"]["update"] = dict(id=work_id, status="decide", verdict="Candidate closer",
                                               action_taken="Preserved evidence", artifacts=["research/verdict.md"])
        self.current["artifacts"] = {"research/verdict.md": "recorded"}
        self.step(self.state)
        result = self.state["work_queue"]["decided"][work_id]
        self.assertEqual(result["comparison"]["direction"], "closer")
        self.assertEqual(result["engine_result"], "tested-change-reverted")
        self.assertEqual(result["metric_state"], "open")

    def test_distance_to_registered_target_handles_zero_crossings_and_wrong_estimators(self):
        compare = self.module["compare_to_reference"]
        ref = dict(point="up/0.5", target="0.198", observations=["0.5778"], provisional=True)
        pair = dict(baseline="0.577815746", candidate="0.528621698", run="run2")
        self.assertEqual(compare(ref, pair)["direction"], "closer")
        self.assertEqual(compare(ref, dict(pair, candidate="-0.2"))["direction"], "farther")
        self.assertEqual(compare(dict(ref, target="0"), dict(pair, candidate="0"))["direction"], "closer")
        with self.assertRaisesRegex(ValueError, "baseline"):
            compare(ref, dict(pair, baseline="0.5812"))

    def test_comparison_reads_the_same_numeric_path_from_both_cited_files(self):
        directory = Path(self.directory.name)
        archive = runpy.run_path(str(install_helper(directory, "decision_evidence.py")))
        paths = ["research/old.json", "research/new.json"]
        request = dict(status="compare", artifacts=paths, path=["up", "empirical", "0.5"])
        hashes = {}
        for name, run, value in zip(paths, ("old", "new"), (0.577815746, 0.528621698)):
            data = json.dumps({"run_dir": "/sandbox/workspace/build/runs/" + run,
                               "up": {"empirical": {"0.5": value}, "other": {"0.5": value + 0.02}}}).encode()
            (directory / Path(name).name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        read = archive["comparison_values"]
        self.assertEqual(read(request, hashes), dict(baseline="0.577815746", candidate="0.528621698", run="new"))
        with self.assertRaises(ValueError):
            read(dict(request, path=["up", "wrong"]), hashes)
        with self.assertRaises(ValueError):
            read(dict(request, artifacts=[paths[0], paths[0]]), hashes)
        (directory / "new.json").write_text("{}")
        with self.assertRaises(ValueError):
            read(request, hashes)

    def test_plateau_resets_on_improvement_and_respects_closed_or_unmeasured_metrics(self):
        for scenario in ("improved", "closed", "unmeasured", "short"):
            self.stagnant_queue()
            history = self.state["work_queue"]["decided"]
            if scenario == "improved":
                history["gap-fit"]["score_before"] = {"error_pct": 250}
            elif scenario == "closed":
                self.current["benchmarks"]["states"]["duration"] = "closed"
            elif scenario == "short":
                del history["control-check"]
            else:
                self.current["benchmarks"]["scores"]["duration"]["measured"] = 0
            self.step(self.state)
            self.assertEqual(self.state["work_queue"]["active"]["id"], "extend-grid", scenario)

    def test_added_controls_dont_reset_a_plateau_but_smaller_point_errors_do(self):
        for status, expected in (("coverage-only", "duration"), ("improved", "response"),
                                 ("mixed", "response"), ("reference-changed", "response")):
            self.stagnant_queue()
            last = self.state["work_queue"]["decided"]["gap-fit"]
            last["panel_change"] = dict(status=status, compared=29)
            if status == "coverage-only":
                last["score_before"] = dict(last["score_before"], points=29, measured=29, within=1)
            self.step(self.state)
            self.assertEqual(self.state["work_queue"]["active"]["benchmark"], expected, status)

    def test_engine_trial_requires_matching_metric_source_and_binary_even_after_revert(self):
        self.stagnant_queue()
        self.step(self.state)
        active = self.state["work_queue"]["active"]
        verify = self.module["tested_engine_change"]
        self.current["gpu_checks"] = {"attempt": 62}
        for source, binary, metric in (("original", "new-bin", "duration"),
                                       ("new", "old-bin", "duration"), ("new", "new-bin", "other")):
            self.current["engine_runs"] = {active["id"]: [["attempt", source, binary, [metric], None]]}
            self.assertIsNone(verify(active, self.current))
        self.current["engine_runs"] = {active["id"]: [["attempt", "new", "new-bin", ["duration"], None]]}
        self.assertFalse(verify(active, self.current)["retained"])
        self.current["engine_source"] = "untested"
        self.assertIsNone(verify(active, self.current))

    def test_candidate_credit_distinguishes_same_input_control_from_a_new_seed(self):
        self.stagnant_queue()
        self.step(self.state)
        active = self.state["work_queue"]["active"]
        trial = self.module["tested_engine_change"]
        self.current.update(engine_source="candidate", controls={"old-bin": {"duration": {"seed7": "prior"}}})
        self.current["gpu_checks"] = {"tuned": 62, "fixed-input": 62}
        runs = [["tuned", "candidate", "new-bin", ["duration"], "seed123"]]
        self.current["engine_runs"] = {active["id"]: runs}
        self.assertIsNone(trial(active, self.current)["control"])
        runs.append(["fixed-input", "candidate", "new-bin", ["duration"], "seed7"])
        self.assertEqual(trial(active, self.current)["control"], "prior")
        self.assertEqual(trial(active, self.current)["run"], "fixed-input")
        self.current["controls"] = {"old-bin": {"another": {"seed7": "wrong"}}}
        self.assertIsNone(trial(active, self.current)["control"])

    def test_compare_inputs_excludes_the_binary_only(self):
        runner = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))
        fingerprint = runner["condition_key"]
        identity = dict(files={"/a.yaml": "seed-7", "/field.csv": "field"},
                        arguments=["/a.yaml#trial", "--iterations", "1"],
                        binary_sha256="baseline", cuda_visible_devices="0")
        control = fingerprint(identity)
        self.assertTrue(control)
        self.assertEqual(control, fingerprint(dict(identity, binary_sha256="candidate")))
        self.assertNotEqual(control, fingerprint(dict(identity, files={"/a.yaml": "seed-123", "/field.csv": "field"})))
        self.assertNotEqual(control, fingerprint(dict(identity, files={"/a.yaml": "seed-7", "/field.csv": "other"})))
        self.assertNotEqual(control, fingerprint(dict(identity, arguments=["/a.yaml#different"])))
        self.assertIsNone(fingerprint({}))

    def test_engine_digest_ignores_notes_and_configs_and_tracks_uncommitted_code(self):
        identify = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))["engine_source"]
        root = Path(self.directory.name)
        core = root / "src/core"
        core.mkdir(parents=True)
        source = core / "motion.h"
        source.write_text("original")
        original = identify(root)
        (root / "model.yaml").write_text("new settings")
        (core / "progress.md").write_text("new report")
        self.assertEqual(identify(root), original)
        source.write_text("trial")
        self.assertNotEqual(identify(root), original)
        source.write_text("original")
        self.assertEqual(identify(root), original)
        (core / "new.cpp").write_text("new file")
        self.assertNotEqual(identify(root), original)

    def test_nested_curve_scores_all_conditions_and_time_points(self):
        runner = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))
        path = Path(self.directory.name) / "paper-benchmarks.json"
        group = {"up": {"0.5": dict(target=0.5, observations=[0.75], evidence="up.json"),
                        "1.0": dict(target=0.4, observations=[0.4], evidence="up.json")},
                 "down": {"0.5": dict(target=0.4, observations=[0.39], evidence="down.json")}}
        path.write_text(json.dumps({"survival": dict(source="Figure 6", provisional=True, curve_points=group)}))
        plan = runner["benchmark_plan"](path)
        self.assertEqual(plan["states"]["survival"], "open")
        self.assertEqual(plan["scores"]["survival"], dict(points=3, measured=3, within=2,
                                                          provisional=True, largest_gap="up/0.5", error_pct=50))

    def test_invalid_series_keeps_other_gates_and_returns_a_repairable_receipt(self):
        root = Path(self.directory.name).resolve()
        runner = root / "run-verified-cuda.py"
        install_helper(root, "benchmark_scoring.py")
        runner.write_bytes(SCRIPT.with_name(runner.name).read_bytes())
        path = root / "paper-benchmarks.json"
        catalog = {
            "mean": dict(source="Table", target=20, observations=[21], evidence="mean.json"),
            "curve": dict(source="Plot", curve_points={"up": {"0.5": dict(target="unreadable")}}),
            "unmeasured": dict(target=None),
        }
        path.write_text(json.dumps(catalog))
        plan = runpy.run_path(str(runner))["benchmark_plan"](path)
        self.assertEqual(plan["states"], {"mean": "closed", "curve": "invalid",
                                         "unmeasured": "awaiting-paper-target"})
        self.assertIn("up/0.5", plan["scores"]["curve"]["error"])
        self.assertFalse(plan["credits"])

        def attempt(metric, name):
            record = root / name
            subprocess.run([sys.executable, str(runner), "--workspace", str(root),
                            "--record-dir", str(record), "--metric", metric, "--", "input.yaml"],
                           capture_output=True, text=True)
            return json.loads((record / "result.json").read_text())

        self.assertEqual(attempt("mean", "first")["status"], "benchmark-closed")
        rejected = attempt("curve", "second")
        self.assertEqual(rejected["status"], "invalid-request")
        self.assertIn("up/0.5", rejected["detail"])
        path.write_text("{")
        self.assertEqual(attempt("curve", "third")["status"], "invalid-request")

    def test_malformed_update_gets_targeted_repair_before_any_batch(self):
        self.start_queue()
        self.current["benchmarks"] = dict(states={"figure-five": "invalid", "figure-six": "open"},
                                         scores={"figure-five": {"error": "up/0.5: invalid target"}})
        self.current["queue"]["update"] = dict(id="figure-five", status="run", batch="bad",
                                               configs=["research/in.yaml"], output_gib=1,
                                               next_action="Analyze the result")
        self.step(self.state)
        self.assertIn("up/0.5", self.sends[-1]["message"])
        self.assertNotIn("batch", self.state["work_queue"])
        self.assertFalse(self.state["work_queue"]["decided"])
        self.current["benchmarks"] = dict(states={"figure-five": "open", "figure-six": "open"})
        self.current["queue"]["update"] = dict(id="figure-five", status="decide", verdict="Repaired",
                                               action_taken="Verified the corrected comparison",
                                               artifacts=["research/evidence.json"])
        self.current["artifacts"] = {"research/evidence.json": "artifact"}
        self.step(self.state)
        self.assertEqual(self.state["work_queue"]["active"]["id"], "figure-six")
        self.assertEqual(self.state["work_queue"]["recoveries"], 1)

    def test_missing_source_does_not_gate_independent_measured_gap(self):
        work = dict(decided={}, deferred={"scan": dict(benchmark="curve", dependency="scan.png")})
        plan = dict(states={"curve": "open"}, scores={"curve": dict(provisional=True)})
        choose = self.module["next_uncovered_gap"]
        self.assertIsNone(choose(work, plan))
        plan["scores"]["curve"].update(largest_gap="up/0.5", error_pct=30)
        task = choose(work, plan)
        self.assertIn("up/0.5", task["decision"])
        self.assertIn("scan.png", task["next_action"])
        work["decided"][task["id"]] = task
        self.assertIsNone(choose(work, plan))

    def test_empty_plan_falls_back_to_one_uncovered_gap_without_polling_same_score(self):
        plan = dict(states={"closed": "closed", "unresolved": "open"},
                    scores={"unresolved": {"largest_gap": "late", "error_pct": 29}})
        self.current = dict(self.current, benchmarks=plan, queue={"version": 2, "proposals": []})
        self.step(self.state)
        self.assertIsNone(self.state["work_queue"]["active"])
        self.step(self.state)
        active = self.state["work_queue"]["active"]
        self.assertEqual(active["benchmark"], "unresolved")
        self.assertIn("late", active["decision"])
        self.current["queue"]["update"] = dict(id=active["id"], status="decide",
                                               verdict="Rejected hypothesis", action_taken="Kept baseline",
                                               artifacts=["research/delta.md"])
        self.current["artifacts"] = {"research/delta.md": "new"}
        self.step(self.state)
        self.step(self.state)
        self.step(self.state)
        self.assertEqual(len(self.sends), 3)
        self.assertIsNone(self.state["work_queue"]["active"])

    def test_rejected_only_plan_gets_specific_feedback_then_a_durable_idle_retry(self):
        self.stagnant_queue()
        plan = self.current["benchmarks"]
        queue = self.state["work_queue"]
        queue["decided"] = {}
        queue["planning_goal"] = [10, 0, 2, plan]
        for metric in plan["states"]:
            queue["deferred"][metric] = dict(id=metric, benchmark=metric, dependency="missing",
                                             decision="Old attempt", goal=10)
        self.current["queue"]["proposals"] = [
            dict(id="bad/id", benchmark="response", decision="Test", criterion="Why", next_action="Check"),
            dict(id="refresh-5", benchmark="engine-candidate", decision="Update", criterion="Why",
                 next_action="Check"),
        ]
        # The previous controller had spent its per-score fallback for the remaining gap.
        fallback = self.module["next_uncovered_gap"](queue, plan)
        queue["decided"][fallback["id"]] = dict(fallback, verdict="No change")
        queue["planning_goal"][1] = 1
        with patch.object(time, "time", return_value=200):
            self.step(self.state)
            self.assertEqual(len(self.sends), 1)
            self.assertIn("bad/id", self.sends[-1]["message"])
            self.assertIn("engine-candidate", self.sends[-1]["message"])
            self.step(self.state)
            self.state = self.module["load_state"]()
            for _ in range(3):
                self.step(self.state)
            self.assertEqual(len(self.sends), 1)
        retry = json.loads(self.module["STATUS"].read_text())["work"]["planning_retry"]
        self.assertGreater(retry["due"], 200)
        with patch.object(time, "time", return_value=retry["due"] + 1):
            self.in_flight_run = {"events": [{"stream": "compaction", "data": {"phase": "start"}}]}
            self.step(self.state)
            self.assertEqual(len(self.sends), 1)
            self.in_flight_run = None
            self.step(self.state)
            self.assertEqual(len(self.sends), 2)
            self.assertNotEqual(self.sends[0]["message"], self.sends[1]["message"])
            self.current["queue"]["proposals"] = [dict(
                id="usable", benchmark="duration", decision="Test another mechanism",
                criterion="Measure", next_action="Run")]
            self.step(self.state)
            self.assertEqual(self.state["work_queue"]["active"]["id"], "usable")
            self.assertNotIn("planning_retry", self.state["work_queue"])

    def test_an_empty_unchanged_plan_with_open_work_cannot_park_forever(self):
        self.current.update(queue=dict(version=2, proposals=[]), benchmarks={"states": {"curve": "open"}})
        self.step(self.state)
        self.step(self.state)
        work = self.state["work_queue"]
        item = work["active"]
        self.current.update(artifacts={"research/score.md": "sha"})
        self.current["queue"]["update"] = dict(id=item["id"], status="decide", verdict="Ruled out",
                                              action_taken="Checked", artifacts=["research/score.md"])
        self.step(self.state)
        count = len(self.sends)
        with patch.object(time, "time", return_value=100):
            self.step(self.state)
        with patch.object(time, "time", return_value=106):
            self.step(self.state)
            self.assertEqual(len(self.sends), count + 1)
            self.step(self.state)
            self.assertEqual(len(self.sends), count + 1)
        self.current["benchmarks"]["states"]["curve"] = "closed"
        with patch.object(time, "time", return_value=999999):
            self.step(self.state)
            self.step(self.state)
            self.assertEqual(len(self.sends), count + 1)

    def test_untested_deferred_work_can_return_with_a_revised_action_once(self):
        self.start_queue()
        work = self.state["work_queue"]
        original = self.current["queue"]["proposals"][0]
        work["deferred"][original["id"]] = dict(work["active"], dependency=None, goal=10,
                                                 reason="No new evidence after targeted recovery.")
        work["active"] = None
        work["ready"] = []
        self.current["queue"] = dict(version=2, proposals=[
            dict(original, next_action="Use the corrected input path with the existing estimator")])
        self.step(self.state)
        work = self.state["work_queue"]
        self.assertIsNotNone(work["active"])
        self.assertEqual(work["active"]["id"], original["id"])
        self.assertIn("corrected input", work["active"]["next_action"])
        self.step(self.state)
        self.step(self.state)
        self.step(self.state)
        self.assertIn(original["id"], self.state["work_queue"]["deferred"])

    def test_native_command_keeps_scratch_and_handoff_when_sessions_list_is_idle(self):
        self.start_queue()
        self.rows[0]["backgroundProcessCount"] = 1
        self.rows[0]["yieldWaitReasons"] = ["background-command"]
        for _ in range(3):
            self.step(self.state)
        self.assertNotEqual(self.state.get("last_cleanup_run_id"), self.state["run_id"])
        self.assertEqual(len(self.sends), 1)
        self.assertEqual(self.state["work_queue"]["recoveries"], 0)

    def test_successful_compaction_resumes_the_same_session(self):
        self.current = dict(self.current, handoff=30)
        self.rows[0].update(totalTokens=350403, contextTokens=500000)
        self.compaction_reply = {"ok": True, "compacted": True, "key": "agent:main:main",
                                 "result": {"tokensBefore": 350403, "tokensAfter": 8309}}
        self.step(self.state)
        self.assertEqual(self.compactions, ["agent:main:main"])
        self.assertFalse(self.created)
        self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")

    def test_restart_during_native_compaction_waits_and_does_not_retry_it(self):
        self.current = dict(self.current, handoff=30)
        self.rows[0].update(totalTokens=350403, contextTokens=500000, hasActiveRun=True)
        self.state["compaction_attempt_run_id"] = self.state["run_id"]
        self.step(self.state)
        self.assertFalse(self.sends)
        self.assertFalse(self.compactions)
        self.rows[0]["hasActiveRun"] = False
        self.rows[0]["totalTokens"] = 8309
        self.step(self.state)
        self.assertFalse(self.compactions)
        self.assertFalse(self.created)
        self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")

    def test_capillary_source_blocker_retries_after_review_without_operator(self):
        self.current = dict(goal=10, handoff=30, mode="blocked", wake=0,
                            wake_file="operator_acceptance_or_fig5_crop_or_ref12")
        self.state["event"] = dict(self.current)
        self.state["review_episode"] = [10, 0]
        with patch.object(self.module["time"], "time", return_value=1000):
            self.step(self.state)
        with patch.object(self.module["time"], "time", return_value=1004):
            self.step(self.state)
            self.assertFalse(self.sends)
        with patch.object(self.module["time"], "time", return_value=1005):
            self.step(self.state)
            self.assertEqual(len(self.sends), 1)
            self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")
            self.assertIn("different method", self.sends[0]["message"])
            self.step(self.state)
            self.assertEqual(len(self.sends), 1)

    def test_ready_idle_retries_without_touching_handoff(self):
        with patch.object(self.module["time"], "time", return_value=1000):
            self.step(self.state)
        with patch.object(self.module["time"], "time", return_value=1005):
            self.step(self.state)
        self.assertEqual(len(self.sends), 1)
        message = self.sends[0]["message"]
        self.assertIn("Start the next authorized experiment or analysis", message)
        self.assertIn("Choose routine settings yourself", message)

    def test_idle_timer_restarts_after_background_work_finishes(self):
        for active in ("worker", "cuda"):
            with self.subTest(active=active):
                self.state.pop("idle_since", None)
                self.sends.clear()
                with patch.object(self.module["time"], "time", return_value=1000):
                    self.step(self.state)
                if active == "worker":
                    self.rows.append(dict(key="agent:main:subagent:probe", hasActiveRun=True))
                else:
                    self.current["cuda_runner_active"] = True
                with patch.object(self.module["time"], "time", return_value=1350):
                    self.step(self.state)
                self.assertFalse(self.sends)
                if active == "worker":
                    self.rows.pop()
                else:
                    self.current.pop("cuda_runner_active")
                with patch.object(self.module["time"], "time", return_value=1360):
                    self.step(self.state)
                self.assertFalse(self.sends)

    def test_unchanged_recovery_backs_off_and_new_evidence_wakes_immediately(self):
        for now in (1000, 1005, 1006, 1025):
            with patch.object(self.module["time"], "time", return_value=now):
                self.step(self.state)
        self.assertEqual(len(self.sends), 1)
        with patch.object(self.module["time"], "time", return_value=1026):
            self.step(self.state)
        self.assertEqual(len(self.sends), 2)
        self.assertIn("one different concrete method", self.sends[-1]["message"])
        self.current = dict(self.current, work_digest="same-work")
        self.state["event"] = dict(self.state["event"], work_digest="same-work")
        self.current = dict(self.current, handoff=900, handoff_digest="updated status prose")
        for now in (1300, 1900, 2500):
            with patch.object(self.module["time"], "time", return_value=now):
                self.step(self.state)
        self.assertEqual(len(self.sends), 2)
        status = json.loads(self.module["STATUS"].read_text())
        self.assertEqual(status["phase"], "waiting-for-new-evidence")
        self.current = dict(self.current, latest_verified_run=[2501, 0])
        with patch.object(self.module["time"], "time", return_value=2501):
            self.step(self.state)
        self.assertEqual(len(self.sends), 3)
        self.assertNotIn("idle_recoveries", self.state)

    def test_existing_operator_decision_wakes_once_even_if_handoff_is_rewritten(self):
        self.current = dict(goal=10, handoff=50, mode="blocked", wake=40,
                            wake_file="sensing_law_decision")
        self.step(self.state)
        self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")
        self.assertEqual(self.state["seen_wake_files"], {"sensing_law_decision": 40})
        self.current["handoff"] = 60
        self.step(self.state)
        self.assertEqual(len(self.sends), 2, "Old authorization should not resend the lead turn")
        self.assertEqual(self.sends[1]["sessionKey"], "agent:main:main")
        self.assertIn("sessions_spawn", self.sends[1]["message"])

    def test_status_distinguishes_liveness_from_verified_results(self):
        self.current.update(revision="66d3e3c", verified_runs=1, latest_verified_run=[123, 0])
        self.step(self.state)
        status = json.loads((Path(self.directory.name) / "research-status.json").read_text())
        self.assertEqual(status["phase"], "idle-unchanged-handoff")
        self.assertEqual(status["verified_runs"], 1)
        self.assertEqual(status["latest_verified_run"], [123, 0])
        self.assertEqual(status["revision"], "66d3e3c")

    def test_observed_25_runs_wake_lead_even_when_handoff_text_is_unchanged(self):
        """The lead named the level-isolation work and yielded with the old handoff."""
        self.state["event"] = dict(self.current, revision="daa629e", verified_runs=8,
                                   latest_verified_run=[1798493166201123247, 0])
        self.current.update(revision="daa629e", verified_runs=25,
                            latest_verified_run=[1798494004655867893, 0])
        self.rows[0]["totalTokens"] = 220000
        self.step(self.state)
        self.assertEqual(len(self.sends), 1)
        self.assertEqual(self.sends[0]["sessionKey"], "agent:main:main")
        self.step(self.state)
        self.assertEqual(len(self.sends), 1, "One batch of results gets one continuation")


class ExperimentReplayTests(TestCase):
    def test_arc_plugin_uses_the_verified_review_before_allowing_a_scoped_rollback(self):
        plugin = SCRIPT.parent / "arc-research"
        manifest = json.loads((plugin / "openclaw.plugin.json").read_text())
        self.assertIn("paper_search", manifest["contracts"]["tools"])
        test = """
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
const plugin = (await import(process.argv[1])).default;
let guard, search;
plugin.register({
    config: {agents: {defaults: {workspace: process.cwd()}}},
    on(name, fn) { if(name === "before_tool_call") guard = fn; },
    registerTool(tool) { if(tool.name === "paper_search") search = tool; }
});
assert(guard && search);
const git = (...args) => execFileSync("git", args, {encoding:"utf8"}).trim();
git("init","-q");
git("-c","user.name=Test","-c","user.email=test@localhost","commit","--allow-empty","-qm","base");
const candidate = git("rev-parse","HEAD");
git("update-ref","refs/reproduction/candidates/trial",candidate);
const denied = command => guard({toolName:"exec",params:{command}})?.block === true;
assert(denied("cd /sandbox/workspace && git checkout -- src tests && rm tests/fixtures/schema/sample.yaml"));
assert(denied("git restore -- src/core/test.h"));
assert(denied("rm tests/fixtures/schema/sample.yaml"));
assert(!denied("git diff --stat && git status --short"));
assert(!denied("rm -f build/turn-scratch/temp.log"));
git("update-ref","refs/reproduction/reviewed/"+candidate,candidate);
assert(!denied("git restore -- src/core/test.h"));
assert(denied("git checkout -- src tests"));
await assert.rejects(search.execute("test",{query:"x",scope:"unsafe"}),/public query/);
"""
        with TemporaryDirectory() as td:
            subprocess.run(["node", "--input-type=module", "-e", test, (plugin / "index.mjs").as_uri()],
                           cwd=td, check=True, timeout=20)

    def test_candidate_survives_revert_without_staging_research_or_moving_head(self):
        snapshot = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))["candidate_snapshot"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            git = lambda *args: subprocess.check_output(["git", *args], cwd=root)
            git("init", "-q")
            core = root / "src/core"
            core.mkdir(parents=True)
            source = core / "movement.h"
            source.write_text("base")
            git("add", "src")
            git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "initial")
            head = git("rev-parse", "HEAD")
            note = root / "notes.md"
            note.write_text("private scratch")
            git("add", "notes.md")
            source.write_text("changed")
            new = core / "new.h"
            new.write_text("new file")
            (core / "debug.log").write_text("not source")
            before = git("status", "--porcelain")
            candidate = snapshot(root)
            self.assertEqual(candidate, snapshot(root))
            self.assertEqual(git("rev-parse", "HEAD"), head)
            self.assertEqual(git("status", "--porcelain"), before)
            source.write_text("base")
            new.unlink()
            self.assertEqual(git("show", candidate + ":src/core/movement.h"), b"changed")
            self.assertEqual(git("show", candidate + ":src/core/new.h"), b"new file")
            self.assertEqual(git("ls-tree", "-r", "--name-only", candidate).splitlines(),
                             [b"src/core/movement.h", b"src/core/new.h"])
            self.assertIn(candidate.encode(), git("for-each-ref", "--format=%(objectname)",
                                                   "refs/reproduction/candidates"))
    def test_muse_output_budget_leaves_room_for_long_summaries(self):
        configure = runpy.run_path(str(SCRIPT.with_name("configure-reproduction.py")))["openclaw_config"]
        with TemporaryDirectory() as directory:
            with patch.dict(configure.__globals__, Path=lambda _: Path(directory)):
                configure(18081, 18789)
            config = json.loads((Path(directory) / "openclaw.json").read_text())
            model = config["models"]["providers"]["muse-main"]["models"][0]
            self.assertEqual(model["maxTokens"], 16384)
            self.assertEqual(model["contextWindow"], 500000)
            self.assertEqual(config["agents"]["defaults"]["thinkingDefault"], "xhigh")
            self.assertIn("arc-research", config["plugins"]["allow"])
            self.assertIn("paper_search", config["tools"]["alsoAllow"])

    def test_fresh_checkout_supplies_both_pinned_native_dependencies(self):
        configure = runpy.run_path(str(SCRIPT.with_name("configure-reproduction.py")))
        with TemporaryDirectory() as directory:
            checkout = Path(directory)
            dependencies = [
                ("kokkos/kokkos", "5.3.1", "$(KOKKOS_SRC)", "a" * 40),
                ("google/googletest", "v1.17.0", '"$$tmp"', "b" * 40),
            ]
            def recipe(url, version, path, commit):
                return (f"git clone --depth 1 --branch {version} https://github.com/{url}.git {path}\n"
                        f'test "$$(git -C {path} rev-parse HEAD)" = {commit}\n')
            makefile = checkout / "Makefile"
            makefile.write_text("".join(recipe(*args) for args in dependencies))
            pins = configure["dependency_pins"]
            self.assertEqual(pins(checkout), [("5.3.1", "a" * 40), ("v1.17.0", "b" * 40)])
            for bad in (recipe(*dependencies[0]), makefile.read_text().replace("google/", "wrong/")):
                makefile.write_text(bad)
                with self.assertRaisesRegex(ValueError, "googletest"):
                    pins(checkout)

    def test_planned_input_resolution_distinguishes_one_match_from_ambiguity_and_prose(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory).resolve()
            research = repo / "research-inputs"
            research.mkdir()
            runner = runpy.run_path(str(SCRIPT.with_name("research-batch.py")))
            path = runner["model_path"]
            with patch.dict(path.__globals__, WORKSPACE=repo, RESEARCH=research), chdir(repo):
                name = "proto_serine_nonrect_r1.8_beta1.5_inhib_g0.5_K2_64_s42_long.yaml"
                (research / name).touch()
                self.assertEqual(path(name + "#selected"), str(research / name) + "#selected")
                (repo / name).touch()
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    path(name)
                self.assertEqual(path("research/" + name), str(research / name))
                self.assertEqual(path("workspace/" + name), str(repo / name))
                (research / "measure.py").touch()
                with self.assertRaisesRegex(ValueError, "analyzer"):
                    runner["input_path"]("measure.py (correct-wall KM, 1498 um)", (".py",))

    def test_batch_joins_replayed_submission_and_retries_analysis_without_simulation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            research = root / "research"
            research.mkdir()
            batch = install_helper(research, "research-batch.py")
            install_helper(research, "decision_evidence.py")
            subprocess.run(["git", "init", "-q", root], check=True)
            (research / "run-verified-cuda.py").write_text("""
import json, pathlib, sys
root = pathlib.Path.cwd()
record = pathlib.Path(sys.argv[sys.argv.index('--record-dir')+1])
output = pathlib.Path(sys.argv[sys.argv.index('--run-dir')+1])
record.mkdir()
output.mkdir(parents=True)
with (root / 'launches').open('a') as log:
    log.write('run\\n')
result = dict(status='passed', simulation_exit=0, work_id=sys.argv[sys.argv.index('--work-id')+1],
              output_dir=str(output), binary_sha256='example')
(record / 'result.json').write_text(json.dumps(result))
""")
            (research / "input.yaml").write_text("options: {seed: 7}")
            script = research / "measure.py"
            script.write_text("raise ValueError('broken analysis')")
            request = dict(id="pr76-figure5-serine-C0.05-bigdomain", batch="figure5-serine-C0.05",
                           benchmark="curve", output_gib=0.01,
                           configs=["research/input.yaml"], analyzer="research/measure.py")

            def submit(plan):
                for _ in range(80):
                    reply = subprocess.check_output([sys.executable, str(batch), json.dumps(plan)],
                                                    cwd=root, text=True)
                    data = json.loads(reply)
                    if data["status"] != "running":
                        return data
                    time.sleep(0.05)
                self.fail("Batch did not complete")

            failed = submit(request)
            self.assertEqual(failed["status"], "analysis-failed")
            self.assertEqual(submit(request), failed)
            self.assertEqual(submit(dict(request, output_gib=1))["status"], "invalid-request")
            script.write_text("import json,sys\nprint(json.dumps({'id': sys.argv[2]}))")
            request.pop("configs")
            record = failed["attempts"][0]["record"]
            fixed = submit(dict(request, records=["research/" + record], batch="retry"))
            self.assertEqual(fixed["status"], "completed")
            evidence = research / fixed["attempts"][0]["analysis"]["path"]
            self.assertEqual(json.loads(evidence.read_text())["id"], Path(record).parent.name)
            self.assertEqual((root / "launches").read_text(), "run\n")

    def test_release_requires_verified_unchanged_untracked_batch_output(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory).resolve()
            subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
            research = workspace / "research"
            identity = "batch-" + "1" * 24
            record = research / (identity + "-01")
            result = research / "batches" / identity / "result.json"
            result.parent.mkdir(parents=True)
            record.mkdir()
            output = workspace / "build" / "runs" / record.name
            output.mkdir(parents=True)
            capture = output / "output00000001_cells.mat"
            capture.write_bytes(b"raw")
            metadata = output / "run.json"
            metadata.write_text("{}")
            receipt = record / "result.json"
            runner = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))
            inventory = runner["output_inventory"](output)
            receipt.write_text(json.dumps(dict(work_id="review", output_dir=str(output),
                                               status="passed", output_inventory=inventory)))
            result.write_text(json.dumps(dict(work_id="review", status="completed", attempts=[
                dict(status="passed", record=str(receipt.relative_to(research)))])))
            summary = research / "analysis.json"
            summary.write_text('{"measurement":0.5}')
            request = dict(id="review", receipt=str(result.relative_to(research)), analysis=summary.name,
                           sha256=hashlib.sha256(summary.read_bytes()).hexdigest())
            release = runpy.run_path(str(SCRIPT.with_name("research-batch.py")))["release_outputs"]
            with patch.dict(release.__globals__, WORKSPACE=workspace, RESEARCH=research), chdir(workspace):
                with self.assertRaisesRegex(ValueError, "Git evidence"):
                    release(request)
                self.assertTrue(capture.exists())
                helper = install_helper(research, "decision_evidence.py")
                archive = runpy.run_path(str(helper))["record"]
                decision = dict(id="review", status="decide", batch_receipt=request["receipt"],
                                artifacts={str(summary): request["sha256"]})
                for wrong in (dict(id="other"), dict(status="continue"), dict(batch_receipt="other")):
                    other = archive(dict(decision, **wrong))
                    with self.assertRaisesRegex(ValueError, "Git evidence"):
                        release(dict(request, evidence_entry=other["entry"]))
                request["evidence_entry"] = archive(decision)["entry"]
                with self.assertRaises(ValueError):
                    release(dict(request, id="other"))
                with self.assertRaises(ValueError):
                    release(dict(request, sha256="stale"))
                extra = output / "new-input"
                extra.touch()
                with self.assertRaises(ValueError):
                    release(request)
                extra.unlink()
                subprocess.run(["git", "add", str(capture)], cwd=workspace, check=True)
                with self.assertRaises(ValueError):
                    release(request)
                subprocess.run(["git", "rm", "--cached", str(capture)], cwd=workspace,
                               check=True, stdout=subprocess.DEVNULL)
                self.assertEqual(release(request)["bytes"], 3)
                self.assertEqual(release(request)["bytes"], 3)
                self.assertFalse(capture.exists())
                self.assertTrue(all(p.exists() for p in (receipt, metadata, summary)))

    def test_engine_build_cannot_reuse_old_passing_tests_after_a_failed_rebuild(self):
        runner = runpy.run_path(str(SCRIPT.with_name("run-verified-cuda.py")))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "build").mkdir()
            project = root / "project_gpu"
            project.write_text("simulator")
            project.chmod(0o700)
            check = root / "test_old_gpu"
            check.write_text("#!/bin/sh\necho '[  PASSED  ] 16 tests.'\n")
            check.chmod(0o700)
            command = [sys.executable, "driver.py", "check-kokkos"]
            driver = root / "driver.py"
            driver.write_text("import sys\nsys.exit(1)\n")

            def build():
                record = dict(build_command=command)
                with (root / "build.log").open("w+b") as log, (root / "lock").open("w") as lock:
                    code = runner["build_cuda"](root, project, record, log, lock)
                return code, record

            with patch.dict(runner["build_cuda"].__globals__, build_fingerprint=lambda *_: "one"):
                self.assertNotEqual(build()[0], 0)
                driver.write_text("print('no tests ran')\n")
                self.assertNotEqual(build()[0], 0)
                driver.write_text("print('[  PASSED  ] 18 tests.')\n")
                code, receipt = build()
                self.assertEqual((code, receipt["gpu_tests_passed"]), (0, 18))
                self.assertFalse(receipt["build_reused"])
                cached = build()[1]
                self.assertEqual(cached["gpu_tests_passed"], 18)
                self.assertTrue(cached["build_reused"])
                project.write_text("changed")
                self.assertFalse(build()[1]["build_reused"])

    def test_reuses_only_matching_passing_simulation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            runner = root / "run-verified-cuda.py"
            install_helper(root, "benchmark_scoring.py")
            runner.write_bytes(SCRIPT.with_name(runner.name).read_bytes())
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                            "commit", "-qm", "fixture", "--allow-empty"], cwd=root, check=True)
            (root / "Makefile").write_text("project_gpu:\n")
            binary = root / "project_gpu"
            binary.write_text(
                "#!/bin/sh\nset -e\nprintf 'run\\n' >> launches\ntest ! -f fail\n"
                "mkdir -p \"$3\"\nprintf 'output\\n' > \"$3/snapshot\"\n"
            )
            binary.chmod(0o700)
            config = root / "model.yaml"
            config.write_text("options: {seed: 42}\ninitial: {filename: cells.csv}\n")
            imported = root / "cells.csv"
            imported.write_text("25,25,25\n")

            def run(name, *, expected_exit=0, model=config, flags=()):
                path = root / name
                process = subprocess.run([sys.executable, str(runner), "--workspace", str(root),
                                          "--record-dir", str(path), "--work-id", "test", *flags,
                                          "--", str(model), "--run-dir", f"out-{name}"],
                                         capture_output=True, text=True)
                self.assertEqual(process.returncode, expected_exit, process.stderr)
                return json.loads((path / "result.json").read_text())

            first = run("first")
            repeat = run("repeat")
            self.assertEqual(repeat["status"], "reused")
            self.assertEqual(repeat["experiment_id"], first["experiment_id"])
            self.assertEqual(Path(repeat["reused_result"]), root / "first" / "result.json")
            self.assertNotIn("simulation_exit", repeat)
            self.assertEqual(repeat["output_dir"], str(root / "out-first"))
            self.assertIn(str(imported), first["experiment_inputs"]["files"])
            alias = root / "model-copy.yaml"
            alias.write_bytes(config.read_bytes())
            self.assertEqual(run("alias", model=alias)["status"], "reused")
            (root / "out-first/snapshot").unlink()
            self.assertEqual(run("reclaimed")["status"], "passed")
            imported.write_text("50,25,25\n")
            self.assertEqual(run("new-input")["status"], "passed")
            config.write_text("options: {seed: 43}\n")
            (root / "fail").touch()
            self.assertEqual(run("failure", expected_exit=1)["status"], "simulation-failed")
            (root / "fail").unlink()
            self.assertEqual(run("retry")["status"], "passed")
            self.assertEqual(run("intentional", flags=["--fresh-reason", "time check"])["status"], "passed")
            self.assertEqual((root / "launches").read_text().splitlines(), ["run"] * 6)
            config.write_text("options: {clock_seed: true}\n")
            self.assertEqual(run("random-1")["status"], "passed")
            self.assertEqual(run("random-2")["status"], "passed")
            driver = root / "build-physicell-cuda.py"
            driver.write_text("import sys\nassert sys.argv[-1]=='check-kokkos'\nprint('[  PASSED  ] 18 tests.')\n")
            tested = run("checked", flags=["--check-engine"])
            self.assertEqual(tested["build_command"][-1], "check-kokkos")
            self.assertEqual(tested["gpu_tests_passed"], 18)
            previous = (root / "launches").read_bytes()
            driver.write_text("import sys\nprint('[  PASSED  ] 16 tests.')\nsys.exit(2)\n")
            failed = run("broken", flags=["--check-engine"], expected_exit=2)
            self.assertEqual(failed["status"], "build-failed")
            self.assertNotIn("gpu_tests_passed", failed)
            self.assertEqual((root / "launches").read_bytes(), previous)


if __name__ == "__main__":
    main()
