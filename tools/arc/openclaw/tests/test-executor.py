"""Offline regressions for the verified CUDA command."""
from contextlib import chdir
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock, patch

EXECUTOR = Path(__file__).resolve().parents[1]


def install_helper(directory, name):
    for filename in ("research_ids.py", name):
        (directory / filename).write_bytes((EXECUTOR / "study-tools" / filename).read_bytes())
    return directory / name


class ExecutorTests(TestCase):
    def test_batch_joins_replayed_submission_and_retries_analysis_without_simulation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            research = root / "research"
            research.mkdir()
            batch = install_helper(research, "research-batch.py")
            install_helper(research, "decision_evidence.py")
            subprocess.run(["git", "init", "-q", root], check=True)
            cuda = install_helper(research, "verified_cuda.py")
            with cuda.open("a") as stream:
                stream.write("""
def run_cuda(root, selected, record, output, *, work_id, **kwargs):
    record.mkdir()
    output.mkdir(parents=True)
    (output / "output0001.bin").write_bytes(b"snapshot")
    with (root / "launches").open("a") as log:
        log.write("run\\n")
    save(record / "result.json", dict(status="passed", simulation_exit=0, work_id=work_id,
         output_dir=str(output), binary_sha256="example", output_inventory=output_inventory(output)))
""")
            (research / "input.yaml").write_text("options: {seed: 7}")
            script = research / "measure.py"
            script.write_text("raise ValueError('broken analysis')")
            request = dict(id="pr76-figure5-serine-C0.05-bigdomain", batch="figure5-serine-C0.05",
                           benchmark="curve", output_gib=0.01,
                           configs=["research/input.yaml"], analyzer="research/measure.py")

            def submit(plan):
                result = subprocess.run([sys.executable, str(batch), json.dumps(plan)], cwd=root,
                                        text=True, capture_output=True, timeout=20)
                data = json.loads(result.stdout)
                self.assertEqual(result.returncode, 0 if data["status"] == "completed" else 1)
                return data

            failed = submit(request)
            self.assertEqual(failed["status"], "analysis-failed")
            self.assertEqual(submit(request), failed)
            self.assertEqual(submit(dict(request, output_gib=1))["status"], "invalid-request")
            script.write_text("import json,sys\nprint(json.dumps({'id': sys.argv[2], 'value': 10.5, 'unit': 's'}))")
            source = research / "source.txt"
            source.write_text("Table 1 reports 10 seconds")
            request["target"] = dict(value=10, unit="s", source="research/source.txt", locator="Table 1",
                                     sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            request.pop("configs")
            record = failed["attempts"][0]["record"]
            retry = dict(request, records=["research/" + record], batch="retry")
            fixed = submit(retry)
            self.assertEqual(fixed["status"], "completed")
            archived = subprocess.check_output(["git", "rev-parse", "refs/reproduction/evidence"], cwd=root)
            self.assertEqual(submit(retry), fixed)
            self.assertEqual(subprocess.check_output(
                ["git", "rev-parse", "refs/reproduction/evidence"], cwd=root), archived)
            self.assertTrue(fixed["fact"]["comparison"]["within_tolerance"])
            evidence = research / fixed["attempts"][0]["analysis"]["path"]
            self.assertEqual(json.loads(evidence.read_text())["id"], Path(record).parent.name)
            self.assertEqual((root / "launches").read_text(), "run\n")

            cleanup = dict(retry, batch="cleanup", configs=["research/input.yaml"], release_snapshots=True)
            cleanup.pop("records")
            finished = submit(cleanup)
            output = Path(finished["attempts"][0]["output_dir"])
            entry = finished["fact"]["evidence_entry"]
            analysis = finished["attempts"][0]["analysis"]["path"]
            self.assertEqual(finished["cleanup"]["bytes"], len(b"snapshot"))
            self.assertFalse((output / "output0001.bin").exists())
            saved = subprocess.check_output(
                ["git", "show", f"refs/reproduction/evidence:{entry}/research/{analysis}"], cwd=root)
            self.assertEqual(json.loads(saved)["value"], 10.5)
            self.assertEqual(submit(cleanup), finished)
            self.assertEqual((root / "launches").read_text(), "run\nrun\n")

    def test_idle_recovery_waits_for_compaction_and_the_researcher(self):
        workspace = Path(self.enterContext(TemporaryDirectory())) / "workspace"
        workspace.mkdir()
        self.enterContext(chdir(workspace))
        recover = runpy.run_path(str(EXECUTOR / "study-tools/resume-goal.py"))["recover"]
        manager = dict(key="agent:manager:example", hasActiveRun=False, sessionId="original",
                       updatedAt=100, goal=dict(status="active", id="goal"))
        worker = dict(key="agent:main:researcher", hasActiveRun=True)
        listing = dict(sessions=[manager, worker])
        history = dict(sessionId="original", inFlightRun=dict(runId="compact"))
        call = Mock(side_effect=[listing, listing, history, listing, dict(sessionId="original"), {}])
        with patch.dict(recover.__globals__, call=call), \
                patch("time.time", return_value=1000):
            recover(manager["key"], 2000)
            self.assertEqual(call.call_count, 1)
            worker["hasActiveRun"] = False
            recover(manager["key"], 2000)
            self.assertEqual(call.call_count, 3)
            recover(manager["key"], 2000)
            self.assertEqual(call.call_count, 6)
        self.assertEqual(call.call_args.args, ("sessions.goal.update",))
        self.assertEqual(call.call_args.kwargs["action"], "resume")
        self.assertEqual(call.call_args.kwargs["sessionId"], "original")

    def test_candidate_survives_revert_without_staging_research_or_moving_head(self):
        snapshot = runpy.run_path(str((EXECUTOR / "study-tools" / "verified_cuda.py")))["candidate_snapshot"]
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

    def test_engine_build_cannot_reuse_old_passing_tests_after_a_failed_rebuild(self):
        runner = runpy.run_path(str((EXECUTOR / "study-tools" / "verified_cuda.py")))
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
                    code = runner["build_cuda"](root, project, record, log, (lock.fileno(),))
                return code, record

            self.assertNotEqual(build()[0], 0)
            driver.write_text("print('no tests ran')\n")
            self.assertNotEqual(build()[0], 0)
            driver.write_text("""
import json, os
from pathlib import Path
tests = [{"result": "COMPLETED"} for i in range(18)] + [{"result": "SKIPPED"}]
path = Path(os.environ["GTEST_OUTPUT"].removeprefix("json:"))
(path / "suite.json").write_text(json.dumps({"testsuites": [{"testsuite": tests}]}))
""")
            code, receipt = build()
            self.assertEqual((code, receipt["gpu_tests_passed"]), (0, 18))
            self.assertIn("binary_sha256", receipt)
            driver.write_text("print('[  PASSED  ] 16 tests.')\nraise SystemExit(1)\n")
            code, receipt = build()
            self.assertNotEqual(code, 0)
            self.assertNotIn("gpu_tests_passed", receipt)


if __name__ == "__main__":
    main()
