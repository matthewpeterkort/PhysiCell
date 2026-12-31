"""Offline regressions for experiment reuse, compaction, rollback, and build proof."""
from contextlib import chdir
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest import TestCase, main
from unittest.mock import patch

EXECUTOR = Path(__file__).resolve().parents[1]


def install_helper(directory, name):
    for filename in ("research_ids.py", name):
        (directory / filename).write_bytes((EXECUTOR / "research" / filename).read_bytes())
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

    def test_native_compaction_prevents_a_second_research_turn(self):
        workspace = self.enterContext(TemporaryDirectory())
        with patch.dict(os.environ, ARC_OPENCLAW_BASE=workspace):
            step=runpy.run_path(str(EXECUTOR / "controller/gateway_loop.py"))["step"]
        phases=[]
        state=dict(session_id="original", run_id="active", study={})
        def gateway(method, params):
            self.assertEqual(method,"chat.history")
            return dict(sessionId="original", inputReceipts=[dict(runId="active",state="consumed")],
                        inFlightRun=dict(runId="active",events=[dict(stream="compaction",data=dict(phase="start"))]))
        step.__globals__.update(call=gateway,report=lambda phase,**kw:phases.append(phase),
                                study_step=lambda *a,**kw:self.fail("Advanced while OpenClaw was compacting"))
        step(state)
        self.assertEqual(phases,["compacting"])

    def test_git_restore_preserves_dirty_baseline_index_and_candidate(self):
        workspace = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(chdir(workspace))
        subprocess.run(["git", "init", "-q"], check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                        "commit", "-qm", "fixture", "--allow-empty"], check=True)
        model = workspace / "src/core/model.h"
        model.parent.mkdir(parents=True)
        model.write_text("// test engine")
        handle = runpy.run_path(str(EXECUTOR / "research/study_worker.py"))["handle"]
        note=workspace/"note.txt"
        note.write_text("staged")
        subprocess.run(["git","add","note.txt"],check=True)
        note.write_text("unstaged")
        base=handle(dict(operation="checkpoint"))
        test=workspace/"tests/cpp/test_candidate.cpp"
        test.parent.mkdir(parents=True)
        test.write_text("// trial")
        model.write_text("// change")
        candidate=handle(dict(operation="checkpoint"))
        args=dict(base=base,candidate=candidate)
        self.assertEqual(handle(dict(operation="settle", **args, keep=True)),candidate)
        self.assertEqual(model.read_text(),"// change")
        model.write_text("// later edit")
        with self.assertRaisesRegex(ValueError,"changed after"):
            handle(dict(operation="settle", **args, keep=False))
        self.assertEqual(model.read_text(),"// later edit")
        model.write_text("// change")
        for _ in range(2):
            self.assertEqual(handle(dict(operation="settle", **args, keep=False)),base)
        self.assertFalse(test.exists())
        self.assertEqual(model.read_text(),"// test engine")
        self.assertEqual(note.read_text(),"unstaged")
        self.assertEqual(subprocess.check_output(["git","show",":note.txt"]),b"staged")
        saved=candidate["commit"]+":tests/cpp/test_candidate.cpp"
        self.assertEqual(subprocess.check_output(["git","show",saved]),b"// trial")

    def test_engine_build_cannot_reuse_old_passing_tests_after_a_failed_rebuild(self):
        runner = runpy.run_path(str((EXECUTOR / "research" / "run-verified-cuda.py")))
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


if __name__ == "__main__":
    main()
