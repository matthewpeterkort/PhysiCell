"""Regression checks for ARC research turn admission."""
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

EXECUTOR = Path(__file__).resolve().parents[1]


def install_helper(directory, name):
    for filename in ("research_ids.py", name):
        (directory / filename).write_bytes((EXECUTOR / "research" / filename).read_bytes())
    return directory / name

class ExecutorTests(TestCase):
    def test_restored_bundle_keeps_both_versions_of_a_reused_note_without_staging(self):
        top = Path(self.enterContext(TemporaryDirectory())).resolve()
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

        versions = [("first", b"original measurement"), ("second", b"new measurement")]
        entries = {}
        for work_id, data in versions:
            note.write_bytes(data)
            item = dict(id=work_id, status="decide", verdict="Mismatch", reason="Recorded",
                        artifacts={str(note): hashlib.sha256(data).hexdigest()})
            receipt = json.loads(subprocess.check_output(
                [sys.executable, str(helper), json.dumps(item)], cwd=repo))
            entries[work_id] = receipt["entry"]
        self.assertEqual(initial, (git("rev-parse", "HEAD"), git("write-tree"), git("status", "--porcelain")))
        note.unlink()
        backup = top / "repo.tar.gz"
        subprocess.run(["bash", str((EXECUTOR / "deploy" / "pack-repo-backup.sh")), str(backup)],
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
            key = entries[work_id]
            saved = json.loads(git("show", f"{ref}:{key}/decision.json", cwd=restore))
            self.assertEqual(saved["id"], work_id)
            self.assertEqual(git("show", f"{ref}:{key}/research/{note.name}", cwd=restore), data)
        paths = git("ls-tree", "--name-only", "-r", ref, cwd=restore).splitlines()
        self.assertEqual(len(paths), 4, paths)
        self.assertEqual(git("status", "--porcelain", cwd=restore), b"")
        totals = json.loads(subprocess.check_output([sys.executable, str(helper), "--verify"], cwd=restore))
        self.assertEqual((totals["entries"], totals["files"]), (2, 2))

    def test_archival_checks_bytes_and_scope_and_can_replay_after_cleanup(self):
        top = Path(self.enterContext(TemporaryDirectory())).resolve()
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

    def test_arc_plugin_uses_the_verified_review_before_allowing_a_scoped_rollback(self):
        plugin = EXECUTOR / "plugin"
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
        snapshot = runpy.run_path(str((EXECUTOR / "research" / "run-verified-cuda.py")))["candidate_snapshot"]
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
    def test_agent_end_writes_one_receipt_for_the_owned_run(self):
        test = """
import assert from 'node:assert/strict';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
const { recordTurn } = await import(process.argv[1]);
mkdirSync('research');
writeFileSync('reproduction-project.json', '{"id":"sample"}');
const context = {runId:'sample-visible-123',sessionKey:'agent:main:sample',sessionId:'worker'};
const final = {role:'assistant',stopReason:'stop',content:[
    {type:'thinking',thinking:'private'},{type:'text',text:'Verified result'}
]};
const event = {success:true,messages:[{role:'user',content:'Prompt'},final]};
recordTurn('.',event,{...context, sessionKey:'agent:main:other'});
recordTurn('.', {...event, success:false}, context);
recordTurn('.', {...event, messages:[final,{role:'toolResult'}]}, context);
assert.deepEqual(readdirSync('research'), []);
recordTurn('.',event,context);
recordTurn('.',{...event,messages:[{...final, content:'Duplicate report'}]},context);
assert.deepEqual(readdirSync('research'), ['turn-sample-visible-123.json']);
assert.deepEqual(JSON.parse(readFileSync('research/turn-sample-visible-123.json','utf8')),
    {...context,text:'Verified result'});
"""
        with TemporaryDirectory() as directory:
            subprocess.run(["node", "--input-type=module", "-e", test,
                            (EXECUTOR / "plugin" / "index.mjs").as_uri()],
                           cwd=directory, check=True, timeout=20)

    def test_launch_ships_only_runtime_directories(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ssh = root / "ssh"
            ssh.write_text('#!/bin/sh\ncat > "$CAPTURE"\nprintf "123\\n"\n')
            ssh.chmod(0o700)
            capture = root / "request.tar.gz"
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", CAPTURE=str(capture),
                       ARC_SSH_TARGET="test@example.invalid")
            env.pop("ARC_SSH_ADDRESS", None)
            subprocess.run(["bash", str(EXECUTOR / "arc-openclaw"), "launch", "trial",
                            "Example study", "10.1000/test"], env=env, check=True, capture_output=True)
            with tarfile.open(capture) as archive:
                files = set(archive.getnames())
                self.assertEqual({name.split("/")[0] for name in files},
                                 {"controller", "deploy", "plugin", "request.json", "research"})
                self.assertIn("controller/gateway_loop.py", files)
                self.assertIn("deploy/reproduction.sbatch", files)
                self.assertIn("plugin/openclaw.plugin.json", files)
                self.assertIn("research/study_protocol.py", files)

    def test_muse_output_budget_leaves_room_for_long_summaries(self):
        configure = runpy.run_path(str((EXECUTOR / "deploy" / "configure-reproduction.py")))["openclaw_config"]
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
        configure = runpy.run_path(str((EXECUTOR / "deploy" / "configure-reproduction.py")))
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
            runner = runpy.run_path(str((EXECUTOR / "research" / "research-batch.py")))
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
            runner = runpy.run_path(str((EXECUTOR / "research" / "run-verified-cuda.py")))
            inventory = runner["output_inventory"](output)
            receipt.write_text(json.dumps(dict(work_id="review", output_dir=str(output),
                                               status="passed", output_inventory=inventory)))
            result.write_text(json.dumps(dict(work_id="review", status="completed", attempts=[
                dict(status="passed", record=str(receipt.relative_to(research)))])))
            summary = research / "analysis.json"
            summary.write_text('{"measurement":0.5}')
            request = dict(id="review", receipt=str(result.relative_to(research)), analysis=summary.name,
                           sha256=hashlib.sha256(summary.read_bytes()).hexdigest())
            release = runpy.run_path(str((EXECUTOR / "research" / "research-batch.py")))["release_outputs"]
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

    def test_reuses_only_matching_passing_simulation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            runner = root / "run-verified-cuda.py"
            runner.write_bytes((EXECUTOR / "research" / runner.name).read_bytes())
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
