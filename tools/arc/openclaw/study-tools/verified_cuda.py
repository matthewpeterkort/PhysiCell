#!/usr/bin/env python3
"""Build and run PhysiCell with a fail-closed build and a run record."""
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from decision_evidence import git_index

BUILD = [
    "BACKEND=cuda", "KOKKOS_ARCH=AMPERE86", "CUDA_DEV_ARCH=86",
    "YAML_LIBS=-lyaml", "YAML_CFLAGS=", "project_gpu",
]
ENGINE_SUFFIXES = {".cpp", ".cc", ".c", ".cu", ".h", ".hpp", ".cuh", ".inl", ".fbs"}


def save(path, record):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        pending = Path(output.name)
        try:
            json.dump(record, output, indent=2)
            output.write("\n")
            output.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def engine_source(root):
    """Identify the engine independently of the run configuration and research notes."""
    sources = {str(path.relative_to(root)): file_sha256(path)
               for folder in ("src/core", "src/schema")
               for path in (root / folder).rglob("*")
               if path.suffix in ENGINE_SUFFIXES
               and path.is_file() and not path.is_symlink()}
    return digest(sources) if sources else None


def candidate_snapshot(root):
    """Keep tested source recoverable after a revert, without changing checkout or index."""
    with git_index(root, author="ARC candidate", timeout=60) as git:
        head = git("rev-parse", "HEAD").decode().strip()
        git("read-tree", head)
        roots = ("src/core", "src/schema", "src/generated/cpp", "src/python/physicell/_generated",
                 "tests/cpp", "tests/fixtures/schema", "Makefile")
        files = git("diff", "--no-renames", "--name-only", "-z", head, "--", *roots)
        files += git("ls-files", "--others", "--exclude-standard", "-z", "--", *roots)
        paths = []
        for raw in files.split(b"\0"):
            name = os.fsdecode(raw)
            path = root / name
            if (name == "Makefile" or path.suffix in ENGINE_SUFFIXES
                    or (name.startswith("tests/fixtures/schema/") and path.suffix in {".yaml", ".yml"})
                    or (name.startswith("src/python/physicell/_generated/") and path.suffix == ".py")):
                if path.resolve() != path:
                    raise ValueError("Refusing a symlink in a candidate source path")
                paths.append(raw)
        if not paths:
            return head
        git("add", "--all", "--pathspec-from-file=-", "--pathspec-file-nul", data=b"\0".join(paths) + b"\0")
        tree = git("write-tree").decode().strip()
        ref = "refs/reproduction/candidates/" + tree
        saved = git("for-each-ref", "--format=%(objectname)", ref).decode().strip()
        if saved:
            return saved
        commit = git("commit-tree", tree, "-p", head, "-m", "Preserve tested engine candidate").decode().strip()
        git("update-ref", ref, commit, "0" * len(commit))
        return commit


def build_cuda(root, binary, record, log, locks):
    command = record["build_command"]
    checked = command[-1] == "check-kokkos"
    with tempfile.TemporaryDirectory(dir=Path(log.name).parent) as reports:
        env = dict(os.environ, GTEST_COLOR="no", GTEST_FILTER="*", GTEST_OUTPUT=f"json:{reports}/") if checked else None
        code = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, env=env,
                              pass_fds=locks).returncode
        if code or not binary.is_file() or not os.access(binary, os.X_OK):
            return code or 1
        if checked:
            try:
                passed = sum(
                    test["result"] == "COMPLETED" and not test.get("failures")
                    for path in Path(reports).glob("*.json")
                    for suite in json.loads(path.read_text())["testsuites"]
                    for test in suite["testsuite"]
                )
            except (OSError, ValueError, KeyError, TypeError):
                passed = 0
            if not passed:
                log.write(b"check-kokkos did not produce a valid report with passing tests.\n")
                return 1
            record["gpu_tests_passed"] = passed
    record["binary_sha256"] = file_sha256(binary)
    return 0


def experiment_inputs(root, selected):
    """Read the selected model once for input identity and the run receipt."""
    filename, _, selector = selected.partition("#")
    config = (root / filename).absolute()
    sys.path.insert(0, str(root / "src/python"))
    try:
        from physicell import Model
        from physicell.messages import plain
    finally:
        sys.path.pop(0)

    model = Model.from_yaml(str(config) + ("#" + selector if selector else ""))
    options = model.to_object().options
    if options is not None and options.clockSeed:
        raise ValueError("Clock-seeded simulation")
    settings = model.settings
    paths = [(settings.get(group) or {}).get(field) for group, field in
             (("initial", "filename"), ("matrix", "geometry"), ("vascular_supply", "geometry"))]
    field = settings.get("field_options", {})
    paths.append(field.get("initial_condition", {}).get("filename"))
    for group, field_name in (("rule_files", "filename"), ("insertions", "positions")):
        paths.extend(row.get(field_name) for row in settings.get(group) or [])
    inputs = {config} | {(model.input_root / name).resolve(strict=True) for name in paths if name}
    identity = {"arguments": [str(config) + ("#" + selector if selector else "")],
                "files": {str(path): file_sha256(path) for path in sorted(inputs)}}
    conditions = {key: plain(settings[key]) for key in ("domain", "overall", "substrates", "field_options")
                  if key in settings}
    conditions["seed"] = options.seed if options is not None else None
    conditions["full_data"] = plain(settings.get("save", {}).get("full_data"))
    for key in ("medium_schedule", "boundary_schedule"):
        if key in settings:
            conditions[key] = len(settings[key])
    return identity, conditions


def output_inventory(directory):
    if not directory.is_dir():
        return None
    entries = []
    for path in directory.rglob("*"):
        if path.is_file():
            stat = path.stat()
            entries.append((str(path.relative_to(directory)), stat.st_size, stat.st_mtime_ns))
    return digest(sorted(entries)) if entries else None


def completed_result(index, experiment_id):
    try:
        path = Path(json.loads(index.read_text())["result"])
        record = json.loads(path.read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if (not isinstance(record, dict) or record.get("experiment_id") != experiment_id
            or record.get("status") != "passed" or record.get("simulation_exit") != 0):
        return None
    output_dir = record.get("output_dir")
    inventory = record.get("output_inventory")
    try:
        if output_dir and inventory and output_inventory(Path(output_dir)) == inventory:
            return path, output_dir
    except OSError:
        pass
    return path, None


def experiment_key(identity, config):
    # Copying the YAML under a retry name does not change the model. The
    # resolved external files still distinguish different relative inputs.
    files = identity["files"].copy()
    config_hash = files.pop(str(config.absolute()))
    filename = identity["arguments"][0]
    return digest(dict(identity, files=files, yaml_sha256=config_hash,
                       selector=filename.partition("#")[2], arguments=[]))


def backup_due():
    deadline = os.getenv("ARC_BACKUP_AT")
    return bool(deadline and time.time() >= int(deadline))


def run_cuda(root, selected, record_dir, output, *, work_id, benchmark=None, check_engine=False,
             fresh_reason=None, regression_reason=None, timeout=1200, batch_lock=None, required_binary=None,
             candidate_engine_sha256=None, input_digests=None):
    record_path = record_dir / "result.json"
    queued_at = time.monotonic()

    (root / "build").mkdir(exist_ok=True)
    with (root / "build" / ".verified-cuda.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if backup_due():
            return 1
        locks = (lock.fileno(),) if batch_lock is None else (lock.fileno(), batch_lock)
        record_dir.mkdir(parents=True, exist_ok=False)
        record = {"started_at": now(), "metrics": [benchmark] if benchmark else [], "work_id": work_id,
                  "queue_seconds": round(time.monotonic() - queued_at, 3),
                  "fresh_reason": fresh_reason,
                  "regression_reason": regression_reason}
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=root)
        binary = root / "project_gpu"
        record.update({
            "revision": revision,
            "engine_source": engine_source(root),
            "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
            "build_command": ["make", f"-j{len(os.sched_getaffinity(0))}", *BUILD[:-1],
                              "check-kokkos" if check_engine else BUILD[-1]],
            "simulation_command": [str(binary), selected, "--run-dir", str(output)],
            "output_dir": str(output),
        })
        if check_engine:
            try:
                record["candidate_commit"] = candidate_snapshot(root)
                if engine_source(root) != record["engine_source"]:
                    raise ValueError("Engine changed during candidate capture")
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                save(record_path, dict(record, status="inputs-changed", detail=str(exc)[:240], finished_at=now()))
                return 1
        save(record_dir / "attempt.json", record)
        if candidate_engine_sha256 is not None:
            if record["engine_source"] != candidate_engine_sha256:
                save(record_path, dict(record, status="inputs-changed", detail="Candidate engine changed"))
                return 1
            try:
                if experiment_inputs(root, selected)[0]["files"] != input_digests:
                    raise ValueError("Scientific input digests changed")
            except (ImportError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                save(record_path, dict(record, status="inputs-changed", detail=str(exc)[:240]))
                return 1
        build_start = time.monotonic()
        with (record_dir / "build.log").open("w+b") as log:
            code = build_cuda(root, binary, record, log, locks)
        record["build_seconds"] = round(time.monotonic() - build_start, 3)
        record["build_exit"] = code
        if code:
            record.update(status="build-failed", finished_at=now())
            save(record_path, record)
            return code

        if required_binary is not None and record["binary_sha256"] != required_binary:
            save(record_path, dict(record, status="inconsistent-build", finished_at=now()))
            return 1
        if engine_source(root) != record["engine_source"]:
            save(record_path, dict(record, status="inputs-changed", detail="Engine changed during build",
                                   finished_at=now()))
            return 1

        config = root / selected.partition("#")[0]
        if config.is_file():
            shutil.copyfile(config, record_dir / config.name)
            record["config_copy"] = config.name
        index = identity = None
        try:
            identity, record["configured_conditions"] = experiment_inputs(root, selected)
        except (ImportError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            record["reuse_disabled"] = str(exc)
        if input_digests is not None and (not identity or identity["files"] != input_digests):
            save(record_path, dict(record, status="inputs-changed", detail="Scientific inputs changed during build"))
            return 1
        if identity:
            copy = record.get("config_copy")
            if not copy or file_sha256(record_dir / copy) != identity["files"][str(config.absolute())]:
                save(record_path, dict(record, status="inputs-changed", detail="Config changed during capture",
                                       finished_at=now()))
                return 1
            identity.update(binary_sha256=record["binary_sha256"],
                            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
            experiment_id = experiment_key(identity, config)
            record.update(experiment_id=experiment_id, experiment_inputs=identity)
            index = root / "build" / ".verified-cuda-results" / f"{experiment_id}.json"
            index.parent.mkdir(exist_ok=True)
            existing = None
            if not fresh_reason and not regression_reason:
                existing = completed_result(index, experiment_id)
                if existing is None:
                    old_id = digest(identity)
                    existing = completed_result(index.with_name(f"{old_id}.json"), old_id)
            if existing is not None:
                original, output_dir = existing
                if output_dir is None:
                    record.update(status="already-run", reused_result=str(original), output_dir=None,
                                  detail="Use the prior receipt and archived measurements. Repeat only for a new "
                                  "decision that requires the missing snapshots, with an explicit fresh_reason.",
                                  finished_at=now())
                    save(record_path, record)
                    return 0
                record.update(status="reused", reused_result=str(original), output_dir=output_dir,
                              finished_at=now())
                save(record_path, record)
                return 0
        if backup_due():
            save(record_path, dict(record, status="allocation-ending", finished_at=now()))
            return 1
        simulation_start = time.monotonic()
        with (record_dir / "simulation.log").open("wb") as log:
            try:
                code = subprocess.run(record["simulation_command"], cwd=root, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=timeout,
                                      check=False, pass_fds=locks).returncode
            except subprocess.TimeoutExpired:
                code = 124
        record.update(simulation_seconds=round(time.monotonic() - simulation_start, 3),
                      status="passed" if code == 0 else "simulation-failed",
                      simulation_exit=code, finished_at=now())
        if code == 0 and record["engine_source"] != engine_source(root):
            save(record_path, dict(record, status="inputs-changed", detail="Engine changed during build or run"))
            return 1
        if code == 0 and index is not None:
            try:
                if (any(file_sha256(Path(path)) != expected for path, expected in identity["files"].items())
                        or file_sha256(binary) != record["binary_sha256"]):
                    raise ValueError("Simulation inputs changed during execution")
                record["output_inventory"] = output_inventory(output)
            except (OSError, ValueError) as exc:
                save(record_path, dict(record, status="inputs-changed", detail=str(exc)))
                return 1
        save(record_path, record)
        if code == 0 and index is not None:
            save(index, {"result": str(record_path)})
        return code
