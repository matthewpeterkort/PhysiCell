#!/usr/bin/env python3
"""Build and run PhysiCell with a fail-closed build and a run record."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

# The controller also loads this file via runpy from a separate working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_scoring import benchmark_plan, benchmark_status

BUILD = [
    "BACKEND=cuda", "KOKKOS_ARCH=AMPERE86", "CUDA_DEV_ARCH=86",
    "YAML_LIBS=-lyaml", "YAML_CFLAGS=", "project_gpu",
]
BENCHMARK_CLOSED_EXIT = 3
ENGINE_SUFFIXES = {".cpp", ".cc", ".c", ".cu", ".h", ".hpp", ".cuh", ".inl", ".fbs"}



def save(path, record):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        json.dump(record, output, indent=2)
        output.write("\n")
    os.replace(output.name, path)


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
    with tempfile.TemporaryDirectory() as scratch:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(scratch) / "index"), GIT_LITERAL_PATHSPECS="1")

        def git(*args, data=None):
            return subprocess.check_output(
                ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=ARC candidate",
                 "-c", "user.email=controller@localhost", *args], cwd=root, env=env, input=data, timeout=60)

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


def build_fingerprint(root, command):
    """The sandbox dry-run driver expands every forced toolchain stamp into a rebuild."""
    if command[0] == "make":
        return None  # Native make already compares the refreshed stamp contents.
    inputs = [root / "Makefile", root / command[1]]
    prefix = root / os.environ.get("KOKKOS_PREFIX", "build/kokkos-cuda-AMPERE86/install")
    trees = [root / "src", root / "third_party", prefix]
    if command[-1] == "check-kokkos":
        trees.append(root / "tests" / "cpp")
    for tree in trees:
        if not tree.is_dir():
            return None
        inputs.extend(path for path in tree.rglob("*") if path.is_file())
    plan = subprocess.run(["make", "-n", *BUILD[:-1], command[-1]], cwd=root, capture_output=True)
    if plan.returncode:
        return None
    # Include ignored/generated/untracked headers, not just the checkout revision.
    tool_paths = [shutil.which(name) for name in ("g++", "nvcc", "ccache", "make")]
    files = {str(path): file_sha256(path) for path in inputs}
    for path in tool_paths:
        if path:
            files[path] = file_sha256(Path(path))
    env = {key: os.environ.get(key) for key in (
        "PATH", "CPATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "LD_LIBRARY_PATH",
        "CUDA_HOME", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CUDAHOSTCXX",
    )}
    return digest([command, hashlib.sha256(plan.stdout).hexdigest(), files, env])


def build_cuda(root, binary, record, log, lock):
    command = record["build_command"]
    checked = command[-1] == "check-kokkos"
    stamp = root / "build" / ".verified-cuda-build.json"
    key = build_fingerprint(root, command)
    record["build_reused"] = False
    if key and binary.is_file() and os.access(binary, os.X_OK):
        try:
            previous = json.loads(stamp.read_text())
        except (OSError, ValueError):
            previous = {}
        if isinstance(previous, dict) and previous.get("inputs") == key:
            binary_hash = file_sha256(binary)
            if previous.get("binary") == binary_hash and (not checked or previous.get("gpu_tests_passed")):
                record.update(build_reused=True, binary_sha256=binary_hash)
                if checked:
                    record["gpu_tests_passed"] = previous["gpu_tests_passed"]
                log.write(b"Verified unchanged build plan, sources, dependencies and executable.\n")
                return 0
    stamp.unlink(missing_ok=True)
    env = dict(os.environ, GTEST_COLOR="no", GTEST_FILTER="*") if checked else None
    code = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, env=env,
                          pass_fds=(lock.fileno(),)).returncode
    if code or not binary.is_file() or not os.access(binary, os.X_OK):
        return code or 1
    if checked:
        log.seek(0)
        passed = sum(int(m[1]) for line in log if (m := re.match(rb"^\[\s*PASSED\s*\]\s+(\d+) tests?\.", line)))
        if not passed:
            log.write(b"check-kokkos did not report any passing tests. Check the build target and test log.\n")
            return 1
        record["gpu_tests_passed"] = passed
    record["binary_sha256"] = file_sha256(binary)
    if key and key == build_fingerprint(root, command):
        save(stamp, {"inputs": key, "binary": record["binary_sha256"],
                     "gpu_tests_passed": record.get("gpu_tests_passed")})
    return 0


def yaml_inputs(config, selector):
    """Resolve external paths relative to the selected PhysiCell model."""
    import yaml

    try:
        model = yaml.safe_load(config.read_bytes())
        if selector:
            model = model["records"][selector]
        if not isinstance(model, dict):
            raise ValueError("Expected a YAML model")
        if (model.get("options") or {}).get("clock_seed", False):
            raise ValueError("Clock-seeded simulation")
        paths = []
        for group in ("initial", "matrix", "vascular_supply"):
            section = model.get(group) or {}
            paths.append(section.get("filename" if group == "initial" else "geometry"))
        field = (model.get("field_options") or {}).get("initial_condition") or {}
        paths.append(field.get("filename"))
        for group, field_name in (("rule_files", "filename"), ("insertions", "positions")):
            paths.extend(row.get(field_name) for row in model.get(group) or [])
        return {(config.parent / name).resolve(strict=True) for name in paths if name}
    except (AttributeError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise ValueError("Cannot resolve all selected model inputs") from exc


def experiment_inputs(root, simulation, extra_inputs):
    filename, separator, selector = simulation[0].partition("#")
    config = (root / filename).absolute()
    if config.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Result reuse requires the YAML configuration as the first simulator argument")
    inputs = {config, *yaml_inputs(config, selector)}
    inputs.update((root / path).resolve(strict=True) for path in extra_inputs)
    command = [str(config) + separator + selector]
    options = iter(simulation[1:])
    seen = set()
    for option in options:
        if option in seen:
            raise ValueError(f"Repeated option {option}")
        seen.add(option)
        if option == "--validate":
            command.append(option)
            continue
        value = next(options, None)
        if not option.startswith("--") or not value or value.startswith("--"):
            raise ValueError(f"Expected a simulator option and value, got {option!r}")
        if option == "--run-dir":
            continue
        if option == "--checkpoint":
            raise ValueError("A fresh checkpoint was requested")
        if option == "--resume":
            inputs.add((root / value).resolve(strict=True))
        command.extend((option, value))
    return {"arguments": command, "files": {str(path): file_sha256(path) for path in sorted(inputs)}}


def output_inventory(directory):
    if not directory.is_dir():
        return None
    entries = []
    for path in directory.rglob("*"):
        if path.is_file():
            stat = path.stat()
            entries.append((str(path.relative_to(directory)), stat.st_size, stat.st_mtime_ns))
    return digest(sorted(entries)) if entries else None


def reusable_result(index, experiment_id):
    try:
        path = Path(json.loads(index.read_text())["result"])
        record = json.loads(path.read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if (not isinstance(record, dict) or record.get("experiment_id") != experiment_id
            or record.get("status") != "passed" or record.get("simulation_exit") != 0):
        return None
    if record.get("output_dir"):
        try:
            if not record.get("output_inventory") or output_inventory(Path(record["output_dir"])) != record["output_inventory"]:
                return None
        except OSError:
            return None
    return path, record.get("output_dir")


def experiment_key(identity, config):
    # Copying the YAML under a retry name does not change the model. The
    # resolved external files still distinguish different relative inputs.
    files = identity["files"].copy()
    config_hash = files.pop(str(config.absolute()))
    filename, *args = identity["arguments"]
    return digest(dict(identity, files=files, yaml_sha256=config_hash,
                       selector=filename.partition("#")[2], arguments=args))


def condition_key(identity):
    """Match experimental conditions across builds using verified input hashes."""
    if not isinstance(identity, dict) or not identity.get("binary_sha256"):
        return None
    try:
        config = Path(identity["arguments"][0].partition("#")[0])
        return experiment_key({k: v for k, v in identity.items() if k != "binary_sha256"}, config)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/sandbox/workspace"))
    parser.add_argument("--check-engine", action="store_true", help="Require the checkout's check-kokkos suite")
    parser.add_argument("--record-dir", type=Path, help="New directory for this run")
    parser.add_argument("--work-id", help="Controller assignment that owns this attempt")
    parser.add_argument("--metric", action="append",
                        help="Catalog metric addressed by this run, repeat for related metrics")
    parser.add_argument("--regression-reason", help="Explain why a closed metric needs a rerun")
    parser.add_argument("--benchmark-status", action="store_true", help="List benchmark states")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--expected-output-gib", type=int,
                        help="Optional output estimate in GiB for the run record")
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--reuse-result", action="store_true",
                       help="Reuse deterministic results (automatic with --work-id)")
    reuse.add_argument("--fresh-reason", type=str.strip,
                       help="Explain why this attempt requires new outputs")
    parser.add_argument("--input", action="append", type=Path, default=[],
                        help="Additional input read by the simulation, repeat for each file")
    parser.add_argument("simulation", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    catalog = Path(__file__).with_name("paper-benchmarks.json")
    if args.benchmark_status:
        print(json.dumps(benchmark_status(catalog), indent=2))
        return 0
    simulation = args.simulation[1:] if args.simulation[:1] == ["--"] else args.simulation
    if not args.record_dir or not simulation or args.timeout <= 0 or (
        args.expected_output_gib is not None and args.expected_output_gib <= 0
    ):
        parser.error("provide --record-dir, simulation arguments after --, and positive estimates")
    root = args.workspace.resolve()
    record_dir = args.record_dir.resolve()
    record_path = record_dir / "result.json"
    if args.fresh_reason == "":
        parser.error("--fresh-reason requires an explanation")
    reuse_requested = bool(args.reuse_result or args.work_id or args.input or args.fresh_reason)
    queued_at = time.monotonic()

    (root / "build").mkdir(exist_ok=True)
    with (root / "build" / ".verified-cuda.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record_dir.mkdir(parents=True, exist_ok=False)
        record = {"started_at": now(), "metrics": args.metric or [], "work_id": args.work_id,
                  "queue_seconds": round(time.monotonic() - queued_at, 3),
                  "fresh_reason": args.fresh_reason,
                  "regression_reason": args.regression_reason}
        save(record_dir / "attempt.json", record)
        regression_unlock = None
        if catalog.is_file():
            try:
                plan = benchmark_plan(catalog)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                message = f"Repair the benchmark catalog or progress file: {str(exc)[:240]}"
                save(record_path, dict(record, status="invalid-request", detail=message, finished_at=now()))
                parser.error(message)
            status = plan["states"]
            if not args.metric or any(name not in status for name in args.metric):
                message = "Name a registered --metric from --benchmark-status"
                save(record_path, dict(record, status="invalid-request", detail=message, finished_at=now()))
                parser.error(message)
            for name in args.metric:
                if status[name] == "invalid":
                    message = f"Repair {name} in paper-benchmarks.json: {plan['scores'][name]['error']}"
                    save(record_path, dict(record, status="invalid-request", detail=message, finished_at=now()))
                    parser.error(message)
            closed = {name for name, mode in status.items() if mode == "closed"}
            progress_path = catalog.with_name("paper-benchmark-progress.json")
            if not progress_path.exists():
                save(progress_path, {"credited_closed_metrics": sorted(closed)})
            regression_requested = bool(args.regression_reason and args.regression_reason.strip())
            if set(args.metric) <= closed and not regression_requested:
                next_metrics = ", ".join(name for name, mode in status.items() if mode != "closed")
                print(f"Skipped closed benchmark: {', '.join(args.metric)}. "
                      f"Remaining benchmarks: {next_metrics or 'none'}.")
                save(record_path, dict(record, status="benchmark-closed", finished_at=now()))
                return BENCHMARK_CLOSED_EXIT
            if regression_requested:
                credited = set(json.loads(progress_path.read_text())["credited_closed_metrics"])
                available = sorted(set(plan["credits"]) - set(args.metric))
                if not available:
                    print("Regression deferred. Close a different benchmark within ±5% first.")
                    save(record_path, dict(record, status="regression-deferred", finished_at=now()))
                    return BENCHMARK_CLOSED_EXIT
                regression_unlock = available[0]
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=root)
        binary = root / "project_gpu"
        build_helper = Path(__file__).resolve().with_name("build-physicell-cuda.py")
        if not build_helper.is_file():
            build_helper = Path("tools/dev/run_make_dry.py")
        build_driver = [sys.executable, str(build_helper)] if (root / build_helper).is_file() else ["make"]
        record.update({
            "revision": revision,
            "engine_source": engine_source(root),
            "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
            "build_command": [*build_driver, *BUILD[:-1], "check-kokkos" if args.check_engine else BUILD[-1]],
            "simulation_command": [str(binary), *simulation],
            "expected_output_gib": args.expected_output_gib,
            "regression_unlock_metric": regression_unlock,
        })
        build_start = time.monotonic()
        with (record_dir / "build.log").open("w+b") as log:
            code = build_cuda(root, binary, record, log, lock)
        record["build_seconds"] = round(time.monotonic() - build_start, 3)
        record["build_exit"] = code
        if code:
            record.update(status="build-failed", finished_at=now())
            save(record_path, record)
            print(f"Build failed; see {record_dir / 'build.log'}", file=sys.stderr)
            return code or 1

        if args.check_engine:
            try:
                record["candidate_commit"] = candidate_snapshot(root)
                if engine_source(root) != record["engine_source"]:
                    raise ValueError("Engine changed during build or candidate capture")
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                save(record_path, dict(record, status="inputs-changed", detail=str(exc)[:240], finished_at=now()))
                return 1

        config = root / simulation[0].partition("#")[0]
        if config.suffix.lower() in {".yaml", ".yml"} and config.is_file():
            shutil.copyfile(config, record_dir / config.name)
            record["config_copy"] = config.name
        if "--run-dir" in simulation[:-1]:
            record["output_dir"] = str((root / simulation[simulation.index("--run-dir") + 1]).resolve())
        index = None
        identity = None
        if reuse_requested:
            try:
                identity = experiment_inputs(root, simulation, args.input)
            except (ImportError, OSError, ValueError) as exc:
                record["reuse_disabled"] = str(exc)
                if args.input and any(not (root / path).is_file() for path in args.input):
                    save(record_path, dict(record, status="invalid-request", finished_at=now()))
                    parser.error(str(exc))
        if identity:
            identity.update(binary_sha256=record["binary_sha256"],
                            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
            experiment_id = experiment_key(identity, config)
            record.update(experiment_id=experiment_id, experiment_inputs=identity)
            index = root / "build" / ".verified-cuda-results" / f"{experiment_id}.json"
            index.parent.mkdir(exist_ok=True)
            existing = None
            if not args.fresh_reason and not args.regression_reason:
                existing = reusable_result(index, experiment_id)
                if existing is None:
                    old_id = digest(identity)
                    existing = reusable_result(index.with_name(f"{old_id}.json"), old_id)
            if existing is not None:
                original, output_dir = existing
                record.update(status="reused", reused_result=str(original), output_dir=output_dir,
                              finished_at=now())
                save(record_path, record)
                print(f"Reusing {original}. Read original output at {output_dir}. Receipt in {record_path}",
                      flush=True)
                return 0
        if regression_unlock is not None:
            save(progress_path, {"credited_closed_metrics": sorted(credited | {regression_unlock})})
        print(f"Build succeeded. Running {binary}; results in {record_dir}", flush=True)
        simulation_start = time.monotonic()
        with (record_dir / "simulation.log").open("wb") as log:
            try:
                code = subprocess.run(record["simulation_command"], cwd=root, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=args.timeout,
                                      check=False, pass_fds=(lock.fileno(),)).returncode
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
                if record.get("output_dir"):
                    record["output_inventory"] = output_inventory(Path(record["output_dir"]))
            except (OSError, ValueError) as exc:
                save(record_path, dict(record, status="inputs-changed", detail=str(exc)))
                return 1
        save(record_path, record)
        if code == 0 and index is not None and (record.get("output_inventory") or "output_dir" not in record):
            save(index, {"result": str(record_path)})
        print(f"Simulation exit {code}; see {record_path}", flush=True)
        return code


if __name__ == "__main__":
    venv = Path("/opt/physicell-venv")
    if sys.prefix != str(venv) and (venv / "bin/python").is_file():
        os.execv(venv / "bin/python", [str(venv / "bin/python"), *sys.argv])
    sys.exit(main())
