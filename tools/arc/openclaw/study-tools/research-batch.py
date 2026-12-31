#!/usr/bin/env python3
"""Run a bounded simulation or analysis batch inside one OpenShell workspace."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

from research_ids import LABEL_HELP, valid_label


RESEARCH = Path(__file__).resolve().parent
WORKSPACE = Path.cwd()
RUNNER = RESEARCH / "run-verified-cuda.py"


def publish(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    os.replace(stream.name, path)


def input_path(value, suffixes):
    if not isinstance(value, str) or not 0 < len(value) <= 512:
        raise ValueError("Expected an input path")
    path = Path(value)
    if suffixes == (".py",) and path.suffix != ".py":
        raise ValueError("Use only the .py path in analyzer. Put arguments and explanations in next_action.")
    if ".." in path.parts:
        raise ValueError("Use a direct path under research/ or workspace/ without parent traversal")
    if value.startswith("research/"):
        path = RESEARCH / value.removeprefix("research/")
    elif value.startswith("workspace/"):
        path = WORKSPACE / value.removeprefix("workspace/")
    elif not path.is_absolute():
        candidates = [base / path for base in (WORKSPACE, RESEARCH) if (base / path).is_file()]
        if len(candidates) > 1:
            raise ValueError(f"{value} is ambiguous. Specify research/ or workspace/ explicitly.")
        if not candidates:
            raise ValueError(f"Missing input {value}. Check its name under research/ or workspace/.")
        path = candidates[0]
    path = path.resolve(strict=True)
    if (not path.is_file() or path.suffix.lower() not in suffixes
            or not (path.is_relative_to(RESEARCH) or path.is_relative_to(WORKSPACE))
            or path.is_relative_to(WORKSPACE / "build/turn-scratch")):
        raise ValueError("Use a durable input under research/ or workspace/")
    return path


def model_path(value):
    if not isinstance(value, str):
        raise ValueError("Each config must be a YAML path")
    path, marker, record = value.partition("#")
    return str(input_path(path, (".yaml", ".yml"))) + marker + record


def check_contrast(request):
    """Compare selected YAML records before allocating a GPU run or mutating the checkout."""
    paths = [model_path(config) for config in request.get("configs", [])]
    if request.get("baseline_config"):
        paths.insert(0, model_path(request["baseline_config"]))
    if len(paths) < 2 or request.get("invariance_reason"):
        return
    import yaml

    def effective(node, disabled):
        if isinstance(node, list):
            return [effective(v, disabled) for v in node]
        if not isinstance(node, dict):
            return node
        model = {}
        for key, value in node.items():
            if (key == "temporal_chemotaxis" and isinstance(value, dict)
                    and value.get("tumble_response") == 0 and "adaptation_time" in value):
                # In the motility law, only this coefficient multiplies the adapted signal.
                disabled.add("adaptation_time (tumble_response is zero)")
                value = {k: v for k, v in value.items() if k != "adaptation_time"}
            model[key] = effective(value, disabled)
        return model

    seen = {}
    for index, selected in enumerate(paths):
        name, _, record = selected.partition("#")
        path = Path(name)
        try:
            raw = yaml.safe_load(path.read_bytes())
            model = raw["records"][record] if record else raw
            if not isinstance(model, dict):
                raise ValueError("Expected a YAML model")
            disabled = set()
            applied = effective(model, disabled)
            # Identical relative paths can refer to different external fields.
            signature = (path.parent, json.dumps(applied, sort_keys=True, default=str))
        except (KeyError, TypeError, RecursionError, yaml.YAMLError) as exc:
            raise ValueError(f"Cannot check selected model {path.name}: {str(exc)[:120]}") from exc
        if signature in seen:
            previous, prior, inactive = seen[signature]
            options = model.get("options")
            clock_seed = isinstance(options, dict) and options.get("clock_seed") is True
            if prior == model and (clock_seed or request.get("fresh_reason")):
                continue
            reason = "identical inputs" if prior == model else "only inactive " + ", ".join(sorted(disabled | inactive))
            raise ValueError(f"Inputs {previous + 1} and {index + 1} cannot distinguish this hypothesis: "
                             f"{reason}. Change the comparison or specify an intentional invariance_reason.")
        seen[signature] = (index, model, disabled)


def retained_attempt(value):
    path = input_path(value, (".json",))
    if path.name != "result.json" or path.parent.parent != RESEARCH:
        raise ValueError("Use a verified research/RUN_ID/result.json")
    row = json.loads(path.read_text())
    if row.get("status") not in ("passed", "reused"):
        raise ValueError(f"Attempt {path.parent.name} has no passing result")
    output = row.get("output_dir")
    if not output:
        command = row.get("simulation_command", [])
        output = command[command.index("--run-dir") + 1]
    folder = Path(output).resolve(strict=True)
    if not folder.is_dir() or not (folder.is_relative_to(WORKSPACE) or folder.is_relative_to(RESEARCH)):
        raise ValueError("The retained output directory is unavailable")
    return dict(record=str(path.relative_to(RESEARCH)), status="retained", output_dir=str(folder))


def analyze(directory, attempts, script, lock):
    """Run one independent, single-threaded reduction per input on the assigned CPUs."""
    script_hash = hashlib.sha256(script.read_bytes()).hexdigest()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    python = Path("/opt/physicell-venv/bin/python")

    def reduce_attempt(pair):
        index, attempt = pair
        name = f"analysis-{index:02d}"
        summary = directory / f"{name}.json"
        errors = directory / f"{name}.log"
        label = Path(attempt["record"]).parent.name
        args = [str(python) if python.exists() else sys.executable, str(script), attempt["output_dir"], label]
        started = time.monotonic()
        with errors.open("wb") as log, summary.open("wb") as output:
            try:
                code = subprocess.run(args, env=env, cwd=WORKSPACE, stdout=output, stderr=log,
                                      pass_fds=(lock,), timeout=1200).returncode
            except subprocess.TimeoutExpired:
                code = 124
        attempt["analysis"] = dict(path=str(summary.relative_to(RESEARCH)), exit=code,
                                   seconds=round(time.monotonic() - started, 3), script_sha256=script_hash)
        if code or not 0 < summary.stat().st_size <= 4 * 1024 * 1024:
            return False
        try:
            data = json.loads(summary.read_text())
        except ValueError:
            return False
        return isinstance(data, (dict, list)) and bool(data)

    with ThreadPoolExecutor(max_workers=min(len(attempts), len(os.sched_getaffinity(0)))) as pool:
        valid = list(pool.map(reduce_attempt, enumerate(attempts, 1)))
    return all(valid) and hashlib.sha256(script.read_bytes()).hexdigest() == script_hash


def run(request, directory, lock, log=None):
    # A matching request always owns the same attempt directories. Recover a
    # completed prefix after a restart, never replay an ambiguous partial run.
    identity = directory.name
    receipt = directory / "result.json"
    result = {"status": "running", "work_id": request["id"], "batch": request["batch"],
              "attempts": [], "started_at": time.time()}
    binary = None
    deadline = os.getenv("ARC_BACKUP_AT")
    try:
        for index, config in enumerate(request.get("configs", []), start=1):
            name = f"{identity}-{index:02d}"
            record = RESEARCH / name
            path = record / "result.json"
            if not record.exists():
                if deadline and time.time() >= int(deadline):
                    result.update(status="allocation-ending")
                    break
                args = [sys.executable, str(RUNNER), "--workspace", str(WORKSPACE), "--work-id", request["id"],
                        "--metric", request["benchmark"], "--record-dir", str(record)]
                if request.get("check_engine"):
                    args.append("--check-engine")
                if request.get("regression_reason"):
                    args.extend(["--regression-reason", request["regression_reason"]])
                if request.get("fresh_reason"):
                    args.extend(["--fresh-reason", request["fresh_reason"]])
                args.extend(["--", model_path(config), "--run-dir", str(WORKSPACE / "build/runs" / name)])
                subprocess.run(args, cwd=WORKSPACE, pass_fds=(lock,), check=False,
                               stdout=log, stderr=subprocess.STDOUT if log else None)
            if not path.is_file():
                result.update(status="interrupted", detail=f"Inspect {name} and the batch log before retrying")
                break
            attempt = json.loads(path.read_text())
            if attempt.get("work_id") != request["id"]:
                raise ValueError(f"Attempt ownership mismatch in {name}")
            result["attempts"].append({
                "config": config, "record": f"{name}/result.json",
                "output_dir": attempt.get("output_dir"), "status": attempt["status"],
                "gpu_tests_passed": attempt.get("gpu_tests_passed"),
                "reused_result": attempt.get("reused_result"),
            })
            if attempt["status"] not in ("passed", "reused"):
                result.update(status=attempt["status"], detail=f"Inspect {name}/result.json and its logs")
                break
            if not attempt.get("binary_sha256") or (binary and binary != attempt["binary_sha256"]):
                result.update(status="inconsistent-build", detail="The executable changed between runs")
                break
            binary = attempt["binary_sha256"]
            publish(directory / "progress.json", result)
        else:
            result["status"] = "completed"
            if request.get("records"):
                result["attempts"] = [retained_attempt(row) for row in request["records"]]
            if request.get("analyzer"):
                script = input_path(request["analyzer"], (".py",))
                if not analyze(directory, result["attempts"], script, lock):
                    result.update(status="analysis-failed", detail="Inspect analysis logs and retry with records")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        result.update(status="failed", detail=str(exc)[:300])
    result["finished_at"] = time.time()
    publish(receipt, result)


def verify_result(receipt):
    relative = str(receipt.relative_to(RESEARCH))
    ledger = runpy.run_path(str(RESEARCH / "decision_evidence.py"))
    fact = ledger["batch_fact"](relative, archive=True)
    result = dict(json.loads(receipt.read_text()), path=relative, fact=fact)
    plan = json.loads((receipt.parent / "request.json").read_text())
    if plan.get("release_snapshots") and result["status"] == "completed":
        analysis = result["attempts"][0]["analysis"]
        try:
            result["cleanup"] = release_outputs(dict(
                id=plan["id"], receipt=relative, analysis=analysis["path"],
                sha256=fact["runs"][0]["analysis"], evidence_entry=fact["evidence_entry"],
            ))
        except (OSError, ValueError) as exc:
            result["cleanup"] = {"status": "retained", "detail": str(exc)[:300]}
    return result


def submit(request):
    if not all(valid_label(request.get(k)) for k in ("id", "batch")):
        raise ValueError(LABEL_HELP + " for id and batch")
    if not isinstance(request.get("benchmark"), str) or not request["benchmark"]:
        raise ValueError("A registered benchmark ID is required")
    configs, records = request.get("configs", []), request.get("records", [])
    problems = []
    if not isinstance(configs, list) or not isinstance(records, list) or bool(configs) == bool(records):
        problems.append("Supply only configs (YAML paths) or records (receipt paths) as a JSON list")
    if isinstance(configs or records, list) and not 1 <= len(configs or records) <= 8:
        problems.append("Split into batches of one to eight inputs")
    if isinstance(request.get("analyzer"), str) and not request["analyzer"].endswith(".py"):
        problems.append("Set analyzer to a .py path alone or omit it for simulation")
    if problems:
        raise ValueError(". ".join(problems))
    if "target" in request:
        target = request["target"]
        required = {"value", "unit", "source", "locator", "sha256"}
        if (not isinstance(target, dict) or set(target) != required or not request.get("analyzer")
                or type(target["value"]) not in (int, float) or not math.isfinite(target["value"])
                or any(not isinstance(target[key], str) or not target[key].strip()
                       for key in required - {"value"})):
            raise ValueError("Target needs value, unit, source path, locator, SHA-256 and an analyzer")
        ledger = runpy.run_path(str(RESEARCH / "decision_evidence.py"))
        _, source = ledger["source_path"](target["source"])
        if ledger["sha"](ledger["read_artifact"](source)) != target["sha256"]:
            raise ValueError("Target SHA-256 does not match the cited source")
    if "release_snapshots" in request and (type(request["release_snapshots"]) is not bool
            or request["release_snapshots"] and (not configs or not request.get("analyzer"))):
        raise ValueError("Snapshot release requires a config batch and an analyzer")
    if records and not request.get("analyzer"):
        raise ValueError("Analysis of retained runs requires an analyzer")
    for key in ("fresh_reason", "regression_reason", "invariance_reason"):
        if key in request and not (isinstance(request[key], str) and request[key].strip()):
            raise ValueError(f"Missing explanation for {key}")
    if request.get("regression_reason") and len(configs) != 1:
        raise ValueError("One regression credit permits a single run")
    token = hashlib.sha256(json.dumps([request["id"], request["batch"]]).encode()).hexdigest()[:24]
    directory = RESEARCH / "batches" / f"batch-{token}"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "request.json"
    receipt = directory / "result.json"
    with (directory / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "running", "batch": request["batch"]}
        if manifest.exists():
            if json.loads(manifest.read_text()) != request:
                raise ValueError("Batch name already belongs to a different plan")
            if receipt.is_file():
                return verify_result(receipt)
        deadline = os.getenv("ARC_BACKUP_AT")
        if deadline and time.time() >= int(deadline):
            return {"status": "allocation-ending"}
        if not manifest.exists():
            if configs:
                check_contrast(request)
            if request.get("analyzer"):
                input_path(request["analyzer"], (".py",))
            estimate = request.get("output_gib") if configs else 0.004 * len(records)
            if type(estimate) not in (float, int) or not math.isfinite(estimate) or estimate <= 0:
                raise ValueError("Estimate total output_gib for the batch")
            available = shutil.disk_usage(WORKSPACE).free
            if estimate * 1024**3 > available:
                return {"status": "needs-space", "required_bytes": math.ceil(estimate * 1024**3),
                        "available_bytes": available}
            publish(manifest, request)
        with (directory / "batch.log").open("ab") as log:
            run(request, directory, lock.fileno(), log)
        return verify_result(receipt)


def release_outputs(request):
    """Release only explicitly reduced snapshots belonging to this completed batch."""
    receipt = request["receipt"]
    if not re.fullmatch(r"batches/batch-[0-9a-f]{24}/result\.json", receipt):
        raise ValueError("Expected a verified batch receipt")
    manifest = RESEARCH / receipt
    if manifest.resolve() != manifest:
        raise ValueError("Unexpected receipt location")
    result = json.loads(manifest.read_text())
    if result.get("status") != "completed" or result["work_id"] != request["id"]:
        raise ValueError("Only the owner of a completed batch can release snapshots")
    evidence = RESEARCH / request["analysis"]
    if (evidence.resolve() != evidence or evidence.parent not in (RESEARCH, manifest.parent)
            or evidence.name in ("handoff.json", "overnight-handoff.md")
            or evidence.suffix not in (".md", ".json", ".csv", ".tsv", ".txt")
            or not evidence.stat().st_size):
        raise ValueError("Keep a compact analysis file directly in research/")
    runner = runpy.run_path(str(RUNNER))
    if runner["file_sha256"](evidence) != request["sha256"]:
        raise ValueError("Analysis changed during verification")
    ledger = runpy.run_path(str(Path(__file__).with_name("decision_evidence.py")))
    ledger["verify_release"](request)
    released = {}
    with (WORKSPACE / "build/.verified-cuda.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index, attempt in enumerate(result["attempts"], start=1):
            if attempt.get("status") != "passed":
                continue
            name = f"{manifest.parent.name}-{index:02d}"
            record = RESEARCH / name
            marker = record / "released.json"
            if record.resolve() != record or attempt["record"] != f"{name}/result.json":
                raise ValueError("Unexpected run record")
            if marker.exists():
                released[name] = json.loads(marker.read_text())["bytes"]
                continue
            output = WORKSPACE / "build/runs" / name
            data = json.loads((record / "result.json").read_text())
            pending = record / "release-pending.json"
            if (data["status"] != "passed" or data["work_id"] != request["id"]
                    or output.resolve() != output or str(output) != data.get("output_dir")
                    or not data.get("output_inventory")):
                raise ValueError(f"Unverified or changed output for {name}")
            tracked = subprocess.check_output(["git", "ls-files", "--", str(output)], cwd=WORKSPACE)
            if tracked:
                raise ValueError(f"Tracked files in {name}")
            pattern = re.compile(r"(initial|final|output[0-9]+)(_[a-z_]+)?\.(bin|mat|json)")
            if pending.exists():
                prior = json.loads(pending.read_text())
                if prior["request"] != request:
                    raise ValueError("A previous reduction owns this cleanup")
                snapshots = prior["snapshots"]
            else:
                if runner["output_inventory"](output) != data["output_inventory"]:
                    raise ValueError(f"Changed output for {name}")
                snapshots = {}
                for path in output.iterdir():
                    if pattern.fullmatch(path.name):
                        stat = path.stat()
                        snapshots[path.name] = [stat.st_size, stat.st_mtime_ns]
                publish(pending, {"request": request, "snapshots": snapshots})
            for filename, expected in snapshots.items():
                path = output / filename
                if not pattern.fullmatch(filename) or path.is_symlink():
                    raise ValueError("Unexpected snapshot path")
                if path.exists():
                    stat = path.stat()
                    if not path.is_file() or [stat.st_size, stat.st_mtime_ns] != expected:
                        raise ValueError(f"Snapshot changed during cleanup in {name}")
                    path.unlink()
            released[name] = sum(item[0] for item in snapshots.values())
            publish(marker, dict(request, bytes=released[name], released_at=time.time()))
            pending.unlink()
    return {"status": "released", "bytes": sum(released.values()), "runs": len(released)}


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--release":
            reply = release_outputs(json.loads(sys.argv[2]))
        else:
            reply = submit(json.loads(sys.argv[1]))
    except (ValueError, TypeError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        reply = {"status": "invalid-request", "detail": str(exc)[:300]}
    print(json.dumps(reply))
    sys.exit(0 if reply["status"] in {"completed", "released", "running"} else 1)
