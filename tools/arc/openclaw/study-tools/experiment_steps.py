#!/usr/bin/env python3
"""Run one bounded sandbox operation requested by a Temporal Activity."""

import errno
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import decision_evidence as evidence
from verified_cuda import (
    backup_due, experiment_inputs, experiment_key, file_sha256, output_inventory, prepare_cuda, run_cuda, save,
)

RESEARCH = Path(__file__).resolve().parent
WORKSPACE = Path.cwd().resolve()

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


def retained_attempt(value):
    path = evidence.run_receipt_path(value)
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


def receipt_directory(request):
    if not all(evidence.valid_label(request.get(key)) for key in ("id", "batch", "benchmark")):
        raise ValueError("Supply valid work, receipt and comparison labels")
    directory = RESEARCH / "batches" / evidence.batch_directory(request["id"], request["batch"])
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "request.json"
    if manifest.is_file():
        if json.loads(manifest.read_text()) != request:
            raise ValueError("This receipt name belongs to another request")
    else:
        if request.get("measurement_spec"):
            evidence.measurement_spec(request["measurement_spec"])
        if request.get("investigation"):
            evidence.check_investigation(request)
        save(manifest, request)
    return directory


def receipt(directory, *, archive=True):
    result_path = directory / "result.json"
    if not result_path.is_file():
        return {"status": "launch-unconfirmed"}
    relative = str(result_path.relative_to(RESEARCH))
    if not archive:
        return dict(json.loads(result_path.read_text()), path=relative)
    _, result, fact = evidence.archive_receipt(relative)
    return dict(result, path=relative, fact=fact)


def write_receipt(directory, request, status, attempts, *, archive=True):
    save(directory / "result.json", dict(status=status, work_id=request["id"], batch=request["batch"],
                                         attempts=attempts, finished_at=time.time()))
    return receipt(directory, archive=archive)


def prepare(request):
    configs = request.get("configs")
    if not isinstance(configs, list) or len(configs) != 1:
        raise ValueError("A simulation Activity prepares one configuration")
    estimate = request.get("output_gib")
    if type(estimate) not in (int, float) or not math.isfinite(estimate) or estimate <= 0:
        raise ValueError("Provide a positive output size estimate in GiB")
    if request.get("measurement_spec"):
        evidence.measurement_spec(request["measurement_spec"])
    selected = model_path(configs[0])
    identity, _ = experiment_inputs(WORKSPACE, selected)
    if identity["files"] != request["input_digests"]:
        return {"status": "inputs-changed", "detail": "Scientific input digests changed before build"}
    prepared = prepare_cuda(WORKSPACE, request["candidate_engine_sha256"], check_engine=request.get("check_engine") is True)
    if prepared["status"] == "prepared":
        prepared["experiment"] = experiment_key(identity, WORKSPACE / selected.partition("#")[0], prepared)
    return prepared


def original_run(commit, entry, observation):
    if observation.get("status") != "observed" or observation.get("result_kind") != "completed":
        return None
    plan, result = evidence.observation_details(commit, entry, observation)
    if plan.get("records") or len(result["attempts"]) != 1:
        return None
    reference = result["attempts"][0]["record"]
    archived = evidence.archived_artifact(commit, entry, observation, "research/" + reference)
    run = json.loads(archived)
    inputs = run.get("experiment_inputs") or {}
    args = inputs.get("arguments") or []
    if (run.get("status") != "passed" or run.get("simulation_exit") != 0 or not args
            or any(not re.fullmatch(r"[a-f0-9]{64}", str(run.get(field)))
                   for field in ("engine_source", "binary_sha256"))):
        return None
    config = Path(args[0].partition("#")[0])
    if str(config.absolute()) not in (inputs.get("files") or {}):
        return None
    return experiment_key(inputs, config, run), reference, archived, run


def index_archive():
    head = evidence.git("for-each-ref", "--format=%(objectname)", evidence.REF).strip().decode()
    entries = {}
    if head:
        for key in evidence.git("ls-tree", "-d", "--name-only", "-z", head).decode().split("\0"):
            if not key:
                continue
            observation = evidence.read_entry(head, key)
            indexed = original_run(head, key, observation)
            if indexed:
                entries.setdefault(indexed[0], key)
    return {"status": "indexed", "entries": entries}


def check_reuse(request):
    entry = request["evidence_entry"]
    commit = evidence.git("rev-parse", evidence.REF).strip().decode()
    observation = evidence.verify_entry(commit, entry)
    original = original_run(commit, entry, observation)
    if not original or original[0] != request["experiment"]:
        raise ValueError("Archived simulator receipt does not match the requested experiment")
    _, reference, archived, run = original
    reusable = {"status": "already-run", "records": [], "receipt": observation["batch_receipt"],
                "fact": {"evidence_entry": entry, "experiment": request["experiment"]},
                "detail": "Use the archived evidence, or give a fresh_reason if new raw output is required"}
    try:
        local = evidence.run_receipt_path(reference)
        raw = retained_attempt(reference)
        if (local.read_bytes() == archived and run.get("output_inventory")
                and not (local.parent / "release-pending.json").exists()
                and not (local.parent / "released.json").exists()
                and output_inventory(Path(raw["output_dir"])) == run["output_inventory"]):
            return dict(reusable, status="reused", records=[reference], detail=None)
    except (OSError, ValueError, IndexError, KeyError):
        pass
    return reusable


def pinned_file(reference):
    if not isinstance(reference, dict) or not {"path", "sha256"} <= reference.keys():
        raise ValueError("Supply a source or method file with its SHA-256")
    _, path = evidence.source_path(reference["path"])
    data = evidence.read_artifact(path)
    if evidence.sha(data) != reference["sha256"]:
        raise ValueError(f"Frozen artifact changed: {reference['path']}")
    return data


def freeze_contract(request):
    candidate = request["adopted"]
    proposed = request["proposal"]
    source_sha = request["source_sha256"]
    if not candidate or proposed["candidate"] != candidate["id"] or not source_sha:
        raise ValueError("Pin the current adopted candidate and a verified article source")
    inventory = json.loads(pinned_file(proposed["inventory"]))
    coverage = json.loads(pinned_file(proposed["coverage_review"]))
    claims = inventory["claims"]
    scopes = coverage["required_scopes"]
    if (not isinstance(claims, dict) or not claims or inventory["source_sha256"] != source_sha
            or coverage["source_sha256"] != source_sha or not isinstance(scopes, list)
            or coverage["inventory_sha256"] != proposed["inventory"]["sha256"]
            or len(scopes) != len(claims) or set(scopes) != set(claims)
            or not set(candidate["reviews"]) <= set(claims)):
        raise ValueError("The primary article, reviewed inventory, and protected comparisons disagree")
    for scope, claim in claims.items():
        spec = evidence.simulation_spec(pinned_file(claim["measurement_spec"]))
        if spec["scope"] != scope:
            raise ValueError(f"The frozen measurement spec names a different scope: {scope}")
        pinned_file(claim["analyzer"])
        tested = json.loads(pinned_file(claim["method_tested"]))
        cases = tested.get("cases") or []
        if (not tested.get("command") or not cases
                or any("actual" not in case or case["actual"] != case.get("expected") for case in cases)):
            raise ValueError(f"The frozen analyzer has no passing method fixture: {scope}")
        if "target" in claim:
            pinned_file({"path": claim["target"]["source"], "sha256": claim["target"]["sha256"]})
    prepared = request["prepared"]
    files = request["input_digests"]
    selected = model_path(request["config"])
    path, _, selector = selected.partition("#")
    model = {"engine_source": prepared["engine_source"], "binary_sha256": prepared["binary_sha256"],
             "config_sha256": files[path], "input_sha256": evidence.sha(json.dumps(files, sort_keys=True).encode()),
             "selector": selector}
    if any(candidate[key] != value for key, value in model.items()):
        raise ValueError("The final invocation would run a different model from the adopted candidate")
    contract = {"model": model, "candidate": candidate["id"], "claims": claims, "source_sha256": source_sha,
                "inventory": proposed["inventory"], "coverage_review": proposed["coverage_review"]}
    return {"status": "frozen", "contract": dict(contract, id=evidence.sha(json.dumps(contract, sort_keys=True).encode()))}


def simulate(request, *, inspect=False):
    if (not isinstance(request.get("configs"), list) or len(request["configs"]) != 1
            or "analyzer" in request or "records" in request):
        raise ValueError("A simulation Activity launches one configuration")
    if inspect:
        directory = RESEARCH / "batches" / evidence.batch_directory(request["id"], request["batch"])
        manifest = directory / "request.json"
        if not manifest.is_file() or json.loads(manifest.read_text()) != request:
            return {"status": "launch-unconfirmed"}
    else:
        directory = receipt_directory(request)
    if (directory / "result.json").is_file():
        return receipt(directory, archive=False)
    name = f"{directory.name}-01"
    record = RESEARCH / name
    path = record / "result.json"
    if not path.is_file():
        if inspect or record.exists():
            return {"status": "launch-unconfirmed"}
        if backup_due():
            return {"status": "allocation-ending"}
        estimate = request.get("output_gib")
        if type(estimate) not in (int, float) or not math.isfinite(estimate) or estimate <= 0:
            raise ValueError("Provide a positive output size estimate in GiB")
        if estimate * 1024 ** 3 > shutil.disk_usage(WORKSPACE).free:
            return {"status": "needs-space", "detail": "Estimated output exceeds available disk space"}
        if request["prepared"]["engine_source"] != request["candidate_engine_sha256"]:
            raise ValueError("The prepared engine differs from the pinned experiment")
        run_cuda(WORKSPACE, model_path(request["configs"][0]), record, WORKSPACE / "build/runs" / name,
                 work_id=request["id"], benchmark=request["benchmark"], prepared=request["prepared"],
                 fresh_reason=request.get("fresh_reason"), regression_reason=request.get("regression_reason"),
                 input_digests=request["input_digests"], final_contract=request.get("final_contract"))
        if not path.is_file():
            return {"status": "launch-unconfirmed" if record.exists() else "allocation-ending"}
    attempt = json.loads(path.read_text())
    if attempt.get("work_id") != request["id"]:
        raise ValueError("Run receipt belongs to another request")
    row = {"config": request["configs"][0], "record": f"{name}/result.json",
           "output_dir": attempt.get("output_dir"), "status": attempt["status"],
           "gpu_tests_passed": attempt.get("gpu_tests_passed"), "reused_result": attempt.get("reused_result")}
    status = "completed" if row["status"] in {"passed", "reused"} else row["status"]
    return write_receipt(directory, request, status, [row], archive=False)


def reduce_outputs(request):
    if not 1 <= len(request.get("records", ())) <= 8 or request.get("configs"):
        raise ValueError("A CPU analysis needs archived simulation receipts")
    directory = receipt_directory(request)
    with (directory / "analysis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / "result.json").is_file():
            return receipt(directory)
        script = input_path(request["analyzer"], (".py",))
        script_hash = file_sha256(script)
        if script_hash != request["analyzer_sha256"]:
            return {"status": "inputs-changed", "detail": "Analyzer changed after proposal"}
        attempts = [retained_attempt(reference) for reference in request["records"]]
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        for index, attempt in enumerate(attempts, 1):
            summary = directory / f"analysis-{index:02d}.json"
            args = [sys.executable, str(script), attempt["output_dir"], Path(attempt["record"]).parent.name]
            started = time.monotonic()
            try:
                raw = RESEARCH / Path(attempt["output_dir"]).name
                with (raw / ".snapshots.lock").open("a") as snapshots, summary.open("wb") as output, \
                        summary.with_suffix(".log").open("wb") as errors:
                    fcntl.flock(snapshots, fcntl.LOCK_SH)
                    if (raw / "released.json").exists() or (raw / "release-pending.json").exists():
                        return {"status": "analysis-failed", "detail": "Original snapshots were released"}
                    code = subprocess.run(args, cwd=WORKSPACE, env=env, stdout=output, stderr=errors,
                                          pass_fds=(lock.fileno(), snapshots.fileno()), timeout=1200).returncode
                if code or not json.loads(evidence.read_artifact(summary)):
                    return {"status": "analysis-failed", "detail": str(summary.relative_to(RESEARCH))}
            except (OSError, ValueError, subprocess.TimeoutExpired):
                return {"status": "analysis-failed", "detail": str(summary.relative_to(RESEARCH))}
            attempt["analysis"] = {"path": str(summary.relative_to(RESEARCH)), "exit": 0,
                                   "seconds": round(time.monotonic() - started, 3), "script_sha256": script_hash}
        if file_sha256(script) != script_hash:
            return {"status": "inputs-changed", "detail": "Analyzer changed during reduction"}
        return write_receipt(directory, request, "completed", attempts)


def release_outputs(request):
    """Release raw snapshots only after the corresponding reductions are archived."""
    relative = request["receipt"]
    if not re.fullmatch(r"batches/batch-[0-9a-f]{24}/result\.json", relative):
        raise ValueError("Expected an analysis receipt")
    plan, result, fact = evidence.archive_receipt(relative)
    if (result["status"] != "completed" or not plan.get("analyzer")
            or request["evidence_entry"] != fact["evidence_entry"]):
        raise ValueError("Snapshot release requires archived analysis")
    evidence.verify_entry(evidence.REF, fact["evidence_entry"])
    released = {}
    pattern = re.compile(r"(initial|final|output[0-9]+)(_[a-z_]+|_mesh0|_microenvironment0)?\.(bin|mat|json)")
    for attempt in result["attempts"]:
        path = evidence.run_receipt_path(attempt["record"])
        record = path.parent
        data = json.loads(path.read_text())
        if data["status"] != "passed":
            continue
        output = WORKSPACE / "build" / "runs" / record.name
        if str(output) != data.get("output_dir") or output.resolve() != output:
            raise ValueError("Unexpected snapshot directory")
        with (record / ".snapshots.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            marker = record / "released.json"
            if marker.exists():
                released[record.name] = json.loads(marker.read_text())["bytes"]
                continue
            pending = record / "release-pending.json"
            if pending.exists():
                prior = json.loads(pending.read_text())
                if prior["request"] != request:
                    raise ValueError("Another analysis owns this snapshot release")
                names = prior["snapshots"]
            else:
                if not data.get("output_inventory") or output_inventory(output) != data["output_inventory"]:
                    raise ValueError("Snapshots changed before release")
                if subprocess.check_output(["git", "ls-files", "--", str(output)], cwd=WORKSPACE):
                    raise ValueError("Refusing to remove tracked files")
                names = {file.name: file_sha256(file) for file in output.iterdir() if pattern.fullmatch(file.name)}
                save(pending, {"request": request, "snapshots": names})
            released_bytes = 0
            for name, sha in names.items():
                file = output / name
                if not pattern.fullmatch(name) or file.is_symlink():
                    raise ValueError("Unexpected snapshot path")
                if file.exists():
                    if not file.is_file() or file_sha256(file) != sha:
                        raise ValueError("Snapshot changed during release")
                    released_bytes += file.stat().st_size
                    file.unlink()
            released[record.name] = released_bytes
            save(marker, dict(request, bytes=released_bytes, released_at=time.time()))
            pending.unlink()
    return {"status": "released", "bytes": sum(released.values())}


def maintain_reserve(release):
    reserve = WORKSPACE.parent / ".disk-recovery.reserve"
    free = shutil.disk_usage(WORKSPACE).free
    if release or free < 64 * 1024 ** 2:
        reserve.unlink(missing_ok=True)
    elif WORKSPACE.stat().st_dev == reserve.parent.stat().st_dev and free >= 256 * 1024 ** 2:
        try:
            with reserve.open("xb") as stream:
                os.posix_fallocate(stream.fileno(), 0, 32 * 1024 ** 2)
        except FileExistsError:
            pass
        except OSError as error:
            reserve.unlink(missing_ok=True)
            if error.errno != errno.ENOSPC:
                raise
    return {"status": "ok"}


if __name__ == "__main__":
    action, payload = sys.argv[1:]
    try:
        request = json.loads(payload)
        if action == "prepare":
            maintain_reserve(False)
            result = prepare(request)
        elif action in ("simulate", "inspect"):
            result = simulate(request, inspect=action == "inspect")
        elif action == "reduce":
            result = reduce_outputs(request)
        elif action == "archive":
            relative = request["receipt"]
            if not re.fullmatch(r"batches/batch-[0-9a-f]{24}/result\.json", relative):
                raise ValueError("Expected a simulation receipt")
            result = receipt((RESEARCH / relative).parent)
        elif action == "lookup":
            result = check_reuse(request)
        elif action == "index-archive":
            result = index_archive()
        elif action == "review":
            result = evidence.archive_review(request)
        elif action == "finding":
            result = evidence.archive_finding(request)
        elif action == "candidate-evidence":
            result = evidence.candidate_evidence(request["reviews"], request.get("contract"))
        elif action == "freeze":
            result = freeze_contract(request)
        elif action == "archive-acceptance":
            if request.get("status") != "accepted" or not evidence.valid_label(request.get("run")):
                raise ValueError("Expected a verified acceptance record")
            name = "research/acceptance.json"
            data = json.dumps(request, sort_keys=True, indent=2).encode()
            entry = evidence.archive_batch(
                {"id": request["run"], "status": "accepted", "artifacts": {name: evidence.sha(data)}},
                {name: data},
            )
            result = {"status": "archived", "evidence_entry": entry}
        elif action == "release":
            result = release_outputs(request)
        elif action == "reserve":
            result = maintain_reserve(request.get("release") is True)
        else:
            raise ValueError("Unknown experiment Activity")
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        result = {"status": "operation-error", "detail": str(error)[:300]}
    print(json.dumps(result))
