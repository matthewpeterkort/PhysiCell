#!/usr/bin/env python3
"""Store cited decision files in the repository bundle without changing HEAD or the index."""
import hashlib
import json
from decimal import Decimal
import os
from pathlib import Path
import re
import subprocess
import sys

from research_ids import LABEL_HELP, valid_label


REF = "refs/reproduction/evidence"
RESEARCH = Path(__file__).resolve().parent
WORKSPACE = Path.cwd().resolve()
LIMIT = 4 * 1024 * 1024
FIELDS = ("id", "benchmark", "decision", "criterion", "status", "verdict", "action_taken",
          "next_action", "score_before", "score_after", "metric_state", "batch_receipt", "artifacts",
          "kind", "baseline_source", "baseline_binary", "engine_trial", "engine_result", "panel_change",
          "reference", "comparison", "requires", "resolved_gap", "baseline_point", "basis",
          "dependency", "dependency_kind", "reason", "result_kind", "provisional_result")


def git(*args, data=None):
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=ARC research controller",
         "-c", "user.email=controller@localhost", *args],
        cwd=WORKSPACE, input=data, capture_output=True, check=True, timeout=30,
    ).stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_path(name):
    """Keep both the source and the restored path within their declared roots."""
    if not isinstance(name, str) or not 1 <= len(name) <= 256:
        raise ValueError("Expected an evidence path")
    path = Path(name)
    for label, base in (("research", RESEARCH), ("workspace", WORKSPACE)):
        if path.is_absolute() and path.is_relative_to(base):
            path = Path(label) / path.relative_to(base)
            break
    parts = path.parts
    if (len(parts) < 2 or parts[0] not in ("research", "workspace")
            or any(p.startswith(".") for p in parts)
            or path.name in ("handoff.json", "overnight-handoff.md", "openclaw.json")
            or parts[1] in ("build", "node_modules")
            or path.suffix.lower() in (".bin", ".mat", ".sqlite", ".jsonl", ".pem", ".key")):
        raise ValueError("Cite a compact file under research/ or workspace/ outside transient state")
    base = RESEARCH if parts[0] == "research" else WORKSPACE
    target = base.joinpath(*parts[1:])
    if target.resolve() != target:
        raise ValueError(f"Symlink in evidence path {path}")
    return path, target


def read_artifact(path):
    if not path.is_file() or not 0 < path.stat().st_size <= LIMIT:
        raise ValueError(f"Missing, empty or oversized evidence file {path.name}")
    with path.open("rb") as source:
        data = source.read(LIMIT + 1)
    if not 0 < len(data) <= LIMIT:
        raise ValueError(f"Evidence size changed for {path.name}")
    return data


def comparison_values(update, hashes):
    names, keys = update.get("artifacts"), update.get("path")
    if (not isinstance(names, list) or len(names) != 2 or not all(isinstance(n, str) for n in names)
            or not isinstance(keys, list) or not keys or len(keys) > 32):
        raise ValueError("Use two JSON artifacts in baseline, candidate order and one shared key path")
    values, runs = [], []
    for name in names:
        _, path = source_path(name)
        raw = read_artifact(path)
        if sha(raw) != hashes.get(name):
            raise ValueError("Comparison changed after observation")
        data = json.loads(raw, parse_float=Decimal)
        if not isinstance(data, dict):
            raise ValueError("Comparison files must be JSON objects")
        runs.append(data.get("run_id") or Path(str(data.get("run_dir") or "")).name)
        for key in keys:
            if isinstance(data, dict) and isinstance(key, str) and key in data:
                data = data[key]
            elif isinstance(data, list) and type(key) is int and 0 <= key < len(data):
                data = data[key]
            else:
                raise ValueError("Use a path present in both files for the same condition and estimator")
        if type(data) not in (int, Decimal) or not Decimal(data).is_finite():
            raise ValueError("Both measurements must be finite JSON numbers")
        values.append(str(data))
    if not valid_label(runs[1]) or runs[0] == runs[1]:
        raise ValueError("The candidate JSON needs its own verified run_id or run_dir")
    return dict(baseline=values[0], candidate=values[1], run=runs[1])


def tree(files):
    entries = []
    for name, value in files.items():
        if isinstance(value, dict):
            entry = b"040000 tree " + tree(value)
        else:
            entry = b"100644 blob " + git("hash-object", "-w", "--stdin", data=value).strip()
        entries.append(entry + b"\t" + os.fsencode(name) + b"\0")
    return git("mktree", "-z", data=b"".join(entries)).strip()


def entry_key(work_id, manifest):
    # Preserve existing Git paths. The digest includes the unmodified label.
    prefix = work_id if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}", work_id) else "decision"
    return f"{prefix}-{sha(manifest)}"


def checked_manifest(item):
    work_id = item["id"]
    artifacts = item["artifacts"]
    if not valid_label(work_id):
        raise ValueError(LABEL_HELP + " for the decision ID")
    limit = 10 if item.get("status") == "observed" else 4
    if not isinstance(artifacts, dict) or not 1 <= len(artifacts) <= limit:
        raise ValueError(f"Expected one to {limit} cited files")
    record = {k: item[k] for k in FIELDS if k in item}
    record["artifacts"] = {}
    for name, digest in artifacts.items():
        path, _ = source_path(name)
        if not re.fullmatch("[0-9a-f]{64}", digest) or str(path) in record["artifacts"]:
            raise ValueError(f"Invalid or duplicate evidence digest for {path}")
        record["artifacts"][str(path)] = digest
    manifest = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    return entry_key(work_id, manifest), manifest, record["artifacts"]


def verify_entry(commit, key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}-[a-f0-9]{64}", key):
        raise ValueError("Missing or invalid Git evidence entry")
    manifest = git("show", f"{commit}:{key}/decision.json")
    record = json.loads(manifest)
    if entry_key(record["id"], manifest) != key:
        raise ValueError(f"Decision metadata changed for {key}")
    for path, expected in record["artifacts"].items():
        if sha(git("show", f"{commit}:{key}/{path}")) != expected:
            raise ValueError(f"Archived evidence changed for {key}/{path}")
    return record


def verify_release(request):
    record = verify_entry(REF, request.get("evidence_entry"))
    if (record["id"] != request["id"] or record["status"] != "decide"
            or record.get("batch_receipt") != request["receipt"]
            or record["artifacts"].get("research/" + request["analysis"]) != request["sha256"]):
        raise ValueError("Git evidence must match this decision, completed batch and analysis")


def evidence_names(commit, key, item):
    """Bind a finding to its stated author, never to another study that cited it."""
    if item.get("status") != "decide":
        return {}
    bindings = {}
    for path, digest in item["artifacts"].items():
        name = Path(path)
        if name.parent != Path("research") or name.suffix != ".md":
            continue
        data = git("show", f"{commit}:{key}/{path}")
        if sha(data) != digest:
            raise ValueError(f"Changed evidence for {key}")
        owners = re.findall(r"^Assignment\s+`([^`\n]+)`", data[:4096].decode(errors="replace"), re.M)
        if owners != [item["id"]]:
            continue
        for ref in (name.name, name.stem, name.stem.removesuffix("_finding")):
            if valid_label(ref) and ref != item["id"]:
                bindings[ref] = {"entry": key, "digest": digest}
    return bindings


def record(item, recovery=None):
    key, manifest, artifacts = checked_manifest(item)
    head = git("for-each-ref", "--format=%(objectname)", REF).strip().decode()
    if item.get("provisional_result"):
        observation = verify_entry(head, item["provisional_result"]["observation"])
        if (observation.get("status") != "observed" or observation.get("result_kind") != "completed"
                or any(observation.get(k) != item.get(k) for k in ("id", "benchmark", "batch_receipt"))):
            raise ValueError("The archived observation does not match this experiment")
    previous = git("ls-tree", "-z", head) if head else b""
    if b"\t" + key.encode() + b"\0" not in previous:
        files = {"decision.json": manifest}
        for name, expected in artifacts.items():
            path, target = source_path(name)
            # A migration may supply the exact historical bytes of an edited file.
            if recovery and (recovery / expected).is_file():
                target = recovery / expected
            data = read_artifact(target)
            if sha(data) != expected:
                raise ValueError(f"File changed after verification: {name}. Recheck the evidence.")
            cursor = files
            for component in path.parts[:-1]:
                cursor = cursor.setdefault(component, {})
            cursor[path.name] = data
        entry = b"040000 tree " + tree(files) + b"\t" + key.encode() + b"\0"
        root = git("mktree", "-z", data=previous + entry).strip().decode()
        parents = ["-p", head] if head else []
        commit = git("commit-tree", root, *parents, "-m", "Record " + item["id"]).strip().decode()
        saved = verify_entry(commit, key)
        # Compare and swap the ref. A concurrent writer must never lose a decision.
        git("update-ref", REF, commit, head or "0" * len(commit))
        head = commit
    else:
        saved = verify_entry(head, key)
    mark_reviewed(head, item)
    return {"status": "recorded", "ref": REF, "entry": key, "commit": head, "files": len(artifacts),
            "names": evidence_names(head, key, saved)}


def batch_fact(path, *, archive=False):
    """Verify the actual attempts, independently of the agent's interpretation."""
    if not re.fullmatch(r"batches/batch-[a-f0-9]{24}/result\.json", path):
        raise ValueError("Invalid batch receipt path")
    artifacts = {}

    def read(relative):
        name, target = source_path("research/" + relative)
        data = read_artifact(target)
        artifacts[str(name)] = sha(data)
        return json.loads(data)

    result = read(path)
    folder = Path(path).parent
    request = read(str(folder / "request.json"))
    owner, name = request["id"], request["batch"]
    token = sha(json.dumps([owner, name]).encode())[:24]
    if (not valid_label(owner) or not valid_label(name) or result.get("work_id") != owner
            or result.get("batch") != name or folder.name != "batch-" + token):
        raise ValueError("Batch owner or request does not match its receipt")
    status = result["status"]
    attempts = result["attempts"]
    expected = request.get("configs") or request.get("records")
    if (not isinstance(expected, list) or not 1 <= len(expected) <= 8
            or status == "completed" and len(attempts) != len(expected)):
        raise ValueError("Batch attempt count does not match the request")
    runs = []
    for index, row in enumerate(attempts, 1):
        run = row["record"]
        if not re.fullmatch(r"[^/]+/result\.json", run) or not valid_label(Path(run).parent.name):
            raise ValueError("Invalid run receipt")
        data = read_artifact(source_path("research/" + run)[1])
        receipt = json.loads(data)
        if request.get("configs"):
            if (run != f"{folder.name}-{index:02d}/result.json" or receipt.get("work_id") != owner
                    or row.get("config") != expected[index - 1] or row["status"] != receipt.get("status")):
                raise ValueError("Simulation does not belong to this batch")
        elif not (row["status"] == "retained" and source_path("research/" + run)[1] ==
                  source_path(expected[index - 1])[1]):
            raise ValueError("Wrong retained run")
        if status == "completed" and not (receipt.get("status") == "reused" or
                receipt.get("status") == "passed" and receipt.get("simulation_exit") == 0):
            raise ValueError("Unsuccessful run marked complete")
        fact = dict(run=Path(run).parent.name, status=row["status"], digest=sha(data),
                    experiment=receipt.get("experiment_id"), binary=receipt.get("binary_sha256"))
        if request.get("analyzer") and status == "completed":
            analysis = row.get("analysis") or {}
            filename = str(folder / f"analysis-{index:02d}.json")
            if analysis.get("exit") != 0 or analysis.get("path") != filename or not read(filename):
                raise ValueError("Unverified analysis")
            fact["analysis"] = artifacts["research/" + filename]
        runs.append(fact)
    summary = dict(id=owner, batch=name, benchmark=request["benchmark"], status=status, path=path,
                   runs=runs, digest=artifacts["research/" + path], finished=result.get("finished_at"))
    if archive:
        stored = record(dict(id=owner, benchmark=request["benchmark"], status="observed",
                             result_kind=status, batch_receipt=path, artifacts=artifacts))
        summary["evidence_entry"] = stored["entry"]
    return summary


def inventory(archive_ids=()):
    """Recover verified names and receipts for an older allocation without replaying jobs."""
    head = git("for-each-ref", "--format=%(objectname)", REF).strip().decode()
    names = {}
    entries = {}
    for key in git("ls-tree", "--name-only", head).decode().splitlines() if head else ():
        item = verify_entry(head, key)
        if item["status"] == "decide":
            entries[key] = item["id"]
        for label, proof in evidence_names(head, key, item).items():
            names.setdefault(label, {})[item["id"]] = proof
    batches, errors = [], {}
    for receipt in sorted(RESEARCH.glob("batches/batch-*/result.json")):
        path = str(receipt.relative_to(RESEARCH))
        try:
            batch = batch_fact(path)
            if batch["id"] in archive_ids:
                batch = batch_fact(path, archive=True)
            batches.append(batch)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors[path] = str(exc)[:160]
    return dict(entries=entries, names=names, batches=batches, errors=errors)


def mark_reviewed(head, item):
    trial = item.get("engine_trial") or {}
    candidate = trial.get("candidate_commit")
    if (candidate and item.get("comparison") and item["comparison"].get("run") == trial.get("run")
            and re.fullmatch("[0-9a-f]{40}", candidate)):
        tree_id = git("rev-parse", candidate + "^{tree}").strip().decode()
        ref = "refs/reproduction/candidates/" + tree_id
        if git("for-each-ref", "--format=%(objectname)", ref).strip().decode() == candidate:
            reviewed = "refs/reproduction/reviewed/" + candidate
            if not git("for-each-ref", "--format=%(objectname)", reviewed):
                git("update-ref", reviewed, head, "0" * len(head))


def verify(reconcile=False):
    head = git("rev-parse", "--verify", REF).strip().decode()
    keys = git("ls-tree", "--name-only", head).decode().splitlines()
    count = 0
    for key in keys:
        item = verify_entry(head, key)
        if reconcile:
            mark_reviewed(head, item)
        count += len(item["artifacts"])
    return {"ref": REF, "commit": head, "entries": len(keys), "files": count}


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--inventory"]:
            print(json.dumps(inventory(json.loads("".join(sys.argv[2:]) or "[]"))))
        elif sys.argv[1:] in (["--verify"], ["--reconcile-reviews"]):
            print(json.dumps(verify(reconcile=sys.argv[1] == "--reconcile-reviews")))
        else:
            print(json.dumps(record(json.loads("".join(sys.argv[1:])))))
    except (ValueError, TypeError, OSError, KeyError, subprocess.SubprocessError) as exc:
        if sys.argv[1:] in (["--verify"], ["--reconcile-reviews"]):
            sys.exit(f"Evidence verification failed: {exc}")
        print(json.dumps({"status": "error", "detail": str(exc)[:250]}))
