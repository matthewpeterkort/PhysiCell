#!/usr/bin/env python3
"""Archive verified experiment receipts without changing HEAD or the index."""
from contextlib import contextmanager
from decimal import Decimal
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

REF = "refs/reproduction/evidence"
RESEARCH = Path(__file__).resolve().parent
WORKSPACE = Path.cwd().resolve()
LIMIT = 4 * 1024 * 1024
LABEL_HELP = "Use 1–64 printable characters starting with a letter or digit, without /, backslash or .."


def valid_label(value):
    return (isinstance(value, str) and 1 <= len(value) <= 64 and value[0].isalnum()
            and value.isprintable() and value == value.strip()
            and all(fragment not in value for fragment in ("/", "\\", "..")))


def git(*args, data=None, env=None, root=None, author="ARC research controller", timeout=30):
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", f"user.name={author}",
         "-c", "user.email=controller@localhost", *args],
        cwd=WORKSPACE if root is None else root, input=data, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE if root is None else None, check=True, timeout=timeout,
    ).stdout


@contextmanager
def git_index(root, *, author="ARC research controller", timeout=30):
    with TemporaryDirectory() as scratch:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(scratch) / "index"), GIT_LITERAL_PATHSPECS="1")
        yield partial(git, root=root, author=author, timeout=timeout, env=env)


def batch_directory(owner, name):
    return "batch-" + sha(json.dumps([owner, name]).encode())[:24]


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


def run_receipt_path(name):
    if isinstance(name, str) and re.fullmatch(r"[^/]+/result\.json", name):
        name = "research/" + name
    key, path = source_path(name)
    if key.parts[0] != "research" or len(key.parts) != 3 or key.name != "result.json" or not valid_label(key.parts[1]):
        raise ValueError("Use a verified research/RUN_ID/result.json")
    return path


def entry_key(work_id, manifest):
    # Preserve existing Git paths. The digest includes the unmodified label.
    prefix = work_id if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}", work_id) else "decision"
    return f"{prefix}-{sha(manifest)}"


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
    observation = (record["status"] == "observed" and record.get("result_kind") == "completed"
                   and request["analysis"] == str(Path(request["receipt"]).with_name("analysis-01.json")))
    if (record["id"] != request["id"] or not (record["status"] == "decide" or observation)
            or record.get("batch_receipt") != request["receipt"]
            or record["artifacts"].get("research/" + request["analysis"]) != request["sha256"]):
        raise ValueError("Git evidence must match this decision, completed batch and analysis")


def archive_batch(item, artifacts):
    manifest = (json.dumps(item, sort_keys=True, indent=2) + "\n").encode()
    key = entry_key(item["id"], manifest)
    head = git("for-each-ref", "--format=%(objectname)", REF).strip().decode()
    if head and git("ls-tree", "-z", head, "--", key):
        verify_entry(head, key)
        return key

    with git_index(WORKSPACE) as index:
        index("read-tree", head or "--empty")
        files = {"decision.json": manifest, **artifacts}
        entries = [
            b"100644 " + git("hash-object", "-w", "--stdin", data=data).strip()
            + b"\t" + os.fsencode(f"{key}/{name}") + b"\0"
            for name, data in files.items()
        ]
        index("update-index", "-z", "--index-info", data=b"".join(entries))
        root = index("write-tree").strip().decode()
    parents = ["-p", head] if head else []
    commit = git("commit-tree", root, *parents, "-m", "Record " + item["id"]).strip().decode()
    git("update-ref", REF, commit, head or "0" * len(commit))
    return key


def archive_receipt(path):
    """Verify the actual attempts, independently of the agent's interpretation."""
    if not re.fullmatch(r"batches/batch-[a-f0-9]{24}/result\.json", path):
        raise ValueError("Invalid batch receipt path")
    artifacts = {}

    def read(relative):
        name, target = source_path("research/" + relative)
        data = read_artifact(target)
        artifacts[str(name)] = data
        return json.loads(data)

    result = read(path)
    folder = Path(path).parent
    request = read(str(folder / "request.json"))
    owner, name = request["id"], request["batch"]
    if (not valid_label(owner) or not valid_label(name) or result.get("work_id") != owner
            or result.get("batch") != name or folder.name != batch_directory(owner, name)):
        raise ValueError("Batch owner or request does not match its receipt")
    status = result["status"]
    attempts = result["attempts"]
    expected = request.get("configs") or request.get("records")
    if (not isinstance(expected, list) or not 1 <= len(expected) <= 8
            or status == "completed" and len(attempts) != len(expected)):
        raise ValueError("Batch attempt count does not match the request")
    runs = []
    measurements = []
    for index, row in enumerate(attempts, 1):
        run = row["record"]
        if not re.fullmatch(r"[^/]+/result\.json", run) or not valid_label(Path(run).parent.name):
            raise ValueError("Invalid run receipt")
        receipt = read(run)
        if request.get("configs"):
            if (run != f"{folder.name}-{index:02d}/result.json" or receipt.get("work_id") != owner
                    or row.get("config") != expected[index - 1] or row["status"] != receipt.get("status")):
                raise ValueError("Simulation does not belong to this batch")
        elif row["status"] != "retained" or run_receipt_path(run) != run_receipt_path(expected[index - 1]):
            raise ValueError("Wrong retained run")
        if status == "completed" and not (receipt.get("status") == "reused" or
                receipt.get("status") == "passed" and receipt.get("simulation_exit") == 0):
            raise ValueError("Unsuccessful run marked complete")
        fact = dict(run=Path(run).parent.name, status=row["status"], digest=sha(artifacts["research/" + run]),
                    experiment=receipt.get("experiment_id"), binary=receipt.get("binary_sha256"))
        if request.get("analyzer") and status == "completed":
            analysis = row.get("analysis") or {}
            filename = str(folder / f"analysis-{index:02d}.json")
            if analysis.get("exit") != 0 or analysis.get("path") != filename:
                raise ValueError("Unverified analysis")
            measured = read(filename)
            if not measured:
                raise ValueError("Empty analysis")
            measurements.append(measured)
            fact["analysis"] = sha(artifacts["research/" + filename])
        runs.append(fact)
    summary = dict(id=owner, batch=name, benchmark=request["benchmark"], status=status, path=path,
                   runs=runs, digest=sha(artifacts["research/" + path]), finished=result.get("finished_at"))
    target = request.get("target")
    comparison = None
    if status == "completed" and target is not None:
        source, source_file = source_path(target["source"])
        data = read_artifact(source_file)
        if sha(data) != target["sha256"]:
            raise ValueError("The cited source changed after admission")
        artifacts[str(source)] = data
        center = Decimal(str(target["value"]))
        margin = abs(center) * Decimal("0.05")
        values = [m["value"] for m in measurements
                  if isinstance(m, dict) and m.get("unit") == target["unit"]
                  and type(m.get("value")) in (int, float)]
        if len(values) != len(expected) or any(not Decimal(str(v)).is_finite() for v in values):
            raise ValueError("Each analyzer result needs a finite value in the target unit")
        comparison = dict(target=target, values=values,
                          within_tolerance=all(abs(Decimal(str(v)) - center) <= margin for v in values))
        summary["comparison"] = comparison
    item = dict(id=owner, benchmark=request["benchmark"], status="observed",
                result_kind=status, batch_receipt=path,
                artifacts={name: sha(data) for name, data in artifacts.items()})
    if comparison is not None:
        item["comparison"] = comparison
    summary["evidence_entry"] = archive_batch(item, artifacts)
    return request, result, summary
