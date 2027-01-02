#!/usr/bin/env python3
"""Archive verified experiment receipts without changing HEAD or the index."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from decimal import Decimal
from functools import partial
from pathlib import Path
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



def measurement_spec(reference):
    if (not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
            or not isinstance(reference["sha256"], str)):
        raise ValueError("measurement_spec needs path and SHA-256")
    name, path = source_path(reference["path"])
    if str(name) != reference["path"]:
        raise ValueError("Use a canonical research/ or workspace/ path in measurement_spec")
    data = read_artifact(path)
    if sha(data) != reference["sha256"]:
        raise ValueError("Measurement spec changed. Cite the source-checked version and use a new batch name.")
    simulation_spec(data)
    return str(name), data


def parse_measurement_spec(data):
    spec = json.loads(data)
    if not isinstance(spec, dict) or any(not isinstance(spec.get(k), str) or not spec[k].strip()
                                        for k in ("scope", "locator")):
        raise ValueError("Measurement spec needs a scope and a primary-source locator")
    if spec.get("evidence_kind", "simulation") not in ("simulation", "computation"):
        raise ValueError("Measurement spec evidence_kind must be simulation or computation")
    if "required_seeds" in spec:
        seeds = spec["required_seeds"]
        if (not isinstance(seeds, list) or not 1 <= len(seeds) <= 8
                or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds)):
            raise ValueError("Measurement spec required_seeds needs one to eight distinct nonnegative integers")
    for field in ("cases", "second_read"):
        cases = spec.get(field, [])
        if (not isinstance(cases, list) or field == "cases" and not cases
                or not all(isinstance(c, dict) and "expected" in c and valid_label(c.get("name"))
                           and isinstance(c.get("locator"), str) and c["locator"].strip() for c in cases)
                or len({c["name"] for c in cases}) != len(cases)):
            raise ValueError(f"Measurement spec {field} needs unique case names, source locators, and expected outputs")
    return spec


def simulation_spec(data):
    spec = parse_measurement_spec(data)
    if spec.get("evidence_kind") == "computation":
        raise ValueError(
            "verification-unsupported: this calculation has no simulation batch. "
            "Retain the computation as provisional and investigate or implement a computation verifier. "
            "Keep the paper criterion; a simulation receipt cannot verify this calculation."
        )
    return spec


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


def read_entry(commit, key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}-[a-f0-9]{64}", key):
        raise ValueError("Missing or invalid Git evidence entry")
    manifest = git("show", f"{commit}:{key}/decision.json")
    record = json.loads(manifest)
    if entry_key(record["id"], manifest) != key:
        raise ValueError(f"Decision metadata changed for {key}")
    return record


def archived_artifact(commit, key, record, path):
    expected = record["artifacts"].get(path)
    if expected is None:
        raise ValueError(f"Evidence entry {key} has no archived {path}")
    data = git("show", f"{commit}:{key}/{path}")
    if sha(data) != expected:
        raise ValueError(f"Archived evidence changed for {key}/{path}")
    return data


def verify_entry(commit, key):
    record = read_entry(commit, key)
    for path in record["artifacts"]:
        archived_artifact(commit, key, record, path)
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
    for _ in range(4):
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
        try:
            git("update-ref", REF, commit, head or "0" * len(commit))
        except subprocess.CalledProcessError:
            if git("for-each-ref", "--format=%(objectname)", REF).strip().decode() == head:
                raise
            continue
        return key
    raise ValueError("The evidence ref changed during publication. Retry the same receipt.")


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
    if "measurement_spec" in request:
        name, data = measurement_spec(request["measurement_spec"])
        artifacts[name] = data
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
    summary = dict(id=owner, batch=name, benchmark=request["benchmark"], status=status, path=path, reproduction="provisional",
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


def completed_observation(commit, entry, benchmark=None):
    row = verify_entry(commit, entry)
    if (row["status"] != "observed" or row.get("result_kind") != "completed"
            or benchmark is not None and row["benchmark"] != benchmark):
        raise ValueError("Use a completed observation for the same benchmark")
    return row


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def check_investigation(request):
    plan = request["investigation"]
    fields = {"question", "baseline", "predictions", "decision", "protect"}
    if (not isinstance(plan, dict) or plan.keys() - (fields | {"prior_finding"})
            or fields - plan.keys()
            or not all(nonempty_text(plan[k]) for k in ("question", "baseline", "decision"))):
        raise ValueError("An investigation needs a question, baseline, predictions, decision and protect")
    predictions = plan["predictions"]
    if (not isinstance(predictions, dict) or len(predictions) != 2
            or not all(valid_label(name) and nonempty_text(result) for name, result in predictions.items())
            or len({result.strip() for result in predictions.values()}) != 2):
        raise ValueError("Give two named hypotheses with distinct predictions")
    protect = plan["protect"]
    if (not isinstance(protect, list) or not all(nonempty_text(name) for name in protect)
            or len(set(protect)) != len(protect)):
        raise ValueError("List the distinct benchmark IDs this decision must protect")
    commit = git("rev-parse", REF).strip().decode()
    baseline = completed_observation(commit, plan["baseline"], request["benchmark"])
    if not baseline.get("batch_receipt"):
        raise ValueError("A simulation investigation needs a simulation batch as its baseline")
    if "prior_finding" in plan and verify_entry(commit, plan["prior_finding"])["status"] != "finding":
        raise ValueError("prior_finding must cite an archived investigation finding")


def observation_details(commit, entry, row):
    if row.get("receipt_kind") == "computation":
        receipt = json.loads(archived_artifact(commit, entry, row, row["computation_receipt"]))
        return {}, {"attempts": [], "computation": {
            name: receipt.get(name) for name in ("evaluator", "measurement_spec", "exit_code", "stdout_sha256")
        }}
    receipt = Path(row["batch_receipt"])
    request = json.loads(archived_artifact(commit, entry, row, f"research/{receipt.parent}/request.json"))
    result = json.loads(archived_artifact(commit, entry, row, f"research/{receipt}"))
    return request, result


def archive_finding(finding):
    fields = {"observation", "outcome", "hypothesis", "finding", "next_decision", "evidence"}
    if (not isinstance(finding, dict) or finding.keys() != fields
            or not all(nonempty_text(finding[k]) for k in ("observation", "finding"))):
        raise ValueError("A finding needs an observation, outcome, hypothesis, evidence and next decision")
    decision = finding["next_decision"]
    if (not isinstance(decision, dict) or decision.keys() != {"action", "reason", "reopen_when"}
            or decision["action"] not in ("reuse", "reanalyze", "new-test", "revise-model", "verify", "find-source", "retry")
            or not all(nonempty_text(decision[k]) for k in ("reason", "reopen_when"))):
        raise ValueError("Give the next decision's action, reason and evidence that would reopen it")
    head = git("rev-parse", REF).strip().decode()
    entry = finding["observation"]
    observation = verify_entry(head, entry)
    if observation["status"] != "observed":
        raise ValueError("Attach the finding to an archived batch observation")
    request, _ = observation_details(head, entry, observation)
    plan = request.get("investigation")
    outcome, hypothesis = finding["outcome"], finding["hypothesis"]
    if observation.get("result_kind") != "completed":
        if outcome != "incompatible" or hypothesis is not None:
            raise ValueError("An incomplete batch can explain a failed procedure, not support a hypothesis")
    elif plan is None:
        if outcome != "retrospective" or hypothesis is not None:
            raise ValueError("An observation without a pinned investigation can receive a retrospective finding")
    elif outcome == "supports":
        if not isinstance(hypothesis, str) or hypothesis not in plan["predictions"]:
            raise ValueError("Name the supported hypothesis from the archived investigation")
    elif outcome not in ("inconclusive", "incompatible") or hypothesis is not None:
        raise ValueError("Use supports, inconclusive or incompatible, with a hypothesis only for supports")
    citation = finding["evidence"]
    if (not isinstance(citation, dict) or citation.keys() != {"path", "sha256"}
            or not nonempty_text(citation["sha256"])):
        raise ValueError("A finding needs the path and SHA-256 of the observed comparison evidence")
    name, path = source_path(citation["path"])
    data = read_artifact(path)
    if sha(data) != citation["sha256"]:
        raise ValueError("Finding evidence changed after it was cited")
    record = {**finding, "id": observation["id"], "benchmark": observation["benchmark"],
              "status": "finding", "evidence": {"path": str(name), "sha256": citation["sha256"]},
              "artifacts": {str(name): citation["sha256"]}}
    return {**record, "evidence_entry": archive_batch(record, {str(name): data})}


def run_context(commit, entry, row, attempt):
    path = "research/" + attempt["record"]
    receipt = json.loads(archived_artifact(commit, entry, row, path))
    inputs = receipt.get("experiment_inputs") or {}
    conditions = receipt.get("configured_conditions") or {}
    analysis = attempt.get("analysis") or {}
    analysis_path = f"research/{analysis['path']}" if analysis.get("path") else None
    return dict(receipt=path, experiment_id=receipt.get("experiment_id"), revision=receipt.get("revision"),
                engine_source=receipt.get("engine_source"), binary_sha256=receipt.get("binary_sha256"),
                selected_config=attempt.get("config") or inputs.get("arguments"), input_hashes=inputs.get("files"),
                seed=conditions.get("seed"), analyzer_sha256=analysis.get("script_sha256"),
                analysis=analysis_path, analysis_sha256=row["artifacts"].get(analysis_path),
                status=attempt.get("status"))


def comparison_history(benchmark, baseline=None, limit=10):
    if not nonempty_text(benchmark) or not 1 <= limit <= 50:
        raise ValueError("Supply a benchmark ID and use a history limit between 1 and 50")
    commit = git("for-each-ref", "--format=%(objectname)", REF).strip().decode()
    if baseline is not None:
        if not commit:
            raise ValueError("There is no evidence archive for the requested baseline")
        completed_observation(commit, baseline, benchmark)
    history = dict(benchmark=benchmark, archive=commit or None, baseline=baseline, observations=[], truncated=False)
    if not commit:
        return history

    findings, reviews, observations = {}, {}, []
    paths = git("log", "--first-parent", "--format=", "--name-only", "-z", "--diff-filter=A",
                commit, "--", "*/decision.json")
    for path in dict.fromkeys(os.fsdecode(path).strip() for path in paths.split(b"\0") if path):
        key, _, filename = path.partition("/")
        if filename != "decision.json":
            continue
        row = read_entry(commit, key)
        if row.get("benchmark") != benchmark:
            continue
        if row["status"] == "finding":
            findings.setdefault(row["observation"], (key, row))
        elif row["status"] == "reviewed":
            reviews.setdefault(row["observation"], (key, row))
        elif row["status"] == "observed":
            observations.append((key, row))

    history["truncated"] = len(observations) > limit
    selected = observations[:limit]
    if baseline is not None and all(key != baseline for key, _ in selected):
        selected.append((baseline, read_entry(commit, baseline)))
    for key, row in selected:
        request, result = observation_details(commit, key, row)
        plan = request.get("investigation")
        review_entry, review = reviews.get(key, (None, {}))
        finding_entry, finding = findings.get(key, (None, {}))
        for entry in (review_entry, finding_entry):
            if entry is not None:
                verify_entry(commit, entry)
        history["observations"].append(dict(
            evidence_entry=key, result_kind=row.get("result_kind"), result_detail=result.get("detail"),
            batch_receipt=row.get("batch_receipt"), computation_receipt=row.get("computation_receipt"),
            computation=result.get("computation"),
            investigation=plan, is_requested_baseline=baseline is not None and key == baseline,
            declares_requested_baseline=baseline is not None and plan is not None and plan["baseline"] == baseline,
            comparison=row.get("comparison"), reproduction=review.get("reproduction", "provisional"),
            review_entry=review_entry, finding_entry=finding_entry, outcome=finding.get("outcome"),
            hypothesis=finding.get("hypothesis"), finding=finding.get("finding"),
            next_decision=finding.get("next_decision"),
            needs_finding=finding_entry is None,
            runs=[run_context(commit, key, row, attempt) for attempt in result["attempts"]],
        ))
    return history


def archive_review(review):
    """Record the manager's scoped review of an immutable observation."""
    fields = {"evidence_entry", "scope", "source_checked", "method_tested",
              "matched_conditions", "required_replicas", "criterion_checked"}
    if not isinstance(review, dict) or review.keys() - fields:
        raise ValueError("Unexpected evidence review field")
    entry = review.get("evidence_entry")
    observation = verify_entry(REF, entry)
    scope = review.get("scope")
    if observation["status"] != "observed" or not isinstance(scope, str) or not scope.strip():
        raise ValueError("Review an observed batch and name the scope of the claim")

    artifacts = {}

    def citation(field, *, extra=(), with_verdict=False):
        value = review.get(field)
        if value is None:
            return None
        keys = {"path", "locator", "sha256", *extra}
        if (not isinstance(value, dict) or set(value) != (keys | {"passed"} if with_verdict else keys)
                or not all(isinstance(value[k], str) and value[k].strip() for k in keys)
                or with_verdict and type(value["passed"]) is not bool):
            raise ValueError(f"{field} needs path, locator, SHA-256 and any required method fields")
        name, path = source_path(value["path"])
        data = read_artifact(path)
        if sha(data) != value["sha256"]:
            raise ValueError(f"{field} digest does not match the cited artifact")
        artifacts[str(name)] = data
        return {**value, "path": str(name)}

    source = citation("source_checked")
    method = citation("method_tested", extra=("analyzer_sha256",))
    criterion = citation("criterion_checked", with_verdict=True)
    method_passed = False
    observed_cases = {}
    if method is not None:
        tests = json.loads(artifacts[method["path"]])
        if (not isinstance(tests, dict) or not isinstance(tests.get("command"), str)
                or not tests["command"].strip()):
            raise ValueError("Method evidence must record its test command")
        cases = tests.get("cases")
        if (not isinstance(cases, list) or not cases
                or not all(isinstance(c, dict) and {"name", "expected", "actual"} <= c.keys()
                           and isinstance(c["name"], str) and c["name"].strip() for c in cases)):
            raise ValueError("Method evidence needs named cases with expected and actual results")
        observed_cases = {c["name"]: c["actual"] for c in cases}
        if len(observed_cases) != len(cases):
            raise ValueError("Method case names must be unique")
        method_passed = all(c["actual"] == c["expected"] for c in cases)
    conditions = review.get("matched_conditions")
    if conditions is not None and (not isinstance(conditions, str) or not conditions.strip()):
        raise ValueError("Name the matched experimental conditions")
    replicas = review.get("required_replicas")
    if replicas is not None and (type(replicas) is not int or not 1 <= replicas <= 8):
        raise ValueError("Supply the number of required replicas (1–8)")

    folder = Path(observation["batch_receipt"]).parent
    plan = json.loads(git("show", f"{REF}:{entry}/research/{folder}/request.json"))
    spec_ref = plan.get("measurement_spec")
    spec_path = None
    missing_cases, failed_cases, source_disagreements = [], [], []
    spec_matches = False
    sources_agree = False
    required_seeds = []
    if spec_ref is not None:
        spec_path = spec_ref["path"]
        if observation["artifacts"].get(spec_path) != spec_ref["sha256"]:
            raise ValueError("Archived batch is missing its measurement spec")
        spec = simulation_spec(git("show", f"{REF}:{entry}/{spec_path}"))
        required_seeds = spec.get("required_seeds", [])
        source = dict(path=spec_path, sha256=spec_ref["sha256"], locator=spec["locator"])
        spec_matches = spec["scope"] == scope.strip()
        first = {c["name"]: json.dumps(c["expected"], sort_keys=True) for c in spec["cases"]}
        second = {c["name"]: json.dumps(c["expected"], sort_keys=True) for c in spec.get("second_read", [])}
        source_disagreements = sorted(name for name in first.keys() | second.keys()
                                      if first.get(name) != second.get(name))
        sources_agree = not source_disagreements
        for case in spec["cases"]:
            name = case["name"]
            if name not in observed_cases:
                missing_cases.append(name)
            elif json.dumps(observed_cases[name], sort_keys=True) != json.dumps(case["expected"], sort_keys=True):
                failed_cases.append(name)
    receipt = json.loads(git("show", f"{REF}:{entry}/research/{observation['batch_receipt']}"))
    attempts = receipt["attempts"]
    analyzer_hashes = {a.get("analysis", {}).get("script_sha256") for a in attempts}
    method_matches = method_passed and analyzer_hashes == {method["analyzer_sha256"]}
    experiments = set()
    observed_seeds = set()
    for row in attempts:
        run = json.loads(git("show", f"{REF}:{entry}/research/{row['record']}"))
        if run.get("experiment_id"):
            experiments.add(run["experiment_id"])
            seed = (run.get("configured_conditions") or {}).get("seed")
            if type(seed) is int:
                observed_seeds.add(seed)
    missing_seeds = sorted(set(required_seeds) - observed_seeds)
    if required_seeds and replicas is None:
        replicas = len(required_seeds)
    comparison = observation.get("comparison")
    criterion_met = (comparison["within_tolerance"] is True if comparison
                     else criterion is not None and criterion["passed"])
    checks = {
        "source_checked": sources_agree,
        "pinned_measurement_spec": spec_matches,
        "source_cases_covered": spec_matches and not (missing_cases or failed_cases),
        "method_tested_on_batch_analyzer": method_matches,
        "matched_conditions": conditions is not None,
        "required_replicas": (bool(required_seeds) and not missing_seeds
                              and replicas == len(required_seeds) and len(experiments) >= replicas),
        "completed_batch": observation["result_kind"] == "completed",
        "criterion_met": criterion_met,
    }
    missing = [check for check, passed in checks.items() if not passed]
    result = dict(
        id=observation["id"], benchmark=observation["benchmark"], status="reviewed",
        observation=entry, scope=scope.strip(), source_checked=source,
        method_tested=method, matched_conditions=conditions, required_replicas=replicas,
        criterion_checked=criterion, checks=checks, missing=missing,
        measurement_spec=spec_path, source_disagreements=source_disagreements,
        missing_source_cases=missing_cases, failed_source_cases=failed_cases,
        required_seeds=required_seeds, observed_seeds=sorted(observed_seeds), missing_seeds=missing_seeds,
        reproduction="provisional" if missing else "reproduced",
        artifacts={name: sha(data) for name, data in artifacts.items()},
    )
    return {**result, "evidence_entry": archive_batch(result, artifacts)}


def candidate_evidence(entries, contract=None):
    """Resolve scoped reviews to the actual model used by every archived run."""
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Name at least one comparison and its archived review")
    if contract is not None and set(entries) != set(contract["claims"]):
        raise ValueError("Final review scopes do not match the frozen required claims")
    commit = git("rev-parse", REF).decode().strip()
    models = set()
    invocations = {}
    for scope, key in sorted(entries.items()):
        review = verify_entry(commit, key)
        if (review.get("status") != "reviewed" or review.get("scope") != scope
                or review.get("reproduction") != "reproduced"):
            raise ValueError(f"The archived review for {scope} has no matching reproduction verdict")
        observation_key = review["observation"]
        observation = verify_entry(commit, observation_key)
        if observation.get("status") != "observed" or observation.get("result_kind") != "completed":
            raise ValueError(f"The review for {scope} has no completed observation")
        request, result = observation_details(commit, observation_key, observation)
        if not result.get("attempts"):
            raise ValueError(f"The review for {scope} provides no archived simulator run")
        for attempt in result["attempts"]:
            path = "research/" + attempt["record"]
            record_bytes = archived_artifact(commit, observation_key, observation, path)
            run = json.loads(record_bytes)
            inputs = run.get("experiment_inputs") or {}
            selected = (inputs.get("arguments") or [""])[0]
            config_path, _, selector = selected.partition("#")
            files = inputs.get("files") or {}
            config = files.get(config_path)
            file_digest = sha(json.dumps(files, sort_keys=True).encode())
            model = (run.get("engine_source"), run.get("binary_sha256"), config, file_digest, selector)
            if (run.get("status") not in {"passed", "reused"}
                    or run.get("status") == "passed" and run.get("simulation_exit") != 0
                    or any(not re.fullmatch(r"[a-f0-9]{64}", str(part)) for part in model[:3])):
                raise ValueError(f"The review for {scope} lacks verified engine, binary or config identity")
            models.add(model)
            invocations[sha(record_bytes)] = {"receipt": path, "experiment": run.get("experiment_id"),
                                               "status": run["status"], "contract": run.get("final_contract")}
            if contract is not None:
                claim = contract["claims"][scope]
                method = review.get("method_tested") or {}
                analysis = attempt.get("analysis") or {}
                if (request.get("measurement_spec") != claim["measurement_spec"]
                        or request.get("target") != claim.get("target")
                        or analysis.get("script_sha256") != claim["analyzer"]["sha256"]
                        or method.get("sha256") != claim["method_tested"]["sha256"]):
                    raise ValueError(f"The review for {scope} changed its frozen criterion or method")
                if claim.get("target") is None:
                    measured = json.loads(archived_artifact(
                        commit, observation_key, observation, "research/" + analysis["path"],
                    ))
                    if not isinstance(measured, dict) or measured.get("passed") is not True:
                        raise ValueError(f"The frozen analyzer for {scope} did not emit a passing verdict")
    if len(models) != 1:
        raise ValueError("The selected reviews use different engine builds or configurations")
    engine, binary, config, file_digest, selector = models.pop()
    model = {"engine_source": engine, "binary_sha256": binary, "config_sha256": config,
             "input_sha256": file_digest, "selector": selector}
    if contract is not None:
        if model != contract["model"] or len(invocations) != 1:
            raise ValueError("Full-paper acceptance requires one invocation under the frozen model")
        invocation = next(iter(invocations.values()))
        if (invocation["status"] != "passed" or not invocation["experiment"]
                or invocation["contract"] != contract["id"]):
            raise ValueError("The archived invocation was not launched under the frozen contract")
    return {"status": "verified", "model": model, "reviews": entries, "invocations": invocations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--check-spec", type=Path, help="Check a measurement spec for simulation batch support")
    command.add_argument("--history", metavar="BENCHMARK", help="Read prior observations and decisions")
    parser.add_argument("--baseline", help="Archived observation for the currently adopted benchmark baseline")
    parser.add_argument("--limit", type=int, default=10, help="Number of recent observations returned by --history")
    options = parser.parse_args()
    if options.history is None and (options.baseline is not None or options.limit != 10):
        parser.error("--baseline and --limit require --history")
    try:
        if options.check_spec is not None:
            simulation_spec(read_artifact(options.check_spec))
            print(json.dumps({"status": "supported", "evidence_kind": "simulation"}))
        else:
            print(json.dumps(comparison_history(options.history, options.baseline, options.limit)))
    except (ValueError, TypeError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
