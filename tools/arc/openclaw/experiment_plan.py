"""Experiment selection, dependency resolution and scoring. No gateway or disk access."""
from decimal import Decimal
from graphlib import CycleError, TopologicalSorter
import hashlib
import json
from pathlib import Path
import re

from research_ids import LABEL_HELP, valid_label

UNCHANGED_DECISIONS = 3


def has_text(value):
    # The reader bounds the entire handoff. An analysis plan must survive intact.
    return isinstance(value, str) and bool(value.strip())


def regression_eligible(item, plan):
    return bool(item.get("regression") and set(plan.get("credits", [])) - {item["benchmark"]})


def successful_attempts(event, work_id):
    return [name for _, name, status, _ in event.get("outcomes", {}).get(work_id, [])
            if status in ("passed", "reused")]


def panel_change(before, after):
    """Compare like points. A new control can add coverage without improving any old measurement."""
    common = before.keys() & after.keys()
    improved = worsened = entered = left = 0
    lost = len(before) - len(common)
    for key in common:
        old, new = before[key], after[key]
        if new["count"] < old["count"]:
            lost += 1
            continue
        delta = Decimal(new["error"]) - Decimal(old["error"])
        improved += delta < 0
        worsened += delta > 0
        entered += new["within"] and not old["within"]
        left += old["within"] and not new["within"]
    added = len(after) - len(common)
    if lost:
        status = "reference-changed"
    elif improved and worsened:
        status = "mixed"
    elif improved or worsened:
        status = "improved" if improved else "regressed"
    else:
        status = "coverage-only" if added else "unchanged"
    return dict(status=status, compared=len(before) - lost, added=added, lost=lost,
                improved=improved, worsened=worsened, entered=entered, left=left)


def stalled_comparison(item, score):
    if item.get("kind") == "engine-test":
        return False
    before, after = item.get("score_before"), item.get("score_after")
    change = item.get("panel_change")
    if change is None:
        # Pre-upgrade decisions have only aggregate snapshots.
        return before == after == score
    return (change["status"] in {"unchanged", "coverage-only", "regressed"} and change["compared"] > 0
            and all((row or {}).get("largest_gap") == score["largest_gap"] for row in (before, after)))


def stalled_benchmarks(work, plan):
    """An empty series can stagnate before it has a numeric error to rank."""
    stalled = {}
    for metric, gap in plan.get("gaps", {}).items():
        if plan["states"].get(metric) not in ("open", "awaiting-paper-target"):
            continue
        count = 0
        for item in reversed(work["decided"].values()):
            if item["benchmark"] != metric:
                continue
            before, after = (item.get(k) or {} for k in ("score_before", "score_after"))
            change = item.get("panel_change") or {}
            if (any(after.get(k, 0) > before.get(k, 0) for k in ("measured", "within"))
                    or change.get("status") == "improved" or item.get("resolved_gap")):
                break
            count += 1
        if count >= UNCHANGED_DECISIONS:
            # The review follows the missing evidence, independent of proposal IDs or note edits.
            key = json.dumps([metric, gap], sort_keys=True).encode()
            review = "verify-" + hashlib.sha256(key).hexdigest()[:16]
            score = plan.get("scores", {}).get(metric) or {}
            stalled[metric] = dict(decisions=count, review=review, unscored=not score.get("measured"))
    return stalled


def benchmark_review(work, plan):
    candidates = []
    lookups = []
    for metric, row in work["stalled"].items():
        key = row["review"]
        waiting = work["deferred"].get(key)
        if (row["unscored"] and waiting and waiting.get("dependency") and not waiting.get("source_check")
                and not waiting.get("gate") and waiting["dependency"] not in work["deferred"]
                and not any(entry["id"] == waiting["dependency"] for entry in work["ready"])):
            lookups.append((row["decisions"], key))
        if (key in work["deferred"] or key in work["decided"]
                or any(item["id"] == key for item in work["ready"])):
            continue
        candidates.append((row["unscored"], row["decisions"], metric, key))
    if not candidates:
        # Waiting for an omitted parameter to appear on disk has no producer.
        # Try an independent source once, without interrupting scoreable work.
        if not lookups or any(not work["stalled"].get(entry["benchmark"], {}).get("unscored")
                              for entry in work["ready"]):
            return None
        _, key = max(lookups)
        item = work["deferred"].pop(key)
        item["source_check"] = item.pop("dependency")
        item["next_action"] = (
            "Check an independent source for the missing input with paper_search. Verify the primary evidence "
            "and conditions. For an omitted model parameter, check repository rules for independent calibration. "
            "Specify calibration and held-out conditions before fitting. Never use a fit as independent validation "
            "or assume an unsupported conversion. Cite the source or record the failed route and defer.")
        return item
    _, _, metric, key = max(candidates)
    gap = plan["gaps"][metric]
    points = gap["missing_targets"] or gap["unmeasured"]
    focus = points[0] if points else "coverage and comparability"
    return dict(id=key, benchmark=metric, kind="benchmark-review",
                decision=f"What prevents a defensible comparison for {metric} at {focus}?",
                criterion="Resolve a listed gap with a cited source or comparable measurement. Preserve "
                          "targets, replicates and uncertainty. If unresolved, defer on the real missing input.",
                next_action="Check the paper, units, conditions and existing reductions first. Try an independent "
                            "source or estimator. Register supported values in research/paper-benchmarks.json. "
                            "Keep fitted assumptions separate from validation. Cite the catalog and supporting "
                            "evidence. A note or an approval request alone cannot settle this.")


def supporting_artifacts(paths):
    return [p for p in paths if Path(p).name not in {"paper-benchmarks.json", "result.json"}]


def unscored_request_error(work, active, update, event):
    metric = active["benchmark"]
    if (not work.get("stalled", {}).get(metric, {}).get("unscored") or update.get("records")
            or active.get("kind") == "engine-test"):
        return None
    points = event["benchmarks"]["gaps"][metric]["unmeasured"]
    if not points:
        return "Recover a numeric paper target before requesting simulations. Defer on the missing source if needed."
    artifacts = event.get("artifacts", {})
    evidence = sorted(artifacts[p] for p in supporting_artifacts(artifacts))
    if update.get("point") not in points or not evidence or event.get("handoff_error"):
        return (f"Before another sweep, name one unmeasured point in update.point (e.g. {points[0]}) "
                "and cite evidence for comparable units and conditions in update.artifacts. "
                "Use existing analyses first or defer on the missing input.")
    if active.get("baseline_finished"):
        return "Score the completed baseline or defer on the missing evidence before another simulation."
    for previous in [*work["deferred"].values(), *work["decided"].values()]:
        if (previous["benchmark"] == metric and previous.get("baseline_finished")
                and previous.get("baseline_point") == update["point"] and previous.get("basis") == evidence):
            return f"Reuse the baseline for this point in {previous['batch_receipt']}. Its evidence is unchanged."
    active.update(baseline_point=update["point"], basis=evidence)
    return None


def resolved_gap(work, event):
    plan, active = event.get("benchmarks") or {}, work["active"]
    metric = active["benchmark"]
    baseline = work.get("baseline_panel") or {}
    if not set(baseline.get("targets", [])).issubset(event.get("targets", {}).get(metric, [])):
        return False
    if panel_change(baseline.get("points", {}), event.get("panels", {}).get(metric, {}))["lost"]:
        return False
    before = active.get("initial_gap") or {}
    after = plan.get("gaps", {}).get(active["benchmark"], {})
    score = plan.get("scores", {}).get(active["benchmark"]) or {}
    original = active.get("score_before") or {}
    if (metric not in plan.get("states", {}) or score.get("points", 0) < original.get("points", 0)
            or score.get("measured", 0) < original.get("measured", 0)):
        return False
    if active.get("baseline_point"):
        return (active["baseline_point"] not in after.get("unmeasured", [])
                and score.get("measured", 0) > original.get("measured", 0))
    return (any(before.get(k) and not after.get(k) for k in ("unverified", "incomplete_coverage"))
            or len(after.get("missing_targets", [])) < len(before.get("missing_targets", []))
            or score.get("measured", 0) > original.get("measured", 0))


def compare_to_reference(reference, pair):
    """The agent selects the observations. The registered reference determines the sign."""
    baseline, candidate = Decimal(pair["baseline"]), Decimal(pair["candidate"])
    target = Decimal(reference["target"])
    matches = [Decimal(x) for x in reference["observations"]]
    if not any(baseline == x or (x.as_tuple().exponent < 0 and baseline.quantize(x) == x) for x in matches):
        raise ValueError("The baseline does not match a registered observation. Check the point and estimator.")
    old, new = abs(baseline - target), abs(candidate - target)
    return dict(pair, point=reference["point"], target=reference["target"], provisional=reference["provisional"],
                before_error=str(old), after_error=str(new),
                direction="closer" if old > new else "farther" if old < new else "unchanged",
                gap_reduction_pct=round(float((old - new) * 100 / old), 3) if old else None)


def engine_case(metric, source, score, reference):
    # A later status note, extra control or renamed proposal does not change the experiment.
    reference = reference or {}
    return [metric, source, (score or {}).get("largest_gap"), (score or {}).get("error_pct"),
            reference.get("target"), reference.get("unit"), reference.get("source"),
            sorted(str(value) for value in reference.get("observations", []))]


def new_trial_evidence(work, earlier, metric, score, event):
    """Skip repeated inputs and count independent measurements since the last investigation."""
    if any(item in work["ready"] for item in earlier):
        return []
    covered = {finding["id"] for item in earlier for finding in item.get("prior_findings", [])}
    covered.update(item["id"] for item in earlier)
    seen, observations = set(), []
    for item in work["decided"].values():
        fresh = set()
        for batch in item.get("receipts", {}).values():
            if batch.get("status") != "completed":
                continue
            for run in batch.get("runs", []):
                key = run.get("experiment")
                if (key and key not in seen and batch.get("evidence_entry")
                        and run.get("status") == "passed" and run.get("binary") == event["latest_binary"]):
                    fresh.add(key)
                if key:
                    seen.add(key)
        if item["benchmark"] != metric:
            continue
        if item["id"] in covered or not stalled_comparison(item, score):
            observations.clear()
        elif (fresh and item.get("baseline_source") == event["engine_source"]
              and (item.get("evidence") or {}).get("entry")):
            observations.append((item, sorted(fresh)))
    if len(observations) < UNCHANGED_DECISIONS or not covered.intersection(work["decided"]):
        return []
    return observations[-UNCHANGED_DECISIONS:]


def engine_investigation(work, event):
    """After repeated unchanged comparisons, give a measured gap a different kind of test."""
    plan = event.get("benchmarks") or {}
    if not event.get("engine_source") or not event.get("latest_binary"):
        return None
    candidates = []
    for metric, score in plan.get("scores", {}).items():
        if (plan.get("states", {}).get(metric) != "open" or not score.get("measured")
                or not score.get("largest_gap")):
            continue
        recent = [item for item in work["decided"].values() if item["benchmark"] == metric][-UNCHANGED_DECISIONS:]
        if len(recent) < UNCHANGED_DECISIONS or not all(stalled_comparison(item, score) for item in recent):
            continue
        case = engine_case(metric, event["engine_source"], score, event.get("references", {}).get(metric))
        work_id = "engine-" + hashlib.sha256(json.dumps(case).encode()).hexdigest()[:16]
        # Restored jobs used the last three assignment IDs as their key. Match those
        # by inputs too. A dependency wake still resumes the original investigation.
        prior = [*work["deferred"].values(), *work["decided"].values(), *work["ready"]]
        earlier = [item for item in prior if item["id"] == work_id or (
            item.get("kind") == "engine-test" and item.get("prior_findings")
            and engine_case(item["benchmark"], item.get("baseline_source"), item.get("score_before"),
                            item.get("reference")) == case)]
        previous = None
        if earlier:
            observed = new_trial_evidence(work, earlier, metric, score, event)
            if not observed:
                continue
            recent, fresh = zip(*observed)
            work_id = "engine-" + hashlib.sha256(json.dumps([case, fresh]).encode()).hexdigest()[:16]
            if work_id in registered(work):
                continue
            prior_test = earlier[-1]
            previous = dict(id=prior_test["id"], outcome=str(prior_test.get("reason")
                            or prior_test.get("verdict") or "Unsettled")[:280],
                            evidence=list(prior_test.get("artifacts", {}))[:2])
            finding = (prior_test.get("finding") or {}).get("entry")
            if finding:
                previous["finding"] = f"refs/reproduction/evidence:{finding}/decision.json"
        candidates.append((score.get("error_pct") or 0, metric, work_id, recent, previous))
    if not candidates:
        return None
    _, metric, work_id, recent, previous = max(candidates)
    gap = plan["scores"][metric]["largest_gap"]
    findings = [{"id": item["id"], "finding": item["verdict"][:230],
                 "evidence": [p for p in item.get("artifacts", {}) if not p.endswith("result.json")][:2]}
                for item in recent]
    return dict(
        id=work_id, kind="engine-test", check_engine=True, benchmark=metric, prior_findings=findings,
        baseline_source=event["engine_source"], baseline_binary=event["latest_binary"],
        reference=event.get("references", {}).get(metric), previous_test=previous,
        decision=f"Which distinct engine assumption or implementation defect could explain the gap at {gap}?",
        criterion="Test a specific mechanism. If it survives analysis, compare a checked candidate "
                  "against the same estimator, target, inputs and seeds. Preserve provisional labels.",
        next_action="Use the new findings and repository skills to isolate a cause in src/core. "
                    "Test a different mechanism from any previous trial. Preserve the candidate and compare "
                    "before reverting. If unsupported, name the missing evidence and propose an independent test.",
    )


def comparison_changed(active, event, baseline):
    metric = active["benchmark"]
    score = event.get("benchmarks", {}).get("scores", {}).get(metric)
    return score != active.get("score_before") or bool(baseline and (
        baseline["id"] != active["id"] or baseline["points"] != event.get("panels", {}).get(metric, {})
        or baseline["targets"] != event.get("targets", {}).get(metric, [])))


def provisional_observation(item, plan):
    """A verified reduction can answer a model question before it maps to a paper condition."""
    gap = plan.get("gaps", {}).get(item["benchmark"], {})
    if (item.get("kind") or not item.get("baseline_finished") or not item.get("batch_receipt")
            or item.get("baseline_point") not in gap.get("unmeasured", [])
            or plan["states"].get(item["benchmark"]) != "open"):
        return None
    for batch in item.get("receipts", {}).values():
        if (batch.get("id") == item["id"] and batch.get("benchmark") == item["benchmark"]
                and batch.get("path") == item["batch_receipt"] and batch.get("status") == "completed"
                and batch.get("runs") and all(run.get("analysis") for run in batch["runs"])):
            return batch.get("evidence_entry")
    return None


def rule_out_error(active, event, update, baseline):
    """A pre-build exclusion can settle a hypothesis without validating a change."""
    key = active["id"]
    if (not active.get("prior_findings") or active.get("comparison") or active.get("engine_trial")
            or active.get("comparison_review") or active.get("receipts") or active.get("batch_receipt")
            or event.get("outcomes", {}).get(key) or event.get("engine_runs", {}).get(key)
            or not active.get("baseline_source") or event.get("engine_source") != active["baseline_source"]
            or not active.get("baseline_binary") or event.get("latest_binary") != active["baseline_binary"]):
        return "This investigation has a candidate, a run or a changed baseline. Use the checked comparison path."
    if not supporting_artifacts(update.get("artifacts", [])):
        return "Cite a new analysis that rules out this mechanism before implementation."
    if comparison_changed(active, event, baseline):
        return "The registered comparison changed. Restore it before recording a pre-build exclusion."
    return None


def tested_engine_change(active, event, run=None):
    current = event.get("engine_source")
    if not current:
        return None
    controls = event.get("controls", {}).get(active["baseline_binary"], {}).get(active["benchmark"], {})
    unpaired = None
    for name, source, binary, metrics, condition in event.get("engine_runs", {}).get(active["id"], []):
        if run and name != run:
            continue
        if active.get("check_engine") and not event.get("gpu_checks", {}).get(name):
            continue
        if (active["benchmark"] in metrics and source != active["baseline_source"]
                and binary != active["baseline_binary"] and current in (source, active["baseline_source"])):
            trial = dict(run=name, source=source, binary=binary, retained=current == source,
                         condition=condition, control=controls.get(condition),
                         candidate_commit=event.get("candidates", {}).get(name),
                         gpu_tests_passed=event.get("gpu_checks", {}).get(name))
            if trial["control"]:
                return trial
            unpaired = trial
    return unpaired


def reporting_only(item):
    question = item.get("decision", "").strip()
    return bool(re.search(r"(?i)\b(?:refresh|audit|review|rewrite|summarize|update)\b", question)
                and re.search(r"(?i)\b(?:status\.md|acceptance[_ -](?:evidence[_ -])?package|progress report)\b",
                              question))


def experiment_id(proposal):
    """The question identifies the experiment across retries. Its next step can change."""
    if "id" in proposal:  # Existing clients use stable scientific labels.
        return proposal["id"]
    parts = [proposal.get(k) for k in ("benchmark", "decision", "criterion")]
    if not all(has_text(value) for value in parts):
        return None
    identity = json.dumps([" ".join(value.casefold().split()) for value in parts])
    return "exp-" + hashlib.sha256(identity.encode()).hexdigest()[:20]


def registered(work):
    keys = set(work["decided"]) | set(work["deferred"]) | {r["id"] for r in work["ready"]}
    if work.get("active"):
        keys.add(work["active"]["id"])
    return keys


def resolve_references(work, item, known):
    """Only a unique, archived assignment declaration can translate a filename."""
    links = {}
    for ref in requirements(item):
        if ref in known:
            continue
        names = work.get("evidence_names", {}).get(ref, {})
        if len(names) != 1:
            continue
        owner, proof = next(iter(names.items()))
        decision = work["decided"].get(owner) or {}
        if (owner != item["id"] and (decision.get("evidence") or {}).get("entry") == proof["entry"]
                and proof["digest"] in decision.get("artifacts", {}).values()):
            links[ref] = owner
    if links:
        item.setdefault("resolved_names", {}).update(links)
        item["requires"] = list(dict.fromkeys(links.get(ref, ref) for ref in requirements(item)))


def attach_inventory(work, inventory):
    """Validate the entire old decision set before binding any incoming edges."""
    for key, row in work["decided"].items():
        entry = (row.get("evidence") or {}).get("entry")
        if entry and inventory["entries"].get(entry) != key:
            raise ValueError(f"Cannot verify saved evidence for {key}")
    work["evidence_names"] = inventory["names"]
    records = {r["id"]: r for r in work["ready"]}
    records.update(work["deferred"])
    records.update(work["decided"])
    if work.get("active"):
        records[work["active"]["id"]] = work["active"]
    for row in records.values():
        if row["id"] not in work["decided"]:
            resolve_references(work, row, records)
        if row.get("dependency"):
            row.setdefault("dependency_kind", "experiment" if row["dependency"] in records else "file")
        else:
            for key in ("dependency_kind", "dependency", "dependency_stamp"):
                row.pop(key, None)
    for batch in inventory["batches"]:
        task = records.get(batch["id"])
        if task and task["benchmark"] == batch["benchmark"]:
            task.setdefault("receipts", {})[batch["batch"]] = batch
    work["import_errors"] = inventory["errors"]
    work["last_decision"] = next(reversed(work["decided"].values()), None)


def requirements(item):
    if "requires" in item:
        deps = item["requires"]
        if not isinstance(deps, list) or any(not valid_label(k) or k == item["id"] for k in deps):
            raise ValueError("requires must be a list of other assignment IDs")
        return deps
    legacy = re.search(r"(?i)\bgated on\s+([\w.-]+)", item.get("decision", ""))
    return [legacy[1].rstrip(".")] if legacy else []


def prerequisites_met(work, item):
    for key in requirements(item):
        prior = work["decided"].get(key)
        if not prior or not prior.get("evidence", {}).get("entry"):
            return False
        if prior.get("kind") == "engine-test" and (prior.get("engine_result") != "tested-change-retained"
                or (prior.get("comparison") or {}).get("direction") == "farther"):
            return False
    return True


def wait_kind(work, update):
    key = update.get("dependency")
    if not isinstance(key, str):
        return None
    if "dependency_kind" in update:
        return update["dependency_kind"]
    if key in registered(work):
        return "experiment"
    return "file" if "." in key else None


def dependency_cycle(work):
    # A deferred task can name another assignment in place of a wake file.
    # Find cycles across both types of edge, including in restored queues.
    graph = {}
    for key, item in work["deferred"].items():
        edges = requirements(item) if item.get("gate") == "prerequisite" else []
        if item.get("dependency_kind") != "file" and item.get("dependency") in work["deferred"]:
            edges = [*edges, item["dependency"]]
        graph[key] = edges
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as exc:
        return exc.args[1]
    return []


def relevant_findings(work, item):
    def terms(text):
        return set(re.findall(r"[a-z][a-z0-9_-]{3,}|\d+(?:\.\d+)?", text.casefold()))

    wanted = terms(item["decision"] + " " + item["criterion"])
    matches = []
    for prior in reversed(work["decided"].values()):
        if prior.get("benchmark") != item["benchmark"] or not prior.get("verdict"):
            continue
        words = terms(prior.get("decision", "") + " " + prior["verdict"])
        overlap = len(wanted & words)
        if overlap:
            matches.append((overlap, prior))
    return [dict(id=p["id"], verdict=p["verdict"][:340], artifacts=list(p.get("artifacts", {}))[:2])
            for _, p in sorted(matches, key=lambda match: match[0], reverse=True)[:2]]


def arrange_queue(work, event):
    """Reserve closed comparisons until the runner can actually accept a regression."""
    plan = event.get("benchmarks") or {}
    states = plan.get("states", {})
    ready = work["ready"]
    known = registered(work)
    for item in [*ready, *work["deferred"].values()]:
        if not item.get("delivered_batches"):
            resolve_references(work, item, known)
    if not work.get("reviewed_prior_regressions"):
        for work_id, item in list(work["decided"].items()):
            records = event.get("outcomes", {}).get(work_id, [])
            if records and all(status == "regression-deferred" for _, _, status, _ in records):
                work["deferred"][work_id] = dict(item, gate="benchmark", regression=True,
                                                 reason="Prior regression lacked an eligible verified run")
                del work["decided"][work_id]
        work["last_decision"] = next(reversed(work["decided"].values()), None)
        work["reviewed_prior_regressions"] = True
    needed = {key for item in work["deferred"].values() if item.get("gate") == "prerequisite"
              for key in requirements(item)}
    for work_id, entry in list(work["deferred"].items()):
        reference = entry.get("reference") or event.get("references", {}).get(entry["benchmark"])
        if (entry.get("kind") == "engine-test" and not entry.get("gate")
                and states.get(entry["benchmark"]) == "open" and not entry.get("comparison")
                and not entry.get("comparison_review") and reference
                and reference["point"] == (entry.get("score_before") or {}).get("largest_gap")
                and tested_engine_change(entry, event)):
            # A new source may change the benchmark. It is not a dependency
            # for evaluating an already completed trial against the recorded point.
            runs = [run[0] for run in event["engine_runs"][work_id] if tested_engine_change(entry, event, run[0])]
            entry.update(reference=reference, comparison_review=True, reviewed_runs=runs,
                         next_action="Audit the numerical verdict on the completed engine trial. Reuse its "
                         "receipt and analysis files, including temporary reductions. Submit compare before "
                         "deciding. Evaluate the recorded target separately from any alternative estimates.")
            eligible = True
        elif entry.get("gate") == "space":
            eligible = event.get("workspace_free_bytes", 0) >= entry["required_bytes"]
        elif entry.get("gate") == "prerequisite":
            eligible = prerequisites_met(work, entry)
            if eligible:
                entry.pop("gate")
                entry.pop("reason", None)
        elif (entry.get("dependency_kind") != "file" and entry.get("dependency") in work["decided"]):
            eligible = bool(work["decided"][entry["dependency"]].get("evidence", {}).get("entry"))
            if eligible:
                entry["next_action"] = (f"Review the saved finding for {entry['dependency']} before resuming. "
                                        "Reuse completed work and reassess the original criterion.")
                entry.pop("dependency")
                entry.pop("dependency_kind", None)
        elif entry.get("dependency_kind") == "experiment":
            eligible = False
        elif entry.get("gate") == "benchmark":
            if states.get(entry["benchmark"]) in (None, "invalid"):
                continue
            eligible = states[entry["benchmark"]] != "closed" or regression_eligible(entry, plan)
        elif (work_id in needed and not entry.get("dependency") and not entry.get("gate")
              and not entry.get("observation_review") and not entry.get("request")
              and provisional_observation(entry, plan)):
            entry.update(finalize_only=True, observation_review=True,
                         next_action="Interpret the saved measurements and state what prevents paper validation.")
            eligible = True
        elif (not entry.get("dependency") and not entry.get("finalize_only")
              and entry.get("kind") != "engine-test" and entry.get("batch_receipt")
              and event.get("completed_batches", {}).get(work_id) == entry["batch_receipt"]):
            entry.update(finalize_only=True, next_action="Use the completed receipt and existing findings. "
                         "Submit decide with verdict, action_taken and artifacts. No simulations.")
            eligible = True
        elif not entry.get("dependency"):
            # A yielded OpenClaw turn can finish its background work after an
            # earlier controller marked the assignment as having no evidence.
            results = successful_attempts(event, work_id)
            eligible = bool(results and entry.get("reviewed_runs") != results)
            if eligible:
                entry["reviewed_runs"] = results
                entry["next_action"] = (
                    "Resume the existing analysis. Inspect the completed runs and their analysis "
                    "artifacts, apply the verdict and record it. Reuse the completed simulations."
                )
            eligible = eligible or event["goal"] != entry["goal"]
        else:
            stamp = event.get("dependencies", {}).get(entry.get("dependency"), 0)
            eligible = event["goal"] != entry["goal"] or stamp > entry.get("dependency_stamp", 0)
        if eligible:
            ready.append(entry)
            del work["deferred"][work_id]

    runnable = []
    for item in ready:
        if reporting_only(item):
            continue
        if not prerequisites_met(work, item):
            work["deferred"][item["id"]] = dict(item, gate="prerequisite", goal=event["goal"],
                                                  reason="Awaiting successful decisions on " + ", ".join(requirements(item)))
        elif states.get(item["benchmark"]) == "closed" and not regression_eligible(item, plan):
            work["deferred"][item["id"]] = dict(item, gate="benchmark", goal=event["goal"],
                                                  reason="Closed metric without eligible regression")
        else:
            runnable.append(item)
    # An admitted sweep with prepared fixtures should run before speculative work.
    def priority(item):
        metric = item["benchmark"]
        state = states.get(metric)
        score = plan.get("scores", {}).get(metric, {})
        if state == "closed":
            return (4, 0)
        if item.get("comparison_review") or item.get("finalize_only"):
            return (-1, 0)
        if item.get("request"):
            return (0, 0)
        if requirements(item):
            return (1, -float("inf"))
        if state == "open" and not score.get("provisional"):
            return (1, -(score.get("error_pct") or 0))
        if state in ("open", "awaiting-paper-target"):
            return (2, 0)
        return (3, 0)

    work["ready"] = sorted(runnable, key=priority)
    work["missing_requirements"] = {item["id"]: sorted(set(requirements(item)) - known)
                                    for item in work["deferred"].values()
                                    if item.get("gate") == "prerequisite" and set(requirements(item)) - known}
    work["stalled"] = stalled_benchmarks(work, plan)
    work["dependency_cycle"] = dependency_cycle(work)


def evidence_error(event, work, update):
    if event.get("handoff_error"):
        return event["handoff_error"]
    plan = event.get("benchmarks") or {}
    metric = work["active"]["benchmark"]
    error = plan.get("error") or plan.get("scores", {}).get(metric, {}).get("error")
    if error:
        return f"Repair the benchmark data for {metric} before continuing. {error}"
    if not update:
        return "Write update.id for this assignment and its outcome in research/handoff.json."
    status = update.get("status")
    if status == "defer":
        dependency = update.get("dependency")
        kind = wait_kind(work, update)
        if kind == "experiment":
            if not valid_label(dependency) or dependency not in registered(work):
                return "No producer exists. Submit the follow-up in proposals or name the missing input file."
            if dependency in work["decided"]:
                return "That experiment is already decided. Use its evidence now."
        elif (kind != "file" or not isinstance(dependency, str)
              or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}", dependency)):
            return "Name a real file with dependency_kind file, or propose a producer with dependency_kind experiment."
        if not has_text(update.get("reason")):
            return "Set reason to the evidence that prevents this test."
        if dependency == work["active"]["id"]:
            return "An assignment cannot wait for itself. Name the actual missing input."
        claimed = update.get("artifacts")
        if isinstance(claimed, list) and any(
            name in {dependency, f"research/{dependency}", f"/sandbox/.openclaw/research/{dependency}"}
            for name in claimed if isinstance(name, str)
        ):
            return ("Set dependency to the actual missing input, not the report you just wrote. "
                    "Keep the report in artifacts and propose an independent test.")
        return None
    if status not in ("continue", "decide"):
        return "Use run, continue, decide, wait with a unique completion file, or defer with a reason and dependency."
    claimed = update.get("artifacts")
    if not isinstance(claimed, list) or not 1 <= len(claimed) <= 4 or not all(isinstance(x, str) for x in claimed):
        return "Supply one to four evidence file paths in update.artifacts."
    artifacts = event.get("artifacts", {})
    missing = [name for name in claimed if name not in artifacts]
    if missing:
        return "Missing, empty, or oversized evidence files: " + ", ".join(missing)[:320]
    # An inventory or review can cite a finding before its benchmark is decided.
    # Only prior decisions on this benchmark compete for evidence credit.
    active = work["active"]
    used = {sha for item in work["decided"].values() if item["benchmark"] == active["benchmark"]
            for sha in item.get("artifacts", {}).values()}
    if status == "continue":
        used.update(active.get("interim_evidence", []))
    if not any(Path(name).name != "result.json" and artifacts[name] not in used for name in claimed):
        return "Include a new comparison or reviewed change. This benchmark already used these findings or only has receipts."
    if status == "continue":
        next_action = update.get("next_action")
        if not has_text(next_action) or next_action.strip() == work["active"]["next_action"].strip():
            return "Describe a different next action justified by this evidence."
    else:
        for name in ("verdict", "action_taken"):
            if not has_text(update.get(name)):
                return f"Provide {name} and keep detail in the evidence."
        if update.get("outcome") == "provisional":
            if not provisional_observation(active, plan):
                return "A provisional finding needs a completed, archived analysis for this open baseline."
            if not has_text(update.get("limitation")) or not supporting_artifacts(claimed):
                return "State the missing evidence in limitation and cite the analysis in artifacts."
            if comparison_changed(active, event, work.get("baseline_panel")):
                return "A provisional finding cannot alter a benchmark. Use the normal decision for a scored result."
        elif active.get("kind") == "benchmark-review" or active.get("baseline_point"):
            if not resolved_gap(work, event):
                return ("The scoring gap is unchanged. Register a supported comparison in paper-benchmarks.json "
                        "or defer on the missing source or condition. Preserve provisional labels when uncertain.")
            catalogs = {"research/paper-benchmarks.json", "/sandbox/.openclaw/research/paper-benchmarks.json"}
            if not catalogs.intersection(claimed) or not supporting_artifacts(claimed):
                return "Cite research/paper-benchmarks.json and the supporting evidence in update.artifacts."
        if any(reason in ("regression-deferred", "benchmark-closed") for reason in event.get("receipt_errors", {}).values()):
            return "A skipped attempt cannot validate a regression. Defer the affected comparison."
    return None


def request_batch(active, update):
    request = {"id": active["id"], "benchmark": active["benchmark"]}
    for key in ("batch", "configs", "records", "analyzer", "output_gib", "fresh_reason", "regression_reason",
                "baseline_config", "invariance_reason"):
        if key in update:
            request[key] = update[key]
    if "output_gib" not in request:
        request["output_gib"] = update.get("total_output_gib")
    # OpenClaw can propose a list of runs in its planning turn. The executor
    # always owns destination paths, even if the agent suggests run_dir.
    runs = request.get("batch")
    if isinstance(runs, list) and "configs" not in request:
        if all(isinstance(row, dict) and set(row) <= {"config", "run_dir"} for row in runs):
            request["configs"] = [row.get("config") for row in runs]
            request.pop("batch")
    if "batch" not in request and (request.get("configs") or request.get("records")):
        key = json.dumps(request, sort_keys=True).encode()
        request["batch"] = "plan-" + hashlib.sha256(key).hexdigest()[:16]
    if active.get("kind") == "engine-test" and request.get("configs"):
        request["check_engine"] = True
    return request


def admit_planned_run(work, handoff, states, event=None):
    """Keep an unassigned run request even if the planner also supplied a backlog."""
    update = (handoff or {}).get("update")
    if not isinstance(update, dict) or update.get("status") != "run":
        return
    work_id = update.get("id")
    analysis = update.get("next_action")
    if not valid_label(work_id):
        return
    if (not has_text(analysis) or work_id in work["decided"]
            or work_id == (work["active"] or {}).get("id")):
        return
    entry = next((x for x in work["ready"] if x["id"] == work_id), None)
    if entry and entry.get("batch_status") in {"submitting", "running", "completed"}:
        return  # A newer handoff cannot rewrite an in-flight request.
    if work_id in work["deferred"]:
        # A previously rejected submission can become valid after a correction.
        # Restore its assignment and criterion once, before any run exists.
        old = work["deferred"][work_id]
        if (old.get("gate") or old.get("dependency") or old.get("revised") or old.get("delivered_batches")
                or old.get("reviewed_runs") or (event or {}).get("outcomes", {}).get(work_id)
                or old.get("rejected_request") == request_batch(old, update)
                or states.get(old["benchmark"]) not in ("open", "awaiting-paper-target")):
            return
        entry = work["deferred"].pop(work_id)
        entry["revised"] = True
        work["ready"].insert(0, entry)
    if entry is None:
        metric = update.get("metric") or update.get("benchmark")
        if not isinstance(metric, str) or metric not in states:
            return
        entry = dict(id=work_id, benchmark=metric, decision=update.get("decision") or analysis,
                     criterion=update.get("criterion") or analysis, next_action=analysis)
        if not all(has_text(entry[key]) for key in ("decision", "criterion")):
            return
        if "requires" in update:
            entry["requires"] = update["requires"]
        try:
            known = registered(work)
            resolve_references(work, entry, known)
            if set(requirements(entry)) - known:
                return
        except ValueError:
            return
        if reporting_only(entry):
            return
        work["ready"].insert(0, entry)
    entry["next_action"] = analysis
    entry["request"] = request_batch(entry, update)
    if update.get("regression_reason"):
        entry["regression"] = True


def next_uncovered_gap(work, plan):
    """If the planner returned no runnable proposals, advance a concrete gap once per score."""
    known = set(work["decided"]) | set(work["deferred"])
    gated = {}
    for item in work["deferred"].values():
        if item.get("dependency"):
            gated.setdefault(item["benchmark"], []).append(item["dependency"])
    candidates = []
    for name, status in plan.get("states", {}).items():
        if status == "closed" or not has_text(name) or len(name) > 160:
            continue
        score = plan.get("scores", {}).get(name) or {}
        if name in gated and not (score.get("largest_gap") or score.get("error")):
            continue
        key = json.dumps([name, status, score], sort_keys=True).encode()
        work_id = "gap-" + hashlib.sha256(key).hexdigest()[:16]
        if work_id in known:
            continue
        gap = score.get("largest_gap")
        if score.get("error"):
            decision = f"Which benchmark record prevents scoring {name}?"
            action = ("Repair research/paper-benchmarks.json from the existing source and evidence. "
                      "Preserve all comparisons and uncertainty. Verify with --benchmark-status. "
                      + score["error"])
        elif gap:
            decision = f"Which explanation for the mismatch at {str(gap)[:160]} survives a controlled comparison?"
            action = ("Compare the paper and simulation definitions first. Use the smallest new test "
                      "that separates competing explanations, then apply and verify any justified revision.")
            if name in gated:
                action += (" Use an independent method with existing evidence. Keep the missing input "
                           f"provisional and skip the deferred work awaiting {', '.join(gated[name])[:240]}.")
        elif score.get("provisional") or status == "awaiting-paper-target":
            decision = f"Which missing source, units or measurement condition prevents scoring {name}?"
            action = ("Use an independent read-only source or estimator check. Register defensible "
                      "numeric points, mark uncertainty, or defer with the exact missing input.")
        else:
            decision = f"How does the current baseline compare with {name}?"
            action = "Measure the missing baseline with the verified runner or recover the matching artifact."
        candidates.append(dict(id=work_id, benchmark=name, decision=decision, next_action=action,
                               criterion="Cite the paper condition, measurement and resulting decision. "
                                         "Record comparable values in the benchmark catalog."))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (
        plan["states"][item["benchmark"]] == "open",
        plan.get("scores", {}).get(item["benchmark"], {}).get("error_pct") or 0,
    ))


def admit_proposals(work, event, prior, states):
    """Distinguish unusable plans from external dependencies and completed work."""
    handoff = event.get("queue") or {}
    known = [*work["ready"], *work["deferred"].values(), *work["decided"].values()]
    if work["active"]:
        known.append(work["active"])
    fields = ("id", "benchmark", "decision", "criterion", "next_action")

    def admit(proposal, current):
        if not isinstance(proposal, dict):
            return "Expected a proposal object"
        proposal = dict(proposal, id=experiment_id(proposal))
        label = str(proposal.get("id", ""))[:80]
        if not valid_label(proposal.get("id")):
            return f"{label!r} has an invalid ID. {LABEL_HELP}"
        missing = [field for field in fields if not has_text(proposal.get(field))]
        if missing:
            return f"{label} needs text in {', '.join(missing)}"
        if reporting_only(proposal):
            return f"{label} is report maintenance. Fold it into an evidence-producing decision."
        try:
            resolve_references(work, proposal, labels)
            deps = requirements(proposal)
        except ValueError as exc:
            return f"{label} {exc}"
        metric = proposal["benchmark"]
        if states and metric not in states:
            return f"{label} uses unregistered benchmark {metric[:100]}. Choose an open catalog ID"
        duplicate = next((item for item in known if label == item["id"] or
                         (metric == item["benchmark"] and
                          proposal["decision"].strip().casefold() == item["decision"].strip().casefold())), None)
        if duplicate:
            old = work["deferred"].get(label)
            if not old or duplicate is not old:
                return f"{label} already covered by {duplicate['id']}"
            # A bad reference is an input error. An unstarted proposal may correct it
            # without removing any known prerequisite or changing the question.
            before = set(requirements(old))
            missing = before - labels
            if (current and old.get("gate") == "prerequisite" and missing
                    and not old.get("delivered_batches") and not event.get("outcomes", {}).get(label)
                    and not set(deps) - labels and before - missing <= set(deps)
                    and len(set(deps)) >= len(before)
                    and all(old.get(k) == proposal[k] for k in ("benchmark", "criterion", "decision"))):
                old["replanned_from"] = requirements(old)
                old["requires"] = deps
                old["next_action"] = proposal["next_action"]
                return None
            cycle = work.get("dependency_cycle", [])
            if (current and label in cycle and old.get("gate") == "prerequisite"
                    and not old.get("delivered_batches") and not event.get("outcomes", {}).get(label)
                    and "requires" in proposal and has_text(proposal.get("independent_because"))
                    and set(deps) == set(requirements(old)) - set(cycle)
                    and all(old.get(k) == proposal[k] for k in ("benchmark", "criterion", "decision"))):
                # Replan only an unstarted test. Never satisfy the missing prerequisite
                # by pretending that an earlier investigation passed.
                del work["deferred"][label]
                old.update(replanned_from=old["requires"], requires=deps,
                           independent_because=proposal["independent_because"], next_action=proposal["next_action"])
                for key in ("gate", "reason", "request"):
                    old.pop(key, None)
                work["ready"].append(old)
                return None
            if missing:
                return f"{label} has unknown references {', '.join(sorted(missing))}. Resubmit with registered IDs."
            if old.get("gate") == "prerequisite":
                pending = [ref for ref in requirements(old) if not prerequisites_met(work, dict(id=label, requires=[ref]))]
                return f"{label} awaits {', '.join(pending) or 'scheduler evaluation'}"
            if old.get("gate") or old.get("dependency"):
                return f"{label} awaits {old.get('dependency') or old['gate']}"
            # A failed submission has no actual experiment to duplicate. Only
            # the latest handoff can revise it, once, with the same criterion.
            revised = (current and not old.get("revised") and not old.get("kind")
                       and not old.get("delivered_batches") and not successful_attempts(event, label)
                       and all(old.get(k) == proposal[k] for k in ("benchmark", "criterion", "decision"))
                       and proposal["next_action"].strip() != old.get("original_action", old["next_action"]).strip())
            if not revised:
                return f"{label} deferred. {old['reason'][:160]}"
            del work["deferred"][label]
            old.update(revised=True, next_action=proposal["next_action"])
            work["ready"].append(old)
            return None
        entry = {k: proposal[k] for k in fields}
        missing = set(deps) - labels
        if missing:
            return f"{label} has unknown references {', '.join(sorted(missing))}. Supply registered IDs or propose the producer."
        if deps:
            entry["requires"] = deps
        if proposal.get("resolved_names"):
            entry["resolved_names"] = proposal["resolved_names"]
        entry["original_action"] = entry["next_action"]
        if proposal.get("regression") is True or "--regression-reason" in entry["next_action"]:
            entry["regression"] = True
        work["ready"].append(entry)
        known.append(entry)
        return None

    reasons = []
    proposals = handoff.get("proposals", [])
    if not isinstance(proposals, list):
        reasons.append("proposals must be a JSON list")
        proposals = []
    if len(proposals) > 8:
        reasons.append("Only the first eight proposals can be considered in one handoff")
    existing = registered(work)
    labels = existing.copy()
    labels.update(experiment_id(item) for item in proposals[:8]
                  if isinstance(item, dict) and valid_label(experiment_id(item)))
    for item in proposals[:8]:
        reason = admit(item, True)
        if reason:
            reasons.append(reason)
    if prior.get("goal") == event.get("goal"):
        old = (prior.get("queue") or {}).get("proposals")
        if isinstance(old, list) and old != proposals:
            for item in old[:8]:
                admit(item, False)
    # Forward references are valid only if their producers also passed admission.
    while True:
        accepted = registered(work)
        rejected = {item["id"]: set(requirements(item)) - accepted for item in work["ready"]
                    if item["id"] not in existing and set(requirements(item)) - accepted}
        if not rejected:
            break
        for key, missing in rejected.items():
            reasons.append(f"{key} has no admitted producer for {', '.join(sorted(missing))}")
        work["ready"] = [item for item in work["ready"] if item["id"] not in rejected]
    if event.get("handoff_error"):
        reasons.insert(0, event["handoff_error"])
    return dict(offered=len(proposals), reasons=reasons)
