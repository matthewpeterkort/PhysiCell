"""Score raw benchmark observations identically at the controller and the GPU gate."""
from decimal import Decimal
import hashlib
import json
import math

BENCHMARK_TOLERANCE = Decimal("0.05")


def compare_point(name, point, source):
    if not isinstance(point, dict):
        raise ValueError(f"{name}: expected a metric record")
    target = point.get("target")
    observations = point.get("observations", [])
    if not isinstance(observations, list):
        raise ValueError(f"{name}: expected a list of observations")
    if target is None and not observations:
        return None
    for value in [target, *observations]:
        if type(value) not in (int, Decimal) or not Decimal(value).is_finite():
            raise ValueError(f"{name}: expected finite numeric values")
    if not (point.get("source") or source):
        raise ValueError(f"{name}: a paper target needs a source")
    if observations and not point.get("evidence"):
        raise ValueError(f"{name}: observations need an evidence reference")
    if not observations:
        return {"within": False, "observed": False}
    error = max(abs(value - target) for value in observations)
    relative = float(Decimal(error) * 100 / abs(target)) if target else None
    if relative is not None and not math.isfinite(relative):
        raise ValueError(f"{name}: relative error is out of range")
    return {"within": error <= abs(target) * BENCHMARK_TOLERANCE, "observed": True,
            "absolute_error": str(error),
            "error_pct": round(relative, 5) if relative is not None else None}


def curve_rows(points, prefix=()):
    """Allow one flat curve or a family of named curves with their own abscissas."""
    if not isinstance(points, dict) or not points:
        raise ValueError("curve_points must contain named comparisons")
    for label, point in points.items():
        path = (*prefix, label)
        if not isinstance(point, dict) or not point:
            raise ValueError(f"{'/'.join(path)}: expected a point or group")
        if "target" in point or "observations" in point:
            yield path, point
        else:
            yield from curve_rows(point, path)


def score_metric(name, metric, panel=None, references=None, gaps=None, targets=None):
    if not isinstance(metric, dict):
        raise ValueError(f"{name}: expected a metric record")
    curve = "curve_points" in metric
    if curve and (metric.get("target") is not None or metric.get("observations")):
        raise ValueError(f"{name}: put curve targets and observations under curve_points")
    rows = list(curve_rows(metric["curve_points"])) if curve else [((name,), metric)]
    comparisons = {key: compare_point("/".join(key), row, metric.get("source")) for key, row in rows}
    uncertain = bool(metric.get("provisional")) or any(row.get("provisional") for _, row in rows)
    incomplete = curve and metric.get("coverage_complete") is not True
    if gaps is not None:
        missing = sorted("/".join(k) for k, result in comparisons.items() if result is None)
        unmeasured = sorted("/".join(k) for k, result in comparisons.items() if result and not result["observed"])
        if missing or unmeasured or uncertain or incomplete:
            gaps[name] = dict(missing_targets=missing, unmeasured=unmeasured,
                              unverified=uncertain, incomplete_coverage=incomplete)
    if not any(comparisons.values()):
        return "awaiting-paper-target", None
    measured = {key: row for key, row in comparisons.items() if row and row["observed"]}
    if panel is not None or targets is not None:
        for key, point in rows:
            if point.get("target") is None:
                continue
            reference = [key, str(Decimal(point["target"]).normalize()),
                         point.get("unit", metric.get("unit")), point.get("source") or metric.get("source")]
            identity = hashlib.sha256(json.dumps(reference, sort_keys=True, default=str).encode()).hexdigest()
            if targets is not None:
                targets.setdefault(name, []).append(identity)
            if panel is not None and key in measured:
                panel[identity] = dict(error=measured[key]["absolute_error"], within=measured[key]["within"],
                                       count=len(point["observations"]))
    within = sum(row["within"] for row in measured.values())
    provisional = uncertain or incomplete
    score = {"points": len(rows), "measured": len(measured), "within": within,
             "provisional": provisional}
    gaps = {k: row["error_pct"] for k, row in measured.items() if not row["within"]}
    if gaps:
        worst = max(gaps, key=lambda k: gaps[k] if gaps[k] is not None else float("inf"))
        score.update(largest_gap="/".join(worst), error_pct=gaps[worst])
        if references is not None:
            row = dict(rows)[worst]
            references[name] = dict(point=score["largest_gap"], target=str(row["target"]),
                                    observations=[str(x) for x in row["observations"]],
                                    evidence=str(row["evidence"])[:480], provisional=provisional,
                                    unit=str(row.get("unit", metric.get("unit", ""))),
                                    source=str(row.get("source") or metric.get("source"))[:240])
    return ("closed" if within == len(rows) and not provisional else "open"), score


def score_inputs(catalog_text, progress_text=None, previous=None):
    """Compute scores from the inputs. Disregard any verdict submitted by a worker."""
    panels, references, gaps, targets = {}, {}, {}, {}
    benchmarks = json.loads(catalog_text, parse_float=Decimal)
    if not isinstance(benchmarks, dict):
        raise ValueError("Benchmark catalog must be an object keyed by metric ID")
    states, scores = {}, {}
    for name, metric in benchmarks.items():
        try:
            panel = {}
            states[name], score = score_metric(name, metric, panel, references, gaps, targets)
            before = (previous or {}).get(name)
            if before:
                current = set(targets.get(name, []))
                if ((score or {}).get("points", 0) < before["points"] or len(current) < len(before["targets"])
                        or states[name] == "closed" and not current.issuperset(before["targets"])):
                    raise ValueError("Restore the registered targets. Verify revised targets provisionally before scoring.")
                if any(panel.get(key, {}).get("count", 0) < count for key, count in before["counts"].items()
                       if key in current):
                    raise ValueError("Restore the previous number of observations for this comparison")
            if panel:
                panels[name] = panel
        except (ValueError, ArithmeticError) as exc:
            # One malformed series must not remove the gates on unrelated metrics.
            references.pop(name, None)
            states[name], score = "invalid", {"error": str(exc)[:240]}
        if score:
            scores[name] = score
    for name in (previous or {}).keys() - states.keys():
        states[name], scores[name] = "invalid", {"error": "Restore the missing metric in paper-benchmarks.json"}
    closed = {name for name, status in states.items() if status == "closed"}
    credited = closed
    if progress_text is not None:
        progress = json.loads(progress_text)
        credit = progress.get("credited_closed_metrics") if isinstance(progress, dict) else None
        if not isinstance(credit, list) or not all(isinstance(name, str) for name in credit):
            raise ValueError("Expected a list of credited_closed_metrics")
        credited = set(credit)
    return {"states": states, "scores": scores, "credits": sorted(closed - credited), "gaps": gaps,
            "panels": panels, "references": references, "targets": targets}


def benchmark_status(catalog):
    return score_inputs(catalog.read_text())["states"]


def benchmark_plan(catalog):
    progress = catalog.with_name("paper-benchmark-progress.json")
    return score_inputs(catalog.read_text(), progress.read_text() if progress.exists() else None)
