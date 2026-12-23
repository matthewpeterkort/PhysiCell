"""One-way comparison of frozen well predictions with independently supplied observations."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .study_profiles import canonical, fingerprint
from .well_observations import write_rows


def _number(value):
    if value in (None, ""):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Use an empty field for missing data")
    return result


def _sd(values):
    return stdev(values) if len(values) > 1 else None


def _rank(root, details, metric, cases):
    """Equal weight per observed well, field and time, after averaging seeds."""
    errors = defaultdict(list)
    for row in details:
        if (row["metric"] != metric or row["use"] == "reserved" or row["status"] == "missing_observation"
                or row["quality"] not in ("", "ok")):
            continue
        if row["status"] in ("missing_prediction", "unsampled"):
            raise ValueError(f"Incomplete predictions for {metric} in variant {row['variant']}")
        errors[row["variant"]].append(row["difference"] ** 2)
    variants = {str(case["variant"]): case for case in cases}
    if not errors or errors.keys() != variants.keys() or len({len(d) for d in errors.values()}) != 1:
        raise ValueError(f"No common unflagged, non-reserved observations for {metric}")
    rows = []
    for variant, values in errors.items():
        case = variants[variant]
        path = root / case["path"] / "coverage.json"
        if fingerprint(path) != case["coverage_sha256"]:
            raise ValueError(f"Frozen parameter values changed for variant {variant}")
        parameters = json.loads(path.read_text())["resolved"]
        rows.append(dict(variant=variant, metric=metric, observations=len(values), rmse=math.sqrt(mean(values)),
                         volume_ml=case["volume_ml"], **{f"parameter.{k}": v for k, v in parameters.items()}))
    return sorted(rows, key=lambda row: (row["rmse"], int(row["variant"])))


def score_study(run, observations, output, *, ranking_metric=None):
    """Compare all observations. Only rank variants when a calibration metric is requested."""
    root, path, output = Path(run), Path(observations), Path(output)
    receipt = json.loads((root / "complete.json").read_text())
    for name in ("study", "predictions"):
        if receipt[name + "_sha256"] != fingerprint(root / (name + (".json" if name == "study" else ".csv"))):
            raise ValueError(f"Frozen {name} changed after simulation")
    manifest = json.loads((root / "study.json").read_text())
    plan = manifest["observation"]
    wells = {w["name"]: w for w in manifest["protocol"]["wells"]}
    metrics = plan["metrics"]
    expected_seeds = defaultdict(lambda: defaultdict(set))
    for case in manifest["cases"]:
        expected_seeds[case["well"]][str(case["variant"])].add(str(case["seed"]))
    with path.open(newline="", encoding="utf-8-sig") as stream:
        targets = list(csv.DictReader(stream))
    keys = {(t["well"], t["field"], round(_number(t["minutes_since_dosing"]), 7)) for t in targets}
    lookup = defaultdict(list)
    with (root / "predictions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["well"], row["field"], round(float(row["minutes_since_dosing"]), 7)
            if key in keys:
                lookup[key].append(row)
    valid = set()
    details, envelopes, per_seed = [], [], []
    replicate_groups = defaultdict(list)
    for target in targets:
        well, field, metric = target["well"], target["field"], target["metric"]
        t = _number(target["minutes_since_dosing"])
        key = well, field, round(t, 7)
        if well not in wells or metric not in metrics or (key, metric) in valid:
            raise ValueError(f"Unknown well, undeclared metric or duplicate target {key}, {metric}")
        valid.add((key, metric))
        measured = _number(target["observed"])
        category = "reserved" if well in plan["holdouts"] else "diagnostic"
        quality = target.get("quality", "")
        prefix = {"well": well, "replicate": wells[well]["replicate"], "field": field,
                  "minutes_since_dosing": target["minutes_since_dosing"], "metric": metric, "use": category,
                  "observed": target["observed"], "quality": quality}
        variants = defaultdict(dict)
        for prediction in lookup.get(key, ()):
            value = _number(prediction.get(metric) if prediction.get("available") == "False" else prediction[metric])
            if value is not None:
                by_seed = variants[prediction["variant"]]
                if prediction["seed"] in by_seed:
                    raise ValueError(f"Duplicate prediction for {key} and seed {prediction['seed']}")
                by_seed[prediction["seed"]] = value
            per_seed.append({**prefix, "variant": prediction["variant"], "seed": prediction["seed"],
                             "predicted": value, "difference": value - measured
                             if measured is not None and value is not None else None})
        means = []
        for variant, seeds in sorted(expected_seeds[well].items()):
            values = variants[variant].values()
            predicted = mean(values) if values else None
            difference = predicted - measured if measured is not None and predicted is not None else None
            if predicted is not None:
                means.append(predicted)
            band = plan["bands"].get(metric)
            if measured is None:
                status = "missing_observation"
            elif not lookup.get(key):
                status = "unsampled"
            elif predicted is None or variants[variant].keys() != seeds:
                status = "missing_prediction"
            elif quality and quality != "ok":
                status = "flagged"
            elif band is None or manifest["diagnostic"]:
                status = "descriptive"
            else:
                status = "inside_band" if abs(difference) <= band else "outside_band"
            details.append({**prefix, "variant": variant, "seeds": len(values), "mean_prediction": predicted,
                            "seed_sd": _sd(values), "difference": difference, "band": band, "status": status})
            if difference is not None and status not in ("flagged", "missing_prediction"):
                doses = json.dumps(wells[well]["doses_nM"], sort_keys=True)
                group = (doses, field, t, metric, category, variant)
                replicate_groups[group].append((wells[well]["replicate"], measured, predicted))
        envelopes.append({**prefix, "variants": len(means), "min_prediction": min(means, default=None),
                          "max_prediction": max(means, default=None)})
    if not details:
        raise ValueError("No observations supplied")
    summaries = []
    for (doses, field, t, metric, category, variant), group in sorted(replicate_groups.items()):
        by_replicate = defaultdict(list)
        for replicate, observation, prediction in group:
            by_replicate[replicate].append((observation, prediction))
        obs = [mean(v[0] for v in rows) for rows in by_replicate.values()]
        pred = [mean(v[1] for v in rows) for rows in by_replicate.values()]
        summaries.append({"doses_nM": doses, "field": field, "minutes_since_dosing": t, "metric": metric,
                          "use": category, "variant": variant, "biological_replicates": len(obs),
                          "observed_mean": mean(obs), "biological_sd": _sd(obs), "predicted_mean": mean(pred),
                          "mean_difference": mean(pred) - mean(obs)})
    ranking = _rank(root, details, ranking_metric, manifest["cases"]) if ranking_metric is not None else None
    output.mkdir(parents=True)
    if ranking:
        write_rows(output / "ranking.csv", ranking)
    write_rows(output / "comparison.csv", details)
    write_rows(output / "seeds.csv", per_seed)
    write_rows(output / "envelope.csv", envelopes)
    write_rows(output / "replicates.csv", summaries)
    (output / "comparison.json").write_text(canonical({**receipt, "targets_sha256": fingerprint(path),
                                                      "status": "diagnostic" if manifest["diagnostic"] else "scored"}))
    return output / "comparison.csv"
