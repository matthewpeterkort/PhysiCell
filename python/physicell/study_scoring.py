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


def score_study(run, observations, output):
    """Preserve missing frames and original quality flags. No selection of a best parameter or seed."""
    root, path, output = Path(run), Path(observations), Path(output)
    receipt = json.loads((root / "complete.json").read_text())
    for name in ("study", "predictions"):
        if receipt[name + "_sha256"] != fingerprint(root / (name + (".json" if name == "study" else ".csv"))):
            raise ValueError(f"Frozen {name} changed after simulation")
    manifest = json.loads((root / "study.json").read_text())
    plan = manifest["observation"]
    wells = {w["name"]: w for w in manifest["protocol"]["wells"]}
    metrics = plan["metrics"]
    expected_seeds = defaultdict(set)
    for case in manifest["cases"]:
        expected_seeds[(case["well"], str(case["variant"]))].add(case["seed"])
    lookup = defaultdict(list)
    with (root / "predictions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["well"], row["field"], round(float(row["minutes_since_dosing"]), 7)
            lookup[key].append(row)
    output.mkdir(parents=True)
    valid = set()
    details, envelopes, per_seed = [], [], []
    replicate_groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for target in csv.DictReader(stream):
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
            variants = defaultdict(list)
            for prediction in lookup.get(key, ()):
                value = _number(prediction.get(metric) if prediction.get("available") == "False" else prediction[metric])
                if value is not None:
                    variants[prediction["variant"]].append(value)
                per_seed.append({**prefix, "variant": prediction["variant"], "seed": prediction["seed"],
                                 "predicted": value, "difference": value - measured
                                 if measured is not None and value is not None else None})
            means = []
            for variant in sorted({str(c["variant"]) for c in manifest["cases"] if c["well"] == well}):
                values = variants[variant]
                predicted = mean(values) if values else None
                difference = predicted - measured if measured is not None and predicted is not None else None
                if predicted is not None:
                    means.append(predicted)
                band = plan["bands"].get(metric)
                if measured is None:
                    status = "missing_observation"
                elif not lookup.get(key):
                    status = "unsampled"
                elif predicted is None or len(values) != len(expected_seeds[(well, variant)]):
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
    write_rows(output / "comparison.csv", details)
    write_rows(output / "seeds.csv", per_seed)
    write_rows(output / "envelope.csv", envelopes)
    write_rows(output / "replicates.csv", summaries)
    (output / "comparison.json").write_text(canonical({**receipt, "targets_sha256": fingerprint(path),
                                                      "status": "diagnostic" if manifest["diagnostic"] else "scored"}))
    return output / "comparison.csv"
