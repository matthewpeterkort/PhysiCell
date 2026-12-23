"""Compare matched wells and report seed variation, including missing observations."""

import csv
import json
import math
from pathlib import Path

from .receipts import check_case, check_study


def readouts(manifest, *, time_min, quantities=(), compartment="intracellular"):
    """Read one exact sample from each completed case. Never interpolate a missing observation."""
    path = Path(manifest)
    spec = json.loads(path.read_text())
    quantities = tuple(quantities)
    if len(set(quantities)) != len(quantities) or not math.isfinite(time_min) or time_min < 0:
        raise ValueError("Use distinct quantities and a finite nonnegative observation time")
    for label, expected in spec["studies"].items():
        base = path.parent / label
        study = base / "study.json"
        check_study(study, expected)
        for case in json.loads(study.read_text())["cases"]:
            folder = base / case["path"]
            check_case(base, case, expected, required=spec.get("case_receipts", False))
            with (folder / "reconciliation.csv").open() as stream:
                frame = next((row for row in csv.DictReader(stream) if math.isclose(
                    float(row["time_min"]), time_min, rel_tol=0, abs_tol=1e-7)), None)
            values = {}
            if quantities:
                with (folder / "material.csv").open() as stream:
                    for row in csv.DictReader(stream):
                        if row["compartment"] == compartment and row["quantity"] in quantities and math.isclose(
                            float(row["time_min"]), time_min, rel_tol=0, abs_tol=1e-7
                        ):
                            values[row["quantity"]] = float(row["fmol"])
            yield dict(case=label, path=case["path"], replicate=case["replicate"], seed=case["seed"],
                       well=case["well"], variant=case["variant"], time_min=time_min, available=frame is not None,
                       plate=case["plating_input"]["sha256"],
                       **{key: int(frame[key]) if frame else None for key in ("live", "division", "death_onset", "live_removal")},
                       **{key+"_fmol": values.get(key) for key in quantities})


def interaction(rows, *, metric, first, second, both):
    """Compute the paired two-factor contrast separately for each matched well and seed."""
    labels = ("reference", first, second, both)
    if len(set(labels)) != 4:
        raise ValueError("Use four distinct case names")
    pairs = {}
    for row in rows:
        if row["case"] not in labels:
            continue
        key = tuple(row[k] for k in ("path", "plate", "replicate", "seed", "time_min", "well", "variant"))
        values = pairs.setdefault(key, {})
        if row["case"] in values:
            raise ValueError(f"Duplicate comparison arm at {key}")
        values[row["case"]] = row[metric]
    for key, values in pairs.items():
        if values.keys() != set(labels):
            raise ValueError(f"Missing matched arm at {key}")
        ref, a, b, ab = (values[k] for k in labels)
        effect = None if None in (ref, a, b, ab) else ab - a - b + ref
        yield dict(path=key[0], plate=key[1], replicate=key[2], seed=key[3], time_min=key[4],
                   metric=metric, interaction=effect, well=key[5], variant=key[6],
                   case=f"{both}-{first}-{second}+reference")


def seed_summary(rows, *, metric):
    """Describe seed variation within each plate and replicate, counting missing observations."""
    import numpy as np

    groups = {}
    dims = ("case", "well", "variant", "replicate", "plate", "time_min")
    for row in rows:
        key = tuple(row[k] for k in dims)
        seeds = groups.setdefault(key, {})
        if row["seed"] in seeds:
            raise ValueError(f"Repeated seed for {key}")
        seeds[row["seed"]] = row[metric]
    for key, seeds in groups.items():
        observed = [x for x in seeds.values() if x is not None]
        if not all(map(math.isfinite, observed)):
            raise ValueError(f"Nonfinite {metric} for {key}")
        low, median, high = np.percentile(observed, [10, 50, 90]).tolist() if observed else (None,) * 3
        yield dict(zip(dims, key, strict=True), metric=metric, n=len(observed), total=len(seeds),
                   missing_seeds=[seed for seed, x in seeds.items() if x is None], p10=low, median=median, p90=high)
