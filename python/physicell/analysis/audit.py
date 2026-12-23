"""Reconcile saved live counts and report inventory residuals at every study sample."""

import csv
import json
import math
from pathlib import Path

from ..study_profiles import fingerprint
from .receipts import check_case, check_study


def _records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def _counts(path, interval, samples):
    initial = None
    count = 0
    for row in _records(path):
        time = float(row.pop("time_min"))
        if not math.isclose(time, interval * count, abs_tol=1e-7):
            raise ValueError(f"Unexpected census time {time} in {path}")
        values = {key: int(value) for key, value in row.items()}
        if initial is None:
            initial = values["live"]
        expected = initial + values["insertion"] + values["division"] - values["death_onset"] - values["live_removal"]
        if expected != values["live"]:
            raise ValueError(f"Unbalanced live population at {time} min in {path}")
        count += 1
    if count != samples:
        raise ValueError(f"Expected {samples} census samples in {path}, found {count}")
    return dict(initial_live=initial, **values)


def _inventory(path, names, interval, samples):
    results = {name: dict(n=0, max_abs_fmol=0., max_relative=None, peak_time_min=None) for name in names}
    for row in _records(path):
        field = row["substrate"]
        t = float(row["time_min"])
        if field not in results or not math.isclose(t, results[field]["n"] * interval, abs_tol=1e-7):
            raise ValueError(f"Unexpected inventory {field} at {t} min in {path}")
        totals = results[field]
        supplied = sum(float(row[key]) for key in ("initial_fmol", "added_fmol", "inserted_fmol"))
        error = abs(float(row["residual_fmol"]))
        if not math.isfinite(error) or not math.isfinite(supplied) or supplied < 0:
            raise ValueError(f"Invalid inventory {field} at {t} min in {path}")
        totals["n"] += 1
        totals["max_abs_fmol"] = max(totals["max_abs_fmol"], error)
        if supplied and (totals["max_relative"] is None or error / supplied > totals["max_relative"]):
            totals.update(max_relative=error / supplied, peak_time_min=t)
    for field, totals in results.items():
        if totals["n"] != samples:
            raise ValueError(f"Expected {samples} samples of {field} in {path}, found {totals['n']}")
    return results


def audit(manifest, *, case_index=None):
    """Read a completed study, or one finished worker in a larger validated study."""
    path = Path(manifest)
    study = json.loads(path.read_text(encoding="utf-8"))
    interval = study["observation"]["interval_min"]
    samples = 1 + round(study["protocol"]["end_min"] / interval)
    cases = study["cases"]
    if case_index is None:
        expected = check_study(path)
    else:
        if not 0 <= case_index < len(cases):
            raise ValueError("Invalid case index")
        expected = fingerprint(path)
    for index, case in enumerate(cases):
        if case_index is not None and index != case_index:
            continue
        folder = path.parent / case["path"]
        check_case(path.parent, case, expected, required=case_index is not None or study.get("case_receipts", False))
        counts = _counts(folder / "reconciliation.csv", interval, samples)
        ledgers = _inventory(folder / "bath.csv", study["inventories"], interval, samples)
        yield dict(path=case["path"], well=case["well"], seed=case["seed"], replicate=case["replicate"],
                   plate=case["plating_input"]["sha256"], samples=samples, counts=counts, inventories=ledgers)
