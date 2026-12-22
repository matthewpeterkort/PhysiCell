"""Audit fixed-fill wells from frozen cells, actual field commits, images and lineage events."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

from physicell import Snapshot
from physicell.study import Exchange, WellStudy
from physicell.study_profiles import canonical, fingerprint, read_input
from physicell.well_observations import write_rows

HERE = Path(__file__).parent


def cases(source, sparse, census):
    """Two densities by all declared depths and seeds. Only the scheduled operation varies within a trio."""
    base = WellStudy.from_yaml(source)
    protocol = base.protocol
    control, _ = protocol.wells
    event, = protocol.exchanges
    sham = Exchange(time_min=event.time_min, fraction=event.fraction, action="return")
    vehicle = replace(base.observation, holdouts=())
    for tag, plate in (("sparse", sparse), ("dense", protocol.positions)):
        with (base.input_root / plate).open(newline="") as stream:
            count = len(list(csv.DictReader(stream)))
        filled = replace(protocol, plated_cells=count, positions=plate)
        yield tag + "-fresh", replace(base, protocol=filled)
        for name, actions in (("untouched", ()), ("returned", (sham,))):
            yield tag + "-" + name, replace(base, observation=vehicle,
                protocol=replace(filled, wells=(control,), exchanges=actions))
    # A second field just encloses the left member of a repelling pair.
    yield "census", replace(base, observation=vehicle,
        protocol=replace(protocol, positions=census, wells=(control,), volumes_ml=protocol.volumes_ml[:1]))
    yield "empty", replace(base, protocol=replace(protocol, positions=None, plated_cells=0))


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def captures(folder):
    """Hash the actual cell, lineage and field payloads at each saved time, including exact IDs."""
    for path in [folder / "initial.json", *sorted(folder.glob("output*.json"))]:
        snapshot = Snapshot(path)
        digest = hashlib.sha256()
        for block in sorted(folder.glob(path.stem + "_*")):
            digest.update(block.name[len(path.stem):].encode())
            digest.update(block.read_bytes())
        yield snapshot.simulation_time, digest.hexdigest()


def budget(case, directory, event_min):
    """Evaluate both sides of the event independently of the following biological update."""
    receipts = directory / "exchanges.csv"
    commits = {(float(r["time_min"]), r["substrate"]): r for r in rows(receipts)} if receipts.exists() else {}
    counts = {float(r["time_min"]): int(r["live"]) for r in rows(directory / "reconciliation.csv")}
    precision = Snapshot(directory / "native/initial.json").metadata["cells"]["scalar_type"]
    # One FP rounding allowance per transport update, including the reduction at commit.
    tolerance = 1e-5 if precision.startswith("f32") else 1e-11
    for r in rows(directory / "bath.csv"):
        t, field = float(r["time_min"]), r["substrate"]
        record = dict(case=case, time_min=t, side="before" if t == event_min else "sample",
                      substrate=field, precision=precision, live=counts[t])
        record.update({k: float(v) for k, v in r.items() if k.endswith("_fmol")})
        for side in ("sample", "commit"):
            if side == "commit":
                receipt = commits.pop((t, field), None)
                if receipt is None:
                    continue
                record = dict(record, side=side, bath_fmol=float(receipt["committed_fmol"]))
                record["discarded_fmol"] += float(receipt["discarded_fmol"])
                record["added_fmol"] += float(receipt["incoming_fmol"])
            supplied = sum(record[k] for k in ("initial_fmol", "added_fmol", "inserted_fmol"))
            accounted = sum(record[k] for k in ("bath_fmol", "cellular_fmol", "removed_fmol",
                                               "net_clearance_fmol", "discarded_fmol"))
            record["residual_fmol"] = accounted - supplied
            if not math.isclose(accounted, supplied, rel_tol=tolerance, abs_tol=1e-12):
                raise ValueError(f"First material failure {record}")
            yield record
    if commits:
        raise ValueError(f"Unobserved intervention in {case}")


def run(root, *, source, sparse, census, **options):
    root.mkdir(parents=True)
    inputs = root / "plates"
    inputs.mkdir()
    identities, balances, comparisons = [], [], []
    references = {}
    for tag, study in cases(source, sparse, census):
        if study.protocol.positions:
            original = study.input_root / study.protocol.positions
            shutil.copyfile(original, inputs / original.name)
        study.run(root / tag, diagnostic=True, **options)
        for case in study.resolve():
            label = f"{tag}/{case.key}"
            directory = root / label
            event = study.protocol.treatment_min
            evidence = list(budget(label, directory, event))
            balances.extend(evidence)
            signature = dict(captures(directory / "native"))
            conditions = read_input(directory / "model.yaml")
            actions = conditions.pop("medium_schedule", [])
            conditions_hash = hashlib.sha256(canonical(conditions).encode()).hexdigest()
            key = tag.split("-")[0], case.seed, case.volume_ml
            name, reference, control_hash = references.setdefault(key, (label, signature, conditions_hash))
            if control_hash != conditions_hash or reference.keys() != signature.keys():
                raise ValueError(f"Unmatched starting model or clock for {name} and {label}")
            first = next((t for t in signature if reference[t] != signature[t]), None)
            if first is not None and first <= event:
                raise ValueError(f"Different state at {first} min before {label} treatment")
            if tag.endswith("-untouched"):
                references[key] = label, signature, conditions_hash
            if tag.endswith("-returned") and first is not None:
                raise ValueError(f"Returned sample changed a physical payload at {first} min")
            identities.append(dict(case=label, control=name, seed=case.seed, volume_ml=case.volume_ml,
                                   plated=case.plated_cells, plating_sha256=case.plating_sha256,
                                   initial_sha256=signature[0], before_sha256=signature[event],
                                   first_different_frame_min=first, model_sha256=fingerprint(directory / "model.yaml"),
                                   fixed_settings_sha256=conditions_hash, medium_schedule=actions))
            if tag == "census":
                final = rows(directory / "reconciliation.csv")[-1]
                exits = [r for r in rows(directory / "crossings.csv") if r["field"] == "window" and r["event"] == "field_exit"]
                if (int(final["division"]), int(final["death_onset"]), int(final["live"]), len(exits)) != (1, 1, 4, 1):
                    raise ValueError(f"Census disagrees for {label} with {final} and {exits}")
            for r in evidence:
                if r["time_min"] in (event, event + study.observation.interval_min):
                    comparisons.append(r)
    (root / "cases.json").write_text(json.dumps(identities, indent=2) + "\n")
    write_rows(root / "balances.csv", balances)
    write_rows(root / "interventions.csv", comparisons)
    print(f"{len(identities)} wells, {len(balances)} balances, "
          f"max absolute residual {max(abs(r['residual_fmol']) for r in balances):.4g} fmol")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=HERE / "baseline.yaml")
    parser.add_argument("--sparse", default="baseline_sparse.csv")
    parser.add_argument("--census", default="baseline_census.csv")
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--capacity", type=int, default=64)
    args = vars(parser.parse_args())
    run(args.pop("output"), **args)
