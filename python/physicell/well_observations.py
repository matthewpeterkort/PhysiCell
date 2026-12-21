"""Sample a completed simulation on the study clock, retaining events and raw measurements."""

from __future__ import annotations

import csv
import math
from collections import defaultdict

import numpy as np

from .assay import _save_cell_readouts
from .lineage import WellHistory, read_events, sister_contrasts
from .microscopy import Reporter, maternal_mean, nuclear_coverage, project_nuclei
from .well_material import BathLedger


def write_rows(path, rows, *, columns=None):
    rows = iter(rows)
    first = next(rows, None)
    if first is None and columns is None:
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(first))
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
        writer.writerows(rows)


def _views(frame, plan):
    yield "well", np.ones(frame.cell_count, dtype=bool)
    if plan.fields:
        pos = frame.cell_column("position") if frame.cell_count else np.empty((0, 3))
        for field in plan.fields:
            yield field.name, ((field.x[0] <= pos[:, 0]) & (pos[:, 0] < field.x[1])
                               & (field.y[0] <= pos[:, 1]) & (pos[:, 1] < field.y[1]))


def projected_density(frame, field, ids, selected, *, pixel_um, radius_um):
    """Project a spherical nucleus at measured scale. Do not infer chemistry from the image."""
    if not selected.any():
        return
    shape = tuple(math.ceil((bounds[1] - bounds[0]) / pixel_um) for bounds in (field.y, field.x))
    xy = (frame.cell_column("position")[selected, :2] - [field.x[0], field.y[0]]) / pixel_um
    radii = np.cbrt(frame.cell_column("nuclear_volume")[selected] * (3 / (4 * np.pi)))
    mask, areas = project_nuclei(shape, xy, radii, pixel_um=pixel_um)
    coverage = nuclear_coverage(mask, xy, areas, radius_um=radius_um, pixel_um=pixel_um)
    pressures = frame.cell_column("pressure")[selected]
    # Test sphere contact in the original coordinates, including neighbors outside the image.
    positions = frame.cell_column("position")
    cell_radii = np.cbrt(frame.cell_column("total_volume") * (3 / (4 * np.pi)))
    for i, area, measure, pressure in zip(np.flatnonzero(selected), areas, coverage, pressures, strict=True):
        cell = ids[i]
        delta = positions - positions[i]
        contact = np.einsum("ij,ij->i", delta, delta) <= (cell_radii + cell_radii[i]) ** 2
        yield {"field": field.name, "time_min": frame.simulation_time, "cell_id": int(cell), "area_px": area,
               "coverage": measure if math.isfinite(measure) else None, "pressure": pressure,
               "touching_cells": int(contact.sum()) - 1}


def _read_channel(frame, plan, ids, time, rows):
    channel = plan.reporter
    reporter = Reporter(**channel["calibration"])
    if frame.cell_count:
        readings = reporter.measure(frame.cell_column(channel["nuclear"]), frame.cell_column(channel["ring"]))
    else:
        readings = reporter.measure([], [])
    for index, cell in enumerate(ids):
        rows.append({"cell_id": int(cell), "time_min": time, **{k: v[index] for k, v in readings.items()}})
    return readings["ratio"]


def _identity(case):
    return {"variant": case.variant, "volume_ml": case.volume_ml, "well": case.well.name,
            "replicate": case.well.replicate, "control": case.well.control, "seed": case.seed,
            **{f"dose_{k}_nM": v for k, v in case.well.doses_nM.items()}}


def _phase_bins(history, frame, ids, dead, plan, t, channels):
    codes = frame.cell_column("current_phase") if len(ids) else np.empty(0)
    phases = list(plan.phase_codes)
    indices = {code: i for i, code in enumerate(plan.phase_codes.values())}
    if any(int(code) not in indices for code in np.unique(codes[~dead])):
        raise ValueError("Missing live phase mapping")
    for cell, code, is_dead in zip(ids, codes, dead, strict=True):
        life = history.current[int(cell)]
        if not is_dead and not life.phases:
            life.phases.append((life.start, indices[int(code)]))
    if plan.reporter:
        ratios = _read_channel(frame, plan, ids, t, channels)
        groups = {}
        for name, bounds in plan.reporter["ranges"].items():
            low, high = bounds
            groups[name] = np.isfinite(ratios) & (ratios >= low) & (ratios < high)
        return groups
    if plan.phase_lag_min:
        lagged = [history.current[int(i)].phase_at(t - plan.phase_lag_min) for i in ids]
        codes = np.array([plan.phase_codes[phases[i]] if i is not None else -1 for i in lagged])
    return {label: np.isin(codes, [plan.phase_codes[name] for name in members]) for label, members in plan.bins.items()}


def observe_well(study, case, directory, frames):
    """Write auditable per-well records. Scoring is a separate, one-way read of predictions."""
    plan = study.observation
    initial = frames[0]
    if initial.cell_count != study.protocol.plated_cells:
        raise ValueError("Native seeding differs from the plated count")
    history = WellHistory(initial.cell_column("ID") if initial.cell_count else (),
                          initial.cell_column("dead") if initial.cell_count else (), read_events(directory / "native"))
    dt = float(case.model.settings["overall"]["dt_diffusion"])
    identity = _identity(case)
    bath = BathLedger(study, case)
    baseline = {}
    predictions, reconciliation, material_rows, crossings, channels, density = [], [], [], [], [], []
    fields = {field.name: field for field in plan.fields}
    mother_traces = defaultdict(list)
    newborn_loci = {}
    if plan.cell_readouts:
        _save_cell_readouts(directory / "cell_readouts.csv", frames, next(iter(case.well.doses_nM.values())),
                            case.seed, plan.cell_readouts)
    for step, frame in frames.items():
        t = step * dt
        ids = frame.cell_column("ID") if frame.cell_count else np.empty(0, dtype=np.uint64)
        dead = frame.cell_column("dead").astype(bool) if frame.cell_count else np.empty(0, dtype=bool)
        reconciled = history.reconcile(t, ids, dead)
        reconciliation.append(reconciled)
        material = bath.sample(frame, t)
        for compartment, amounts in material.items():
            material_rows.extend({"time_min": t, "compartment": compartment, "quantity": name, "fmol": amount}
                                 for name, amount in amounts.items())
        since_dose = t - study.protocol.treatment_min
        eligible = ~np.isin(ids, plan.excluded_ids) if plan.excluded_ids else np.ones(len(ids), dtype=bool)
        detected = dead.copy()
        if plan.death_lag_min:
            for i in np.flatnonzero(dead):
                detected[i] = history.current[int(ids[i])].death + plan.death_lag_min <= t
        groups = _phase_bins(history, frame, ids, dead, plan, t, channels)
        if plan.sisters and frame.cell_count and any(
            c["name"] == "inherited_loci" for c in frame.metadata["cells"]["columns"]
        ):
            for cell, count in zip(ids, frame.cell_column("inherited_loci"), strict=True):
                life = history.current[int(cell)]
                if life.start == t and life.parent is not None:
                    newborn_loci[life.key] = float(count)
        for field, selected in _views(frame, plan):
            if field != "well":
                if plan.density:
                    for reading in projected_density(frame, fields[field], ids, selected, **plan.density):
                        life = history.current[reading["cell_id"]]
                        reading["generation"] = life.generation
                        density.append(reading)
                        if plan.sisters and life.death is None:
                            mother_traces[field, life.key].append((t, reading["coverage"]))
                entries, exits, censored = history.field_crossings(field, ids[selected & eligible])
                for event, keys in (("visible", entries), ("field_exit", censored), ("lifetime_end", exits - censored)):
                    crossings.extend({"time_min": t, "field": field, "cell_id": i, "generation": g, "event": event}
                                     for i, g in sorted(keys))
            live = selected & eligible & ~dead
            count = int(live.sum())
            if abs(since_dose) < 1e-7:
                baseline[field] = count
            row = {**identity, "time_min": t, "minutes_since_dosing": since_dose, "field": field,
                   "live_cells": count, "dead_present": int((selected & eligible & dead).sum()),
                   "deaths_detected_present": int((selected & eligible & detected).sum()),
                   "relative_population": count / baseline[field] if baseline.get(field) else None,
                   **bath.samples[t]}
            assigned = 0
            for name, mask in groups.items():
                n = int((live & mask).sum())
                assigned += n
                row[name + "_fraction"] = n / count if count else None
                row["relative_" + name + "_population"] = n / baseline[field] if baseline.get(field) else None
            row["unclassified"] = count - assigned
            for key in ("insertion", "division", "death_onset", "live_removal", "corpse_removal"):
                row[key] = reconciled[key] if field == "well" else None
            predictions.append(row)
    if history.cursor != len(history.events):
        raise ValueError("Unmatched events beyond final frame")
    synthesis = list(plan.phase_codes).index("S")
    write_rows(directory / "lifetimes.csv", (life.outcome(study.protocol.end_min, synthesis_phase=synthesis)
                                            for life in history.tracks))
    if plan.daughter_followup:
        followup = plan.daughter_followup
        at = study.protocol.treatment_min
        write_rows(directory / "first_daughters.csv", history.first_daughters(
            anchor=at, latest_birth=at + followup["latest_birth_min"], age=followup["age_min"],
            synthesis_phase=synthesis), columns=["cell_id", "generation", "mother_id", "mother_generation",
                                                 "birth_min", "age_min", "status"])
    if plan.sisters:
        candidates = []
        for (field, mother), readings in mother_traces.items():
            times, coverages = zip(*readings, strict=True)
            traces = (times, coverages)
            mother_traces[field, mother] = traces
        for life in history.tracks:
            if life.parent is None:
                continue
            for field in fields:
                trace = mother_traces.get((field, life.parent))
                if not trace or (field, life.key) not in mother_traces:
                    continue
                coverage = maternal_mean(*trace, division=life.start, interval=plan.interval_min,
                                         window=plan.sisters["window_min"])
                candidates.append({**life.outcome(study.protocol.end_min, synthesis_phase=synthesis),
                                   "well": case.well.name, "field": field, "maternal_coverage": coverage,
                                   "inherited_loci": newborn_loci.get(life.key)})
        write_rows(directory / "daughters.csv", candidates)
        matching = {key: plan.sisters[key] for key in ("birth_bin_min", "density_bin", "age_min")}
        write_rows(directory / "sisters.csv", (dict(row, field=field) for field in fields
                   for row in sister_contrasts((c for c in candidates if c["field"] == field), **matching)))
    for name, rows in (("reconciliation", reconciliation), ("material", material_rows), ("bath", bath.ledger),
                       ("exchanges", bath.receipts), ("crossings", crossings), ("channels", channels), ("density", density)):
        write_rows(directory / f"{name}.csv", rows)
    return predictions
