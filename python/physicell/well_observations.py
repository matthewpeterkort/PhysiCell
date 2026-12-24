"""Sample a completed simulation on the study clock, retaining events and raw measurements."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from itertools import repeat

import numpy as np

from .assay import _save_cell_readouts
from .lineage import ObservedCohort, WellHistory, read_events, sister_contrasts, transition_rows
from .microscopy import Reporter, maternal_mean, nuclear_coverage, project_nuclei
from .well_material import BathLedger, medium_receipts
from .well_plate import WashLog
from .well_summary import WellSummary
from .withdrawal import WithdrawalTracks


def read_rows(path):
    """Stream records from a saved well table without loading every frame into memory."""
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def write_rows(path, rows, *, columns=None):
    rows = iter(rows)
    first = next(rows, None)
    if first is None and columns is None:
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        names = tuple(columns or first)
        writer = csv.writer(stream)
        writer.writerow(names)
        fallback = csv.DictWriter(stream, fieldnames=names)
        if first is not None:
            fallback.writerow(first)
        for row in rows:
            if tuple(row) == names:
                writer.writerow(row.values())
            else:
                fallback.writerow(row)


def touching_counts(positions, radii, half_heights=None):
    """Reconstruct sphere or upright ellipsoid contacts at the captured positions."""
    positions = np.asarray(positions, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if (positions.shape != (len(radii), 3) or not np.isfinite(positions).all()
            or not np.isfinite(radii).all() or (radii < 0).any()):
        raise ValueError("Contact counts need finite XYZ positions and one radius per cell")
    if not len(radii):
        return np.empty(0, dtype=np.int64)
    width = max(2 * float(radii.max()), np.finfo(float).eps)
    if half_heights is not None:
        half_heights = np.asarray(half_heights, dtype=float)
        if (half_heights.shape != radii.shape or not np.isfinite(half_heights).all()
                or (half_heights < 0).any()):
            raise ValueError("Contact counts need one nonnegative axial half height per cell")
        width = (width, width, max(2 * float(half_heights.max()), np.finfo(float).eps))
    keys = np.floor(positions / width).astype(np.int64)
    bins = defaultdict(list)
    for index, key in enumerate(keys):
        bins[tuple(key)].append(index)
    offsets = tuple((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1))
    counts = np.zeros(len(radii), dtype=np.int64)
    for index, (x, y, z) in enumerate(keys.tolist()):
        neighbors = []
        for dx, dy, dz in offsets:
            neighbors.extend(bins.get((x + dx, y + dy, z + dz), ()))
        delta = positions[neighbors] - positions[index]
        limits = radii[neighbors] + radii[index]
        if half_heights is not None:
            span = half_heights[neighbors] + half_heights[index]
            delta[:, 2] *= np.divide(limits, span, out=np.ones_like(limits), where=span > 0)
        counts[index] = int(np.count_nonzero(np.einsum("ij,ij->i", delta, delta) <= limits * limits)) - 1
    return counts


def _views(frame, plan, present=None):
    yield "well", np.ones(frame.cell_count, dtype=bool) if present is None else present
    if plan.fields:
        pos = frame.cell_column("position") if frame.cell_count else np.empty((0, 3))
        for field in plan.fields:
            yield field.name, field.select(frame, pos, present=present)


def _frame_contacts(frame, present=None):
    try:
        radii = frame.cell_column("mechanical_radius_um")
    except KeyError:
        radii = np.cbrt(frame.cell_column("total_volume") * (3 / (4 * np.pi)))
    try:
        half_heights = frame.cell_column("plate_half_height_um")
    except KeyError:
        half_heights = None
    positions = frame.cell_column("position")
    if present is None:
        return touching_counts(positions, radii, half_heights)
    counts = np.zeros(frame.cell_count, dtype=np.int64)
    counts[present] = touching_counts(positions[present], radii[present],
                                      half_heights[present] if half_heights is not None else None)
    return counts


def projected_density(frame, field, ids, selected, *, pixel_um, radius_um, contacts=None):
    """Project a spherical nucleus at measured scale. Do not infer chemistry from the image."""
    if not selected.any():
        return
    shape = tuple(math.ceil((bounds[1] - bounds[0]) / pixel_um) for bounds in (field.y, field.x))
    xy = (frame.cell_column("position")[selected, :2] - [field.x[0], field.y[0]]) / pixel_um
    radii = np.cbrt(frame.cell_column("nuclear_volume")[selected] * (3 / (4 * np.pi)))
    wet = None
    if "column_fraction" in frame.metadata.get("well_fluid", {}):
        j, i = np.ogrid[:shape[0], :shape[1]]
        wet = frame.well_mask(field.x[0] + i * pixel_um, field.y[0] + j * pixel_um)
    mask, areas = project_nuclei(shape, xy, radii, pixel_um=pixel_um, wet_mask=wet)
    coverage = nuclear_coverage(mask, xy, areas, radius_um=radius_um, pixel_um=pixel_um, wet_mask=wet)
    pressures = frame.cell_column("pressure")[selected]
    if contacts is None:
        contacts = _frame_contacts(frame)
    for i, area, measure, pressure in zip(np.flatnonzero(selected), areas, coverage, pressures, strict=True):
        cell = ids[i]
        yield {"field": field.name, "time_min": frame.simulation_time, "cell_id": int(cell), "area_px": area,
               "coverage": measure if math.isfinite(measure) else None, "pressure": pressure,
               "touching_cells": int(contacts[i])}


def field_addresses(frame, selected):
    """Locate selected cell centers using captured columns and current layer depths."""
    if not selected.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    counts = np.asarray([len(axis) for axis in frame.mesh.coordinates], dtype=np.int64)
    bounds = np.asarray(frame.mesh.bounding_box, dtype=float)
    lower, upper = bounds[:3], bounds[3:]
    spacing = (upper - lower) / counts
    positions = np.asarray(frame.cell_column("position")[selected], dtype=float)
    columns = frame.cell_liquid_columns() if "cell_columns" in frame.metadata.get("well_fluid", {}) else None
    if columns is None:
        ij = np.floor((positions[:, :2] - lower[:2]) / spacing[:2]).astype(np.int64)
        col = np.clip(ij, 0, counts[:2] - 1) @ [1, counts[0]]
        inside = ((positions[:, :2] >= lower[:2]) & (positions[:, :2] <= upper[:2])).all(axis=1)
        if "column_fraction" in frame.metadata.get("well_fluid", {}):
            inside &= frame.well_mask(positions[:, 0], positions[:, 1])
    else:
        # The solver retained exact lateral addresses before rounding x and y for output.
        col = columns[selected].astype(np.int64)
        inside = np.ones(len(col), dtype=bool)
    z = positions[:, 2]
    try:
        height = frame.cell_column("plate_gap_um")[selected]
    except KeyError:
        height = None
    if height is not None and counts[2] == 1:
        z = np.full(len(col), (lower[2] + upper[2]) / 2)
    elif height is not None and "well_fluid" in frame.metadata:
        try:
            height = height + frame.cell_column("plate_half_height_um")[selected]
        except KeyError:
            pass
        if "column_fraction" in frame.metadata["well_fluid"]:
            weights = frame.liquid_columns()
            scale = np.count_nonzero(weights) * weights[col]
            height = np.divide(height, scale, out=np.zeros_like(height), where=scale > 0)
        z = np.minimum(height, upper[2])
    inside &= (z >= lower[2]) & (z <= upper[2])
    layer = np.floor((z - lower[2]) / spacing[2]).astype(np.int64)
    voxels = np.clip(layer, 0, counts[2] - 1) * counts[1] * counts[0] + col
    return voxels, inside


def local_field_readings(frame, field, selected, substrates):
    """Read the native field voxel used at each selected cell position, in mM."""
    if not selected.any():
        return
    voxels, inside = field_addresses(frame, selected)
    units = {item.name: item.units for item in frame.substrates}
    concentration_to_mM = {"mM": 1.0, "uM": 1e-3, "µM": 1e-3, "μM": 1e-3, "nM": 1e-6}
    cells = np.flatnonzero(selected)
    ids = frame.cell_column("ID")
    for name in substrates:
        unit = units.get(name)
        if unit not in concentration_to_mM:
            raise ValueError(f"Local field readout {name!r} needs supported concentration units")
        values = frame.substrate(name)[voxels] * concentration_to_mM[unit]
        for index in np.flatnonzero(inside):
            yield {"time_min": frame.simulation_time, "field": field, "cell_id": int(ids[cells[index]]),
                   "substrate": name, "concentration_mM": float(values[index])}


class _ChannelLog:
    """Write one measured frame at a time, including exact cell IDs."""

    def __init__(self, path, *, include_valid):
        self.path = path
        self.include_valid = include_valid
        self.started = False

    def write(self, ids, time, readings):
        if not len(ids):
            return
        names = tuple(k for k in readings if k != "valid" or self.include_valid)
        with self.path.open("a" if self.started else "x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if not self.started:
                writer.writerow(("cell_id", "time_min", *names))
                self.started = True
            writer.writerows(zip(map(int, ids), repeat(time, len(ids)), *(readings[k] for k in names), strict=True))


def _read_channel(frame, plan):
    channel = plan.reporter
    reporter = Reporter(**channel["calibration"])
    if frame.cell_count:
        signals = [frame.cell_column(channel[name]) for name in ("nuclear", "ring")]
        if (volumes := channel.get("volume_columns")) is not None:
            # fmol divided by cubic microns, then converted to mM.
            for i, name in enumerate(("nuclear", "ring")):
                volume = frame.cell_column(volumes[name])
                signals[i] = np.divide(1000.0 * signals[i], volume,
                                       out=np.full(volume.shape, np.nan), where=volume > 0)
        readings = reporter.measure(*signals)
    else:
        readings = reporter.measure([], [])
    return readings


def _identity(case):
    return {"variant": case.variant, "volume_ml": case.volume_ml, "well": case.well.name,
            "replicate": case.well.replicate, "control": case.well.control, "seed": case.seed,
            **{f"dose_{k}_nM": v for k, v in case.well.doses_nM.items()}}


def _sample_is_requested(plan, elapsed):
    return not plan.sample_times_min or any(math.isclose(elapsed, at, rel_tol=0, abs_tol=1e-7)
                                             for at in plan.sample_times_min)


def _exchange_side(plan, elapsed):
    return next((side for at, side in plan.exchange_sides.items()
                 if math.isclose(float(at), elapsed, rel_tol=0, abs_tol=1e-7)), "pre_exchange")


def _blank_sample(identity, time, elapsed, field, side):
    return {**identity, "time_min": time, "minutes_since_dosing": elapsed, "field": field,
            "available": False, "exchange_side": side, "bath_derived": False,
            "live_cells": None, "dead_present": None, "deaths_detected_present": None,
            "relative_population": None, "visible_nuclei": None, "classified_nuclei": None,
            "invalid_readings": None, "population_count": None, "baseline_count": None,
            "unclassified": None}


def _aggregate_sampled(fields, weights, identity, time, elapsed, phase_denominator, count_denominator):
    rows = [row for row in fields if row.get("available")]
    side = fields[0]["exchange_side"] if fields else "pre_exchange"
    if not rows:
        return _blank_sample(identity, time, elapsed, "sampled", side)
    result = {**identity, "time_min": time, "minutes_since_dosing": elapsed, "field": "sampled",
              "available": True, "exchange_side": side, "bath_derived": False,
              "cells_carried": any(row.get("cells_carried") for row in rows),
              "field_count": len(rows), "count_denominator": count_denominator,
              "phase_denominator": phase_denominator, "phase_source": rows[0]["phase_source"]}
    summed = {}
    for name in ("live_cells", "dead_present", "deaths_detected_present", "visible_nuclei", "classified_nuclei",
                 "invalid_readings", "population_count", "baseline_count", "unclassified"):
        values = [(weights.get(row["field"], 1.0), row.get(name)) for row in rows]
        if all(value is not None for _, value in values):
            summed[name] = sum(w * value for w, value in values)
    result.update(summed)
    result["relative_population"] = (summed["population_count"] / summed["baseline_count"]
                                     if summed.get("baseline_count") else None)
    denominator = {"live_cells": summed.get("live_cells"), "visible_nuclei": summed.get("visible_nuclei"),
                   "classified_nuclei": summed.get("classified_nuclei")}.get(phase_denominator)
    phase_counts = {key: sum(weights.get(row["field"], 1.0) * row.get(key, 0) for row in rows)
                    for key in rows[0] if key.startswith("phase_") and key.endswith("_count")}
    result.update(phase_counts)
    for key, value in phase_counts.items():
        label = key.removeprefix("phase_").removesuffix("_count")
        result[label + "_fraction"] = value / denominator if denominator else None
        result[key.removesuffix("_count") + "_fraction"] = result[label + "_fraction"]
    return result


def _first_frame_baseline(rows, count):
    """Use the first count usable exposure images per field, never pre-dose history."""
    starts = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["time_min"]):
        values = starts[row["field"]]
        if row["minutes_since_dosing"] >= 0 and row["available"] and len(values) < count:
            values.append(row["population_count"])
    for row in rows:
        values = starts[row["field"]]
        baseline = sum(values) / count if len(values) == count else None
        row["baseline_count"] = baseline
        row["relative_population"] = row["population_count"] / baseline if baseline and row["available"] else None
        for key in tuple(row):
            if key.startswith("phase_") and key.endswith("_count"):
                label = key[6:-6]
                row["relative_" + label + "_population"] = row[key] / baseline if baseline else None


def _select_sampled_rows(study, case, plan, predictions, receipts):
    """Keep exact requested frames; preserve gaps as unavailable rows."""
    available = {(round(row["time_min"], 7), row["field"]): row for row in predictions}
    dose = study.protocol.treatment_min
    fields = ["well", *(view.name for view in plan.fields)]
    if not plan.sample_times_min:
        selected = list(predictions)
        times = sorted({row["time_min"] for row in predictions})
        for time in times:
            elapsed = time - dose
            field_rows = [available[round(time, 7), name] for name in fields[1:]
                          if (round(time, 7), name) in available]
            selected.append(_aggregate_sampled(field_rows, plan.field_weights, _identity(case), time, elapsed,
                                               plan.phase_denominator, plan.count_denominator))
        if plan.baseline_frames:
            _first_frame_baseline(selected, plan.baseline_frames)
        return selected

    selected = []
    receipt_times = defaultdict(list)
    for receipt in receipts:
        receipt_times[round(receipt["time_min"], 7)].append(receipt)
    for elapsed in plan.sample_times_min:
        time = dose + elapsed
        side = _exchange_side(plan, elapsed)
        requested = []
        for name in fields:
            row = available.get((round(time, 7), name)) if side == "pre_exchange" else None
            if row is not None:
                row = {**row, "exchange_side": side, "available": True}
            elif side == "post_exchange":
                row = _blank_sample(_identity(case), time, elapsed, name, side)
                matches = receipt_times.get(round(time, 7), ())
                before = available.get((round(time, 7), name))
                if matches and before is not None:
                    if before.get("exchange_side") == "post_exchange":
                        row.update(before)
                    elif plan.carry_exchange_cells:
                        row.update(before, exchange_side=side, cells_carried=True)
                for receipt in matches:
                    volume = receipt.get("after_ml", case.volume_ml)
                    post_fmol = receipt.get("committed_fmol", receipt["retained_fmol"] + receipt["incoming_fmol"])
                    row[receipt["substrate"] + "_nM"] = post_fmol / (1000 * volume)
                row["bath_derived"] = bool(matches)
            else:
                row = _blank_sample(_identity(case), time, elapsed, name, side)
            requested.append(row)
            selected.append(row)
        pooled = _aggregate_sampled(requested[1:], plan.field_weights, _identity(case), time, elapsed,
                                    plan.phase_denominator, plan.count_denominator)
        if side == "post_exchange":
            pooled.update({key: value for key, value in requested[0].items() if key.endswith("_nM")})
            pooled["bath_derived"] = requested[0]["bath_derived"]
        selected.append(pooled)
    if plan.baseline_frames:
        _first_frame_baseline(selected, plan.baseline_frames)
    return selected


def _phase_bins(history, frame, ids, dead, plan, t, channels):
    codes = frame.cell_column("current_phase") if len(ids) else np.empty(0)
    phases = list(plan.phase_codes)
    indices = {code: i for i, code in enumerate(plan.phase_codes.values())}
    if any(int(code) not in indices for code in np.unique(codes[~dead])):
        raise ValueError("Missing live phase mapping")
    history.record_initial_phases(ids, codes, dead, indices)
    if plan.reporter:
        readings = _read_channel(frame, plan)
        channels.write(ids, t, readings)
        ratios = readings["ratio"]
        groups = {}
        if "threshold" in plan.reporter:
            threshold = plan.reporter["threshold"]
            names = plan.reporter["threshold_bins"]
            groups[names["below"]] = readings["valid"] & (ratios < threshold)
            groups[names["at_or_above"]] = readings["valid"] & (ratios >= threshold)
        else:
            for name, bounds in plan.reporter["ranges"].items():
                low, high = bounds
                groups[name] = readings["valid"] & (ratios >= low) & (ratios < high)
        return groups, readings, codes
    native = codes
    if plan.phase_lag_min:
        lagged = [history.current[int(i)].phase_at(t - plan.phase_lag_min) for i in ids]
        codes = np.array([plan.phase_codes[phases[i]] if i is not None else -1 for i in lagged])
    return ({label: np.isin(codes, [plan.phase_codes[name] for name in members])
             for label, members in plan.bins.items()}, None, native)


def observe_well(study, case, directory, frames):
    """Write auditable per-well records. Scoring is a separate, one-way read of predictions."""
    plan = study.observation
    withdrawal = WithdrawalTracks(plan.withdrawal, plan.phase_codes) if plan.withdrawal else None
    initial = frames[0]
    if initial.cell_count != study.protocol.plated_cells:
        raise ValueError("Native seeding differs from the plated count")
    if plan.local_field_substrates:
        units = {item.name: item.units for item in initial.substrates}
        missing = set(plan.local_field_substrates) - units.keys()
        unsupported = {name: units[name] for name in plan.local_field_substrates if name in units
                       and units[name] not in {"mM", "uM", "µM", "μM", "nM"}}
        if missing or unsupported:
            raise ValueError(f"Invalid local-field substrates. Missing {sorted(missing)}, unsupported units {unsupported}")
    history = WellHistory(initial.cell_column("ID") if initial.cell_count else (),
                          initial.cell_column("dead") if initial.cell_count else (), read_events(directory / "native"))
    dt = float(case.model.settings["overall"]["dt_diffusion"])
    identity = _identity(case)
    commits = (medium_receipts(directory / "native" / "medium_events.csv", case.model, initial)
               if study.protocol.track_medium else None)
    bath = BathLedger(study, case, commits=commits)
    wash = (WashLog(directory / "native", study.protocol.plate_washes, history.events, bath.weights)
            if study.protocol.plate_washes else None)
    summary = WellSummary(plan) if plan.summary is not None else None
    baseline = {}
    predictions, reconciliation, material_rows, crossings, density, local_fields = [], [], [], [], [], []
    flux_rows = []
    channels = _ChannelLog(directory / "channels.csv", include_valid=plan.mode == "sampled_fields")
    fields = {field.name: field for field in plan.fields}
    sampled = plan.mode == "sampled_fields"
    age = plan.daughter_followup["age_min"] if plan.daughter_followup else None
    cohorts = {name: ObservedCohort(name, excluded_ids=plan.excluded_ids, followup_age=age)
               for name in fields} if sampled else {}
    cohort_last = {}
    baseline_sum = defaultdict(float)
    baseline_n = defaultdict(int)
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
        if plan.flux_output == "well":
            flux_rows.extend(dict(time_min=t, resident_cells=frame.cell_count, reaction=name, **values)
                             for name, values in frame.flux_totals().items())
        material = bath.sample(frame, t)
        census = wash.sample(t, history, bath) if wash else None
        for compartment, amounts in material.items():
            material_rows.extend({"time_min": t, "compartment": compartment, "quantity": name, "fmol": amount}
                                 for name, amount in amounts.items())
        since_dose = t - study.protocol.treatment_min
        side = _exchange_side(plan, since_dose) if sampled else "pre_exchange"
        present = None
        if census is not None and side == "post_exchange":
            # The native frame precedes withdrawal. Reproject retained cells so
            # discarded nuclei cannot obscure their neighbors in the new image.
            if len(census) != len(ids):
                raise ValueError(f"Post-exchange image at {t:g} min needs positions for same-time insertions")
            if not bath.receipts or not math.isclose(bath.receipts[-1]["time_min"], t, abs_tol=1e-7):
                raise ValueError(f"Missing medium receipt for post-exchange image at {t:g} min")
            present = np.fromiter((census[history.current[int(i)].key]["discarded"] == "0" for i in ids),
                                  dtype=bool, count=len(ids))
        eligible = ~np.isin(ids, plan.excluded_ids) if plan.excluded_ids else np.ones(len(ids), dtype=bool)
        detected = dead.copy()
        if plan.death_lag_min:
            for i in np.flatnonzero(dead):
                detected[i] = history.current[int(ids[i])].death + plan.death_lag_min <= t
        groups, readings, codes = _phase_bins(history, frame, ids, dead, plan, t, channels)
        if summary:
            live = eligible & ~dead
            addresses = field_addresses(frame, live) if plan.summary.substrates else None
            summary.sample(frame, t, live, codes, addresses)
        if withdrawal:
            withdrawal.observe(t, frame, history, ids, dead)
        phase_calls = {}
        if sampled and since_dose >= -1e-7 and _sample_is_requested(plan, since_dose):
            for label, phases in plan.bins.items():
                status = "pre_s" if "G1" in phases else "entered_s" if "S" in phases else label
                for i in np.flatnonzero(eligible & ~dead & groups[label]):
                    phase_calls[int(ids[i])] = status
        if plan.sisters and frame.cell_count and any(
            c["name"] == "inherited_loci" for c in frame.metadata["cells"]["columns"]
        ):
            for cell, count in zip(ids, frame.cell_column("inherited_loci"), strict=True):
                life = history.current[int(cell)]
                if life.start == t and life.parent is not None:
                    newborn_loci[life.key] = float(count)
        pre_counts = {}
        if present is not None:
            if abs(since_dose) < 1e-7 and plan.baseline_rule == "treatment_pre":
                counted = eligible if plan.count_denominator == "visible_nuclei" else eligible & ~dead
                pre_counts = {field: int((mask & counted).sum()) for field, mask in _views(frame, plan)}
            reconciled = history.reconcile(t, ids[present], dead[present], after_exchange=True)
        contacts = _frame_contacts(frame, present) if plan.density and plan.fields and frame.cell_count else None
        for field, selected in _views(frame, plan, present):
            if field != "well":
                if plan.density:
                    for reading in projected_density(frame, fields[field], ids, selected, contacts=contacts, **plan.density):
                        life = history.current[reading["cell_id"]]
                        reading["generation"] = life.generation
                        density.append(reading)
                        if plan.sisters and life.death is None:
                            mother_traces[field, life.key].append((t, reading["coverage"]))
                if plan.local_field_substrates and (field != "well" or not plan.fields):
                    local_fields.extend(local_field_readings(frame, field, selected, plan.local_field_substrates))
                entries, exits, censored = history.field_crossings(field, ids[selected & eligible])
                for event, keys in (("visible", entries), ("field_exit", censored), ("lifetime_end", exits - censored)):
                    crossings.extend({"time_min": t, "field": field, "cell_id": i, "generation": g, "event": event}
                                     for i, g in sorted(keys))
                elapsed = t - study.protocol.treatment_min
                if sampled and elapsed >= -1e-7 and _sample_is_requested(plan, elapsed) and (
                    side == "pre_exchange" or present is not None or
                    (plan.carry_exchange_cells and bath.receipts and bath.receipts[-1]["time_min"] == t)
                ):
                    calls = {int(cell): phase_calls[int(cell)] for cell in ids[selected] if int(cell) in phase_calls}
                    cohorts[field].observe(t, ids[selected], history, detected_deaths=ids[selected & detected],
                                           phase_calls=calls)
                    cohort_last[field] = t
            live = selected & eligible & ~dead
            if summary:
                summary.classify(t, field, live, codes, readings)
            count = int(live.sum())
            if abs(since_dose) < 1e-7:
                baseline[field] = count
            visible_nuclei = int((selected & eligible).sum())
            if plan.reporter:
                in_phase_bin = np.logical_or.reduce(tuple(groups.values())) if groups else np.zeros(len(ids), dtype=bool)
                classified = int((selected & eligible & ~dead & in_phase_bin).sum())
            else:
                classified = count
            invalid = int((selected & eligible & ~readings["valid"]).sum()) if plan.reporter else 0
            count_value = count if plan.count_denominator == "live_cells" else visible_nuclei
            if sampled and abs(since_dose) < 1e-7:
                baseline[field] = pre_counts.get(field, count_value)
            if sampled and plan.baseline_rule == "pre_dose_mean" and t < study.protocol.treatment_min:
                baseline_sum[field] += count_value
                baseline_n[field] += 1
            sampled_baseline = (baseline.get(field) if plan.baseline_rule == "treatment_pre" else
                                baseline_sum[field] / baseline_n[field] if baseline_n[field] else None)
            row = {**identity, "time_min": t, "minutes_since_dosing": since_dose, "field": field,
                   "live_cells": count, "dead_present": int((selected & eligible & dead).sum()),
                   "deaths_detected_present": int((selected & eligible & detected).sum()),
                   "relative_population": count / baseline[field] if baseline.get(field) else None,
                   **bath.samples[t]}
            if sampled:
                phase_denominator = {"live_cells": count, "visible_nuclei": visible_nuclei,
                                     "classified_nuclei": classified}[plan.phase_denominator]
                row.update({"available": True, "exchange_side": side if present is not None else "pre_exchange",
                            "bath_derived": False,
                            "cells_carried": False,
                            "visible_nuclei": visible_nuclei, "classified_nuclei": classified,
                            "invalid_readings": invalid, "count_denominator": plan.count_denominator,
                            "phase_denominator": plan.phase_denominator, "population_count": count_value,
                            "baseline_count": sampled_baseline,
                            "relative_population": (count_value / sampled_baseline
                                                    if sampled_baseline is not None and sampled_baseline else None),
                            "phase_source": "reporter" if plan.reporter else "phase_proxy",
                            "field_weight": plan.field_weights.get(field, 1.0) if field != "well" else 1.0})
            assigned = 0
            for name, mask in groups.items():
                n = int((live & mask).sum())
                assigned += n
                denominator = phase_denominator if sampled else count
                row[name + "_fraction"] = n / denominator if denominator else None
                row["relative_" + name + "_population"] = n / baseline[field] if baseline.get(field) else None
                if sampled:
                    row["phase_" + name + "_count"] = n
                    row["phase_" + name + "_fraction"] = n / denominator if denominator else None
            row["unclassified"] = count - assigned
            for key in ("insertion", "division", "death_onset", "live_removal", "corpse_removal"):
                row[key] = reconciled[key] if field == "well" else None
            predictions.append(row)
    if wash:
        write_rows(directory / "wash_census.csv", wash.finish())
    if history.cursor != len(history.events):
        raise ValueError("Unmatched events beyond final frame")
    if withdrawal:
        write_rows(directory / "withdrawal.csv", withdrawal.rows(history.tracks))
    if plan.transition_readouts:
        write_rows(directory / "transitions.csv", transition_rows(
            history.tracks, frames, dt=dt, phase_names=list(plan.phase_codes),
            columns=plan.transition_readouts, identity=identity))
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
    if sampled:
        for field, cohort in cohorts.items():
            rows = cohort.finish(cohort_last.get(field, t))
            write_rows(directory / f"observed_lifetimes_{field}.csv", rows,
                       columns=["field", "cell_id", "generation", "parent_id", "parent_generation", "founder",
                                "start_min", "last_visible_min", "end_min", "end_reason", "excluded_reason",
                                "death_onset_min", "visible_death_min", "corpse_removal_min",
                                "last_g1_min", "first_s_bin_min"])
        if plan.daughter_followup:
            cutoff = study.protocol.treatment_min + plan.daughter_followup["latest_birth_min"]
            write_rows(directory / "observed_first_daughters.csv",
                       (row for cohort in cohorts.values() for row in cohort.first_daughters(cutoff)),
                       columns=["field", "cell_id", "generation", "mother_id", "mother_generation",
                                "birth_min", "age_min", "status"])
        predictions = _select_sampled_rows(study, case, plan, predictions, bath.receipts)
    for name, rows in (("reconciliation", reconciliation), ("material", material_rows), ("bath", bath.ledger),
                       ("gas_transfer", bath.gas_receipts), ("exchanges", bath.receipts), ("crossings", crossings),
                       ("density", density)):
        write_rows(directory / f"{name}.csv", rows)
    if plan.local_field_substrates:
        write_rows(directory / "local_fields.csv", local_fields,
                   columns=("time_min", "field", "cell_id", "substrate", "concentration_mM"))
    if summary:
        write_rows(directory / "native_phases.csv", summary.classification)
        write_rows(directory / "population.csv", summary.cells)
        write_rows(directory / "exposure.csv", summary.exposure)
    if flux_rows:
        write_rows(directory / "resident_fluxes.csv", flux_rows)
    write_rows(directory / "protein_material.csv", bath.protein_ledger)
    return predictions
