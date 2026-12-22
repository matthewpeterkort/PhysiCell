"""Compare a phase-duration-only PhysiCell model with published AU565 time series."""

import argparse
import csv
import json
import math
import random
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import yaml
from physicell import Snapshot

if __package__:
    from .au565_observations import DRUGS, observations
else:
    from au565_observations import DRUGS, observations

SHEET = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SNAPSHOT_MIN = 360
SEED = 17
# The control timing model in Gross et al., Fig. 2A. This is a published
# distributional assumption. It supplies no drug response or checkpoint rules.
STAGES = (8, 20)


def measured_phases(workbook, dose, drug="Gemcitabine"):
    """Read paired positive G1 and S/G2 durations from the authors' worksheet."""
    treated = {("Gemcitabine", 5): "GEM5", ("Gemcitabine", 10): "GEM10",
               ("Lapatinib", 25): "LAP25", ("Lapatinib", 50): "LAP50",
               ("Paclitaxel", 2): "TAX2", ("Paclitaxel", 3): "TAX3"}
    sheet_name = "CONTROL" if dose == 0 else treated.get((drug, dose))
    if not sheet_name:
        raise ValueError(f"No phase-duration sheet for {drug} at {dose:g} nM")
    with zipfile.ZipFile(workbook) as archive:
        sheets = ET.fromstring(archive.read("xl/workbook.xml")).findall("s:sheets/s:sheet", SHEET)
        index = next(i for i, sheet in enumerate(sheets, start=1) if sheet.get("name") == sheet_name)
        worksheet = ET.fromstring(archive.read(f"xl/worksheets/sheet{index}.xml"))
    durations = []
    for row in worksheet.findall("s:sheetData/s:row", SHEET)[1:]:
        cells = {
            cell.attrib["r"].rstrip("0123456789"): float(value)
            for cell in row
            if cell.get("t") in (None, "n") and (value := cell.findtext("s:v", namespaces=SHEET)) is not None
        }
        if all(cells.get(key, 0) > 0 for key in "ABC") and math.isclose(cells["A"] + cells["B"], cells["C"]):
            durations.append((cells["A"] * 60, cells["B"] * 60))
    if not durations:
        raise ValueError("No complete positive paired phase durations")
    return durations


def run_phase_model(folder, executable, initial_phases, g1_min, sg2_min, horizon, timestep, edge_margin,
                    *, clock, seed, phase_age):
    # One engine update accounts for the G2/M bookkeeping transition in this reporter-level model.
    phase_minutes = (g1_min, sg2_min - timestep, timestep)
    durations = [{"index": i, "fixed_duration": i == 2 or clock == "fixed", "value": duration}
                 for i, duration in enumerate(phase_minutes)]
    if clock == "erlang":
        for i, stages in enumerate(STAGES):
            durations[i]["erlang_stages"] = stages
    # 353047 has 1.9 cm² growth area; this whole-well population check uses an equal-area square.
    side = math.sqrt(1.9e8)
    spacing = side / 28
    rng = random.Random(seed)
    positions = folder / "cells.csv"
    with positions.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z", "type", "phase_index", "phase_elapsed"))
        for phase in initial_phases:
            age = rng.uniform(0, g1_min if phase == 0 else sg2_min)
            if phase_age == "zero":
                age = 0
            if phase == 1 and age >= phase_minutes[1]:
                phase = 2
                age -= phase_minutes[1]
            writer.writerow((rng.uniform(-side / 2 + edge_margin, side / 2 - edge_margin), rng.uniform(-side / 2 + edge_margin, side / 2 - edge_margin), 0,
                             "AU565", phase, age))
    settings = {
        "domain": {"x_min": -side / 2, "x_max": side / 2, "y_min": -side / 2, "y_max": side / 2,
                   "z_min": -250, "z_max": 250, "dx": spacing, "dy": spacing, "dz": 500, "use_2D": True},
        "overall": {"max_time": horizon - timestep / 2, "time_units": "min", "space_units": "micron",
                    "dt_diffusion": timestep, "dt_mechanics": horizon + timestep, "dt_phenotype": timestep},
        "options": {"random_seed": seed, "disable_automated_spring_adhesions": True},
        "track_lineage": True,
        "save": {"full_data": {"enable": True, "interval": SNAPSHOT_MIN}},
        "microenvironment_setup": {"substrates": [{"name": "vehicle_marker", "units": "mM",
            "initial_condition": 0, "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0}}]},
        "cell_definitions": [{"name": "AU565", "ID": 0, "phenotype": {
            "cycle": {"code": 2, "phase_durations": durations},
            "death": [{"code": code, "death_rate": 0} for code in (100, 101)],
            "mechanics": {"cell_cell_adhesion_strength": 0, "cell_cell_repulsion_strength": 0},
        }}],
        "initial_conditions": {"cell_positions": {"enabled": True, "type": "csv",
            "folder": str(folder), "filename": positions.name}},
        "user_parameters": {"number_of_cells": {"type": "int", "value": 0}},
    }
    path = folder / "model.yaml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    run = folder / "native"
    with (folder / "native.log").open("x") as log:
        subprocess.run([str(executable.resolve(strict=True)), str(path), "--run-dir", str(run),
                        "--snapshot-format", "compact", "--capacity", str(len(initial_phases) * 10)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return run


def phase_history(run, horizon):
    """Reconstruct the two reporter bins from events in this division-only model."""
    initial = Snapshot(run / "initial.json")
    start_count = initial.cell_count
    initial_sg2 = int(np.count_nonzero(initial.cell_column("current_phase") != 4))
    population = Counter({0: start_count})
    sg2 = Counter({0: initial_sg2})
    # Both the parent's retained ID and the new ID start G1 at division.
    births = {}
    with (run / "lineage.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["event"] != "division":
                raise ValueError("Unexpected loss in the phase-only model")
            time = int(row["time"])
            births[time, int(row["cell_id"])] = int(row["daughter_id"])
            population[time] += 1
    starts = {}
    exits = defaultdict(Counter)
    with (run / "cell_fate.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["event"] != "phase_change":
                raise ValueError("Unexpected death in the phase-only model")
            time, cell, phase = (int(row[key]) for key in ("time", "cell_id", "phase_index"))
            if phase == 2:  # The reporter groups S with G2/M.
                continue
            group = "g1" if phase == 1 else "sg2"
            if cell not in starts:
                group = "initial_" + group
            entry = starts.get(cell, 0)
            # Use only entries with a full day of potential follow-up. Include
            # slow cells still in the phase at 24 h in the denominator.
            if entry <= horizon - 1440:
                exits[group][time - entry] += 1
            starts[cell] = time
            if phase == 0:
                starts[births.pop((time, cell))] = time
            sg2[time] += 1 if phase == 1 else -1
    if births:
        raise ValueError("Missing return to G1 at a recorded division")
    for cell, phase in zip(initial.cell_column("ID"), initial.cell_column("current_phase"), strict=True):
        if cell not in starts:
            exits["initial_g1" if phase == 4 else "initial_sg2"][horizon + 1] += 1
    final = Snapshot(run / "final.json")
    for cell, phase in zip(final.cell_column("ID"), final.cell_column("current_phase"), strict=True):
        if cell in starts and starts[cell] <= horizon - 1440:
            exits["g1" if phase == 4 else "sg2"][horizon + 1] += 1
    with (run.parent / "phase_exits.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "age_hours", "entered", "advanced", "fraction"))
        for group, ages in sorted(exits.items()):
            for hour in (6, 12, 18, 24):
                advanced = sum(count for age, count in ages.items() if age <= hour * 60)
                writer.writerow((group, hour, ages.total(), advanced, advanced / ages.total()))
    return population, sg2


def compare_population(run, measured, output):
    horizon = int(Snapshot(run / "final.json").simulation_time)
    population, sg2 = phase_history(run, horizon)
    paths = [run / "initial.json", *sorted(run.glob("output*.json")), run / "final.json"]
    snapshots = {frame.simulation_time: frame for frame in map(Snapshot, paths)}
    count = in_sg2 = 0
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("minutes_since_dosing", "simulated_live_count", "simulated_population",
                         "simulated_sg2_fraction", "observed_population_mean", "observed_population_min",
                         "observed_population_max", "observed_sg2_mean", "observed_sg2_min",
                         "observed_sg2_max", "observed_replicates"))
        for time in sorted(set(population) | set(sg2) | set(measured) | set(snapshots)):
            count += population[time]
            in_sg2 += sg2[time]
            if time in snapshots:
                frame = snapshots[time]
                phases = frame.cell_column("current_phase")
                if (len(phases) != count or np.count_nonzero(phases != 4) != in_sg2
                        or not np.isin(phases, [4, 10, 11]).all() or frame.cell_column("dead").any()):
                    raise ValueError(f"Event and snapshot populations differ at {time:g} minutes")
            if time not in measured or time > horizon:
                continue
            observed, fractions = zip(*measured[time])
            writer.writerow((time, count, count / population[0], in_sg2 / count, mean(observed), min(observed),
                             max(observed), mean(fractions), min(fractions), max(fractions), len(observed)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Authors' AU565_round1 table directory")
    parser.add_argument("workbook", type=Path, help="Authors' CCDurations.xlsx")
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--cells", type=int, default=25_000)
    parser.add_argument("--drug", choices=DRUGS, default="Gemcitabine")
    parser.add_argument("--phase-only-dose", type=int, default=0,
                        help="Compare to that dose using measured phase timings alone")
    parser.add_argument("--timestep-minutes", type=int, choices=(15, 30), default=30)
    parser.add_argument("--edge-margin-microns", type=float, default=80.0)
    parser.add_argument("--clock", choices=("fixed", "stochastic", "erlang"), default="fixed")
    parser.add_argument("--phase-age", choices=("uniform", "zero"), default="uniform",
                        help="Use zero for the slowest initial exits under a constant-rate Erlang clock")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.cells < 1:
        parser.error("--cells must be positive")
    if not 0 <= args.edge_margin_microns < math.sqrt(1.9e8) / 2:
        parser.error("The edge margin must be nonnegative and smaller than half the well width")

    measured = defaultdict(list)
    for _, dose, time, relative, sg2, *_ in observations(args.source, args.drug):
        if dose == args.phase_only_dose and relative is not None and sg2 is not None:
            measured[time].append((relative, sg2))
    pairs = measured_phases(args.workbook, args.phase_only_dose, args.drug)
    g1_min, sg2_min = map(mean, zip(*pairs))
    start_sg2 = mean(pair[1] for pair in measured[0])
    horizon = int(max(time for time, values in measured.items() if len(values) == len(measured[0])))
    folder = args.output.resolve()
    folder.mkdir(parents=True)
    timestep = args.timestep_minutes
    n_sg2 = round(start_sg2 * args.cells)
    initial_phases = [1] * n_sg2 + [0] * (args.cells - n_sg2)
    metadata = {"arm": args.drug, "comparison_dose_nM": args.phase_only_dose,
                "starting_count_assumption": args.cells, "starting_sg2_fraction": start_sg2,
                "complete_phase_pairs": len(pairs), "g1_min": g1_min, "sg2_min": sg2_min,
                "clock": args.clock, "erlang_stages": STAGES if args.clock == "erlang" else None,
                "horizon_min": horizon, "timestep_min": timestep, "edge_margin_microns": args.edge_margin_microns,
                "seed": args.seed, "phase_age": args.phase_age}
    (folder / "inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")
    run = run_phase_model(folder, args.executable, initial_phases, g1_min, sg2_min, horizon, timestep,
                          args.edge_margin_microns, clock=args.clock, seed=args.seed, phase_age=args.phase_age)
    comparison = folder / "population_comparison.csv"
    compare_population(run, measured, comparison)
    print(comparison)


if __name__ == "__main__":
    main()
