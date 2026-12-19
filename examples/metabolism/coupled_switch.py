"""Coupled oxygen-switch metabolism scenario and independent Python reference.

Two cells share one voxel with the following processes enabled.
saturable glucose/oxygen/glutamine uptake, glucose->lactate glycolysis with
oxygen-memory factors, glutamine->glutamate conversion, and hypoxia memory.
The voxel volume is 20,000 um^3 (0.02 nL). Concentrations are in mM.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from physicell import Snapshot

ROOT = Path(__file__).resolve().parents[2]

EXAMPLES = Path(__file__).resolve().parent
BASE = EXAMPLES / "model.yaml"
CELLS = EXAMPLES / "coupled_cells.csv"
DEFAULT_OUTPUT = ROOT / "output/tumor-biology/coupled-switch"
FREEZE = EXAMPLES / "coupled_switch_freeze.json"

DT = 0.25
MAX_TIME = 1.75
FINAL_TIME = 2.0
SWITCH_TIME = 1.0
VOLUME_UM3 = 20_000.0
CELL_COUNT = 2
INITIAL = {"glucose": 0.5, "oxygen": 0.02, "lactate": 0.0, "glutamine": 2.0, "glutamate": 0.0}
LOW_OXYGEN = 0.02
HIGH_OXYGEN = 0.2
GLUCOSE_MAX = 4.272
GLUCOSE_KM = 0.092
OXYGEN_MAX = 3.81
OXYGEN_KM = 0.00133
OXYGEN_HYPOXIC_FACTOR = 0.5
GLUTAMINE_MAX = 2.56
GLUTAMINE_KM = 2.0
LACTATE_PER_GLUCOSE = 1.6499
HYPOXIC_GLUCOSE_FACTOR = 752.4 / 302.2
HYPOXIC_LACTATE_PER_GLUCOSE = 1416.0 / 752.4
GLUTAMATE_YIELD = 0.0418 / 0.255
HYPOXIA_THRESHOLD = 0.05
INDUCTION_TIME = 1.0
RECOVERY_TIME = 2.0
MEMBRANE_KIN = 83.4
MEMBRANE_KOUT = 83.4
MEMBRANE_INITIAL = 0.0
MEMBRANE_CELL_VOLUME_UM3 = 2494.0

PROVENANCE = {
    "glucose": "Examples model / Mao 2018 HCT116 monolayer parameters: max 4.272 fmol/cell/min, Km 0.092 mM; calibrated example value, not a new fit.",
    "oxygen": "Examples model / Mao 2018 HCT116: max 3.81 fmol/cell/min, Km 0.00133 mM; hypoxic factor 0.5 is an explicit relative transfer from Fan 2013 citing Frezza 2011 HCT116 hypoxia OCR ~50%.",
    "glutamine": "Hao 2016 HCT116 WT 2 mM [U-13C5]Gln consumption 76.8 fmol/cell/h = 1.28 fmol/cell/min; scenario explicitly assumes Km=2 mM to derive max=2.56 fmol/cell/min (illustrative transfer, not calibrated).",
    "glycolysis": "Frozen Grassian HCT116 21% O2 yield 498.6/302.2 = 1.6499 lactate/glucose; 2% vs 21% glucose factor 752.4/302.2 and hypoxic yield 1416/752.4 = 1.8820.",
    "conversion": "Gaglio 2020 HCT116 control glutamate export / glutamine uptake = 0.0418/0.255 = 0.16392; same yield normoxia/hypoxia (no oxygen dependence asserted).",
    "adaptation": "Existing examples/tests illustrative HCT116 oxygen memory: threshold 0.05 mM, induction 1 min, recovery 2 min; not fitted in this coupled case.",
    "membrane": "Mao et al. 2018 S1 Eq. S8 reversible membrane exchange U=(kin*C_ex-kout*C_in)*V^(2/3). kin=kout=83.4 micron/min is the Eq. S8 equivalent of examples/metabolism/membrane.py symmetric conductance 7.8493 1/min at V=1200 um^3; coupled cells use default V=2494 um^3 and initial intracellular concentration 0 mM. This is an illustrative mechanism comparison, not a refit or validation.",
    "assay": "Assay events use the well-mixed concentration bookkeeping in examples/metabolism/assay_volume.py: at 1.25 min replace 50% glucose with 0.5 mM fresh medium, and at 1.5 min evaporate 20% of lactate-containing medium (concentrate remaining solute). Explicit illustrative assay events, not fitted protocol parameters.",
    "geometry": "One 20,000 um^3 voxel with two HCT116 cells in examples/metabolism/coupled_cells.csv; open Dirichlet oxygen boundary switches 0.02->0.2 mM at 1.0 min; glucose/glutamine/lactate/glutamate closed.",
}


def build_settings(case: str = "full") -> dict:
    if case not in {"full", "no_conversion", "no_glycolysis", "no_memory", "membrane", "membrane_assay"}:
        raise ValueError(f"unknown case {case!r}")
    settings = copy.deepcopy(yaml.safe_load(BASE.read_text(encoding="utf-8")))
    settings["domain"].update(x_min=-10, x_max=10, y_min=-10, y_max=10,
                              z_min=-25, z_max=25, dx=20, dy=20, dz=50, use_2D=True)
    settings["overall"].update(max_time=MAX_TIME, time_units="min", space_units="micron",
                               dt_diffusion=DT, dt_phenotype=DT, dt_mechanics=DT)
    settings["options"] = {"random_seed": 17, "disable_automated_spring_adhesions": True,
                           "track_internalized_substrates_in_each_agent": True}
    settings["save"] = {"folder": "output/metabolism/coupled-switch",
                        "full_data": {"interval": DT, "enable": True}}
    settings["initial_conditions"] = {"cell_positions": {
        "enabled": True, "type": "csv", "folder": "", "filename": "coupled_cells.csv"}}
    settings["user_parameters"]["number_of_cells"]["value"] = 0
    settings["boundary_schedule"] = [{"time": SWITCH_TIME, "substrate": "oxygen",
                                       "concentration": HIGH_OXYGEN, "face": "all"}]
    protocol = {"diffusion_coefficient": 0, "decay_rate": 0}
    settings["microenvironment_setup"]["substrates"] = [
        {"name": "glucose", "units": "mM", "initial_condition": INITIAL["glucose"], "physical_parameter_set": protocol},
        {"name": "oxygen", "units": "mM", "initial_condition": INITIAL["oxygen"], "physical_parameter_set": protocol,
         "Dirichlet_boundary_condition": {"enabled": True, "value": LOW_OXYGEN}},
        {"name": "lactate", "units": "mM", "initial_condition": INITIAL["lactate"], "physical_parameter_set": protocol},
        {"name": "glutamine", "units": "mM", "initial_condition": INITIAL["glutamine"], "physical_parameter_set": protocol},
        {"name": "glutamate", "units": "mM", "initial_condition": INITIAL["glutamate"], "physical_parameter_set": protocol},
    ]
    settings["microenvironment_setup"]["options"] = {"track_internalized_substrates_in_each_agent": True}
    cell = settings["cell_definitions"][0]
    cell["name"] = "HCT116"
    cell["ID"] = 0
    cell["phenotype"] = {
        "cycle": {"code": 5, "phase_transition_rates": [
            {"start_index": 0, "end_index": 0, "fixed_duration": False, "value": 0}]},
        "death": [{"code": 100, "name": "apoptosis", "death_rate": 0},
                  {"code": 101, "name": "necrosis", "death_rate": 0}],
        "motility": {"options": {"enabled": False}},
        "mechanics": {"cell_cell_repulsion_strength": 0, "cell_cell_adhesion_strength": 0},
    }
    uptake = [
        {"substrate": "glucose", "max_rate": GLUCOSE_MAX, "half_saturation": GLUCOSE_KM},
        {"substrate": "oxygen", "max_rate": OXYGEN_MAX, "half_saturation": OXYGEN_KM},
        {"substrate": "glutamine", "max_rate": GLUTAMINE_MAX, "half_saturation": GLUTAMINE_KM},
    ]
    metabolism: dict = {"uptake": uptake}
    memory = case != "no_memory"
    if memory:
        uptake[1]["hypoxic_uptake_factor"] = OXYGEN_HYPOXIC_FACTOR
        cell["phenotype"]["adaptation"] = {"oxygen": "oxygen", "threshold": HYPOXIA_THRESHOLD,
                                           "induction_time": INDUCTION_TIME, "recovery_time": RECOVERY_TIME, "initial": 0}
    glycolysis = case != "no_glycolysis"
    if glycolysis:
        pathway = {"lactate_per_glucose": LACTATE_PER_GLUCOSE}
        if memory:
            pathway.update(hypoxic_uptake_factor=HYPOXIC_GLUCOSE_FACTOR,
                           hypoxic_lactate_per_glucose=HYPOXIC_LACTATE_PER_GLUCOSE)
        metabolism["glycolysis"] = pathway
    elif memory:
        uptake[0]["hypoxic_uptake_factor"] = HYPOXIC_GLUCOSE_FACTOR
    if case != "no_conversion":
        metabolism["conversions"] = [{"substrate": "glutamine", "product": "glutamate",
                                      "yield_per_uptake": GLUTAMATE_YIELD}]
    if case in {"membrane", "membrane_assay"}:
        metabolism["membrane"] = [{"substrate": "glucose", "kin": MEMBRANE_KIN,
                                   "kout": MEMBRANE_KOUT, "initial_concentration": MEMBRANE_INITIAL}]
    cell["phenotype"]["metabolism"] = metabolism
    if case == "membrane_assay":
        settings["medium_schedule"] = [
            {"time": 1.25, "substrate": "glucose", "action": "replace", "fraction": 0.5, "concentration": 0.5},
            {"time": 1.5, "substrate": "lactate", "action": "evaporate", "fraction": 0.2},
        ]
    return settings


def model_yaml(case: str = "full", path: Path | None = None) -> str:
    settings = build_settings(case)
    if path is not None:
        settings["initial_conditions"]["cell_positions"]["folder"] = str(path.parent)
        settings["initial_conditions"]["cell_positions"]["filename"] = path.name
    return yaml.safe_dump(settings, sort_keys=False)


def _concentration_per_fmol() -> float:
    return 1000.0 / VOLUME_UM3


def _demand(maximum: float, half: float, concentration: float) -> float:
    return maximum * concentration / (half + concentration) if concentration > 0 else 0.0


def _membrane_exchange_step(amount: float, volume: float, vmax: float, km: float,
                            dt: float, external: float) -> tuple[float, float, float, float]:
    cap = volume * 1e-3
    surface = volume ** (2.0 / 3.0)
    g_in = MEMBRANE_KIN * surface * 1e-3
    g_out = MEMBRANE_KOUT * surface * 1e-3
    R = amount + dt * g_in * external
    if R > 0:
        aq = cap + dt * g_out
        bq = aq * km + dt * vmax - R
        disc = bq * bq + 4.0 * aq * R * km
        root = math.sqrt(disc)
        x = (root - bq) / (2.0 * aq) if bq < 0 else 2.0 * R * km / (bq + root)
        consumed = vmax * x / (km + x)
        curvature = dt * vmax * km / ((km + x) * (km + x))
        denominator_x = cap + dt * g_out + curvature
        return x, g_in * external - g_out * x, consumed, g_in * (cap + curvature) / denominator_x
    curvature = dt * vmax * km / (km * km)
    denominator_x = cap + dt * g_out + curvature
    return 0.0, g_in * external, 0.0, g_in * (cap + curvature) / denominator_x


def _membrane_glucose_step(external: float, amounts: list[float], volumes: list[float],
                           maxima: list[float], km: float, dt: float, per_fmol: float):
    internal_equiv = sum(amount * per_fmol for amount in amounts)
    high = external + internal_equiv
    low = 0.0
    guess = external if high > 0 else 0.0
    if high > 0:
        for _ in range(32):
            total_flux = 0.0
            total_slope = 0.0
            for amount, volume, maximum in zip(amounts, volumes, maxima):
                _, flux, _, slope = _membrane_exchange_step(amount, volume, maximum, km, dt, guess)
                total_flux += flux
                total_slope += slope
            residual = guess - external + per_fmol * dt * total_flux
            derivative = 1.0 + per_fmol * dt * total_slope
            if residual > 0:
                high = guess
            else:
                low = guess
            if residual == 0:
                break
            nxt = guess - residual / derivative if derivative > 0 else 0.5 * (low + high)
            if not (low < nxt < high):
                nxt = 0.5 * (low + high)
            if abs(nxt - guess) <= 1e-10 * (1.0 + high):
                guess = nxt
                break
            guess = nxt
    xs, fluxes, consumptions = [], [], []
    for amount, volume, maximum in zip(amounts, volumes, maxima):
        x, flux, consumed, _ = _membrane_exchange_step(amount, volume, maximum, km, dt, guess)
        xs.append(x)
        fluxes.append(flux)
        consumptions.append(consumed)
    return guess, xs, fluxes, consumptions


def reference(case: str = "full") -> dict:
    settings = build_settings(case)
    memory_on = "adaptation" in settings["cell_definitions"][0]["phenotype"]
    glycolysis_on = "glycolysis" in settings["cell_definitions"][0]["phenotype"]["metabolism"]
    conversion_on = bool(settings["cell_definitions"][0]["phenotype"]["metabolism"].get("conversions"))
    per_fmol = _concentration_per_fmol()
    fields = dict(INITIAL)
    memory = [0.0] * CELL_COUNT
    intracellular_glucose = [MEMBRANE_INITIAL * MEMBRANE_CELL_VOLUME_UM3 * 1e-3] * CELL_COUNT
    cumulative = {name: 0.0 for name in ("glucose", "oxygen", "lactate", "glutamine", "glutamate")}
    cumulative_event = dict.fromkeys(cumulative, 0.0)
    membrane_case = case in {"membrane", "membrane_assay"}
    medium_schedule = settings.get("medium_schedule", [])
    steps = int(round(FINAL_TIME / DT))
    rows = []
    for index in range(steps):
        start_time = index * DT
        event_step = dict.fromkeys(cumulative, 0.0)
        for event in medium_schedule:
            if abs(event["time"] - start_time) > 1e-12:
                continue
            species = event["substrate"]
            before = fields[species]
            fraction = event["fraction"]
            if event["action"] == "replace":
                fields[species] = (1.0 - fraction) * before + fraction * event.get("concentration", 0.0)
            else:
                fields[species] = before / (1.0 - fraction)
            added = (fields[species] - before) * VOLUME_UM3 / 1000.0
            event_step[species] += added
            cumulative_event[species] += added
        oxygen_boundary = HIGH_OXYGEN if start_time >= SWITCH_TIME - 1e-12 else LOW_OXYGEN
        if oxygen_boundary != fields["oxygen"]:
            fields["oxygen"] = oxygen_boundary
        rates = {name: [0.0] * CELL_COUNT for name in ("glucose", "oxygen", "lactate", "glutamine", "glutamate")}
        consumptions = [0.0] * CELL_COUNT
        oxygen_before = fields["oxygen"]
        for species in ("glucose", "oxygen", "glutamine"):
            if species == "glucose":
                maximum = [GLUCOSE_MAX * (1 + memory[i] * (HYPOXIC_GLUCOSE_FACTOR - 1)) if memory_on
                           else GLUCOSE_MAX for i in range(CELL_COUNT)]
                half = GLUCOSE_KM
                if membrane_case:
                    volumes = [MEMBRANE_CELL_VOLUME_UM3] * CELL_COUNT
                    new_external, xs, fluxes, consumptions = _membrane_glucose_step(
                        fields["glucose"], intracellular_glucose, volumes, maximum, half, DT, per_fmol)
                    fields["glucose"] = new_external
                    rates["glucose"] = fluxes
                    intracellular_glucose = [x * volume * 1e-3 for x, volume in zip(xs, volumes)]
                    cumulative["glucose"] += sum(fluxes) * DT
                    continue
            elif species == "oxygen":
                maximum = [OXYGEN_MAX * (1 + memory[i] * (OXYGEN_HYPOXIC_FACTOR - 1)) if memory_on
                           else OXYGEN_MAX for i in range(CELL_COUNT)]
                half = OXYGEN_KM
            else:
                maximum = [GLUTAMINE_MAX] * CELL_COUNT
                half = GLUTAMINE_KM
            concentration = fields[species]
            demands = [_demand(maximum[i], half, concentration) for i in range(CELL_COUNT)]
            total = sum(demands)
            requested = total * DT * per_fmol
            if requested >= concentration and total > 0:
                fraction = concentration / requested
                fields[species] = 0.0
            else:
                fraction = 1.0
                fields[species] = concentration - requested
            rates[species] = [demand * fraction for demand in demands]
            cumulative[species] += sum(rates[species]) * DT
        if glycolysis_on:
            releases = []
            for i in range(CELL_COUNT):
                yield_ratio = LACTATE_PER_GLUCOSE + memory[i] * (
                    HYPOXIC_LACTATE_PER_GLUCOSE - LACTATE_PER_GLUCOSE) if memory_on else LACTATE_PER_GLUCOSE
                source = consumptions[i] if membrane_case else rates["glucose"][i]
                releases.append(source * yield_ratio)
            rates["lactate"] = releases
            fields["lactate"] += sum(releases) * DT * per_fmol
            cumulative["lactate"] += sum(releases) * DT
        if conversion_on:
            releases = [rates["glutamine"][i] * GLUTAMATE_YIELD for i in range(CELL_COUNT)]
            rates["glutamate"] = releases
            fields["glutamate"] += sum(releases) * DT * per_fmol
            cumulative["glutamate"] += sum(releases) * DT
        # Fixed Dirichlet face finalization after exchange; oxygen uptake is open-boundary.
        fields["oxygen"] = oxygen_boundary
        if memory_on:
            low = fields["oxygen"] < HYPOXIA_THRESHOLD
            target = 1.0 if low else 0.0
            rate = INDUCTION_TIME if low else RECOVERY_TIME
            memory = [value + (target - value) * -math.expm1(-DT / rate) for value in memory]
        rows.append({
            "time_min": (index + 1) * DT,
            "boundary_oxygen_mM": oxygen_boundary,
            "oxygen_before_exchange_mM": oxygen_before,
            "fields_mM": dict(fields),
            "uptake_fmol_per_cell_min": {
                "glucose": list(rates["glucose"]),
                "oxygen": list(rates["oxygen"]),
                "glutamine": list(rates["glutamine"]),
            },
            "release_fmol_per_cell_min": {
                "lactate": list(rates["lactate"]),
                "glutamate": list(rates["glutamate"]),
            },
            "consumption_fmol_per_cell_min": list(consumptions),
            "intracellular_glucose_mM": [amount / (MEMBRANE_CELL_VOLUME_UM3 * 1e-3)
                                          for amount in intracellular_glucose],
            "hypoxia_memory": list(memory),
            "cumulative_fmol": dict(cumulative),
            "medium_event_fmol": dict(event_step),
            "cumulative_event_fmol": dict(cumulative_event),
        })
    return {"case": case, "steps": rows, "provenance": PROVENANCE}


def freeze() -> dict:
    references = {case: reference(case) for case in
                  ("full", "no_conversion", "no_glycolysis", "no_memory", "membrane", "membrane_assay")}
    return {
        "status": "frozen-before-native-run",
        "priority": "coupled established-process benchmark before isolated audits",
        "units": {"time": "min", "length": "micron", "concentration": "mM", "cell_flux": "fmol/cell/min"},
        "geometry": {"voxel_volume_um3": VOLUME_UM3, "cell_count": CELL_COUNT,
                     "membrane_cell_volume_um3": MEMBRANE_CELL_VOLUME_UM3,
                     "cells": "examples/metabolism/coupled_cells.csv"},
        "initial_mM": INITIAL,
        "oxygen_switch": {"time_min": SWITCH_TIME, "low_mM": LOW_OXYGEN, "high_mM": HIGH_OXYGEN},
        "medium_schedule": build_settings("membrane_assay").get("medium_schedule", []),
        "final_time_min": FINAL_TIME,
        "cases": references,
        "expected_limits": {
            "concentrations_nonnegative": True,
            "oxygen_boundary_held": "field oxygen equals low before switch and high after each Dirichlet finalization",
            "glucose_budget": "initial glucose amount - final glucose amount = sum realized glucose uptake over all cells and steps",
            "lactate_budget": "final lactate amount - initial = sum realized lactate release",
            "glutamine_budget": "initial glutamine - final = sum realized glutamine uptake",
            "glutamate_budget": "final glutamate = sum realized glutamate release",
            "oxygen_budget": "open Dirichlet boundary; report realized uptake but no closed field budget",
            "memory_bounds": "0 <= hypoxia_memory <= 1",
            "pairwise": ["no_conversion changes only glutamate/conversion release", "no_glycolysis changes only lactate/glycolysis release", "no_memory changes hypoxic uptake/lactate/memory trajectories"],
        },
        "comparison_tolerances": {
            "field_mM_abs": 1e-5,
            "flux_fmol_per_cell_min_abs": 1e-5,
            "hypoxia_memory_abs": 1e-6,
            "budget_fmol_abs": 1e-4,
            "intracellular_mM_abs": 1e-6,
        },
        "decision_rule": "Native GPU must match independent reference within tolerances for all cases, satisfy budgets/nonnegativity/limits, show expected disabled/pairwise changes, and match uninterrupted trajectory after checkpoint-resume through the switch; otherwise isolate first difference before advancing.",
    }


def _run_native(case: str, directory: Path, *, resume: Path | None = None,
                checkpoint: Path | None = None, gpus: int | None = None,
                checkpoint_interval: float = 0.75) -> subprocess.CompletedProcess:
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / "model.yaml"
    model.write_text(model_yaml(case, CELLS), encoding="utf-8")
    command = [str(ROOT / "project_gpu"), str(model), "--run-dir", str(directory / "run"),
               "--snapshots", "on", "--snapshot-format", "compact"]
    if checkpoint is not None:
        command += ["--checkpoint", str(checkpoint), "--checkpoint-interval", str(checkpoint_interval)]
    if resume is not None:
        command += ["--resume", str(resume)]
    if gpus is not None:
        command += ["--gpus", str(gpus)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)


def _has_column(snapshot, name: str) -> bool:
    return any(item.get("name") == name for item in snapshot.metadata["cells"]["columns"])


def compare_native(case: str, directory: Path) -> dict:
    """Check every native frame against saved predictions and integrate observed rates."""
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    rows = frozen["cases"][case]["steps"]
    tol = frozen["comparison_tolerances"]
    membrane_case = case in {"membrane", "membrane_assay"}
    count = frozen["geometry"]["cell_count"]
    scale = frozen["geometry"]["voxel_volume_um3"] / 1000.0
    initial = frozen["initial_mM"]
    cumulative = dict.fromkeys(initial, 0.0)
    errors, budget_rows = [], []
    previous_time = 0.0
    cell_ids = None
    disabled = {"no_conversion": "metabolic_release_glutamate",
                "no_glycolysis": "metabolic_release_lactate",
                "no_memory": "hypoxia_memory"}.get(case)

    paths = sorted((directory / "run").glob("output*.json"))
    if len(paths) != len(rows):
        raise ValueError(f"{case}: expected {len(rows)} frames, found {len(paths)}")

    def compare(time, kind, name, observed, expected, tolerance, cell=None):
        if not math.isfinite(observed):
            raise ValueError(f"Nonfinite {kind} {name} at {time} min")
        if abs(observed - expected) > tolerance:
            error = {"time_min": time, "kind": kind, "name": name, "expected": expected,
                     "actual": observed, "diff": observed - expected}
            if cell is not None:
                error["cell"] = cell
            errors.append(error)

    for row, path in zip(rows, paths):
        snapshot = Snapshot(path)
        time = float(snapshot.simulation_time)
        if time != row["time_min"] or time <= previous_time:
            raise ValueError(f"Unexpected time {time} in {path}")
        ids = tuple(int(value) for value in snapshot.cell_column("ID"))
        if len(ids) != count or len(set(ids)) != count or (cell_ids is not None and set(ids) != cell_ids):
            raise ValueError(f"Unexpected cell IDs in {path}")
        cell_ids = set(ids)

        def column(name):
            if name == disabled and not _has_column(snapshot, name):
                return [0.0] * count
            values = snapshot.cell_column(name)
            if len(values) != count:
                raise ValueError(f"Unexpected length for {name} in {path}")
            return [float(v) for _, v in sorted(zip(ids, values))]

        delta = time - previous_time
        amounts, residuals = {}, {}
        for name, expected in row["fields_mM"].items():
            field = snapshot.substrate(name)
            if len(field) != 1 or field[0] < 0:
                raise ValueError(f"Expected a single nonnegative {name} value in {path}")
            concentration = float(field[0])
            compare(time, "field", name, concentration, expected, tol["field_mM_abs"])
            amounts[name] = concentration * scale

            uptake = name in row["uptake_fmol_per_cell_min"]
            kind = "uptake" if uptake else "release"
            rates = column(f"metabolic_{kind}_{name}")
            predicted = row[f"{kind}_fmol_per_cell_min"][name]
            for i, rate in enumerate(rates):
                if rate < 0 and not (membrane_case and name == "glucose"):
                    raise ValueError(f"Negative {kind} for {name} in {path}")
                compare(time, kind, name, rate, predicted[i], tol["flux_fmol_per_cell_min_abs"], i)
            cumulative[name] += math.fsum(rates) * delta
            # The oxygen boundary replenishes the voxel after cellular exchange.
            if name != "oxygen":
                event_total = row.get("cumulative_event_fmol", {}).get(name, 0.0)
                net_loss = initial[name] * scale - amounts[name]
                residuals[name] = net_loss - (cumulative[name] - event_total if uptake
                                              else -cumulative[name] - event_total)
                compare(time, "budget", name, residuals[name], 0.0, tol["budget_fmol_abs"])

        for i, value in enumerate(column("hypoxia_memory")):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Invalid hypoxia memory in {path}")
            compare(time, "memory", "hypoxia_memory", value, row["hypoxia_memory"][i],
                    tol["hypoxia_memory_abs"], i)
        if membrane_case:
            for i, value in enumerate(column("metabolic_consumption_glucose")):
                compare(time, "consumption", "glucose", value, row["consumption_fmol_per_cell_min"][i],
                        tol["flux_fmol_per_cell_min_abs"], i)
            for i, value in enumerate(column("intracellular_glucose")):
                compare(time, "intracellular", "glucose", value, row["intracellular_glucose_mM"][i],
                        tol["intracellular_mM_abs"], i)
        budget_rows.append({"time_min": time, "field_amounts_fmol": amounts,
                            "cumulative_fmol": cumulative.copy(), "residual_fmol": residuals})
        previous_time = time
    return {"case": case, "errors": errors, "frames": len(paths),
            "final_time_min": previous_time, "budget_rows": budget_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--run", nargs="?", const=str(DEFAULT_OUTPUT), type=Path)
    parser.add_argument("--case", default="full")
    args = parser.parse_args()
    if args.freeze:
        FREEZE.write_text(json.dumps(freeze(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(FREEZE)
    if args.run:
        directory = args.run
        directory.mkdir(parents=True, exist_ok=True)
        result = _run_native(args.case, directory)
        if result.returncode:
            raise SystemExit(result.stderr + result.stdout)
        report = compare_native(args.case, directory)
        (directory / f"native-comparison-{args.case}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "budget_rows"}, indent=2))
        if report["errors"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
