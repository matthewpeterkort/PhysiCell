"""A coupled 40-layer check of direct uptake and reversible membrane exchange.

Run with PYTHONPATH=python:. python -m examples.metabolism.spatial_exchange.
The glucose arm uses Mao et al. (2018), doi:10.1371/journal.pcbi.1006469,
Table 1, Fig. 2B and S1. It is a fixed-volume approximation with no sampling,
growth or cell motion. It uses the count in the fitting description.
The permeabilities are illustrative inputs from coupled_switch. The mobile
controls use glucose's diffusivity. Oxygen is fixed at the boundary. Only the
normoxic bulk glucose endpoint is compared to paper values, retrospectively.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import yaml

from physicell import Snapshot
from . import coupled_switch as coupled
from . import mao_2018_layered as mao

DEPTH = mao.LAYER_DEPTH_UM
LAYERS = mao.LAYER_COUNT
CELLS = 10
STOP = 240
TIMES = (60, 120, STOP)
# Use a 2D strip with x as depth. Its volume per cell equals the well's.
PER_CELL_UM3 = mao.WELL_VOLUME_UL * 1e9 / mao.CELL_COUNT
THICKNESS = CELLS * PER_CELL_UM3 / (LAYERS * DEPTH**2)
LAYER_FMOL_PER_MM = PER_CELL_UM3 * 1e-3 / LAYERS
FIELD_TOL_MM = 0.002  # numerical tolerance on concentrations (mM)
MEMORY_TOL = 2e-5
SPECIES = ("glucose", "lactate", "glutamine", "glutamate")


def reference(initial: float, pulse: bool, membrane: bool) -> list[dict]:
    """Independent continuous-time method of lines with closed ends."""
    from scipy.integrate import solve_ivp
    from scipy.sparse import diags

    layers = np.zeros((4, LAYERS))
    layers[0] = initial
    layers[2] = coupled.INITIAL["glutamine"]
    inside = 0.0
    # Equal illustrative diffusivity for controls keeps the balance test simple.
    rate = mao.DIFFUSIVITY_UM2_PER_MIN / DEPTH**2
    width = layers.size + 1
    pattern = diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(width, width), format="lil")
    if membrane:
        pattern[-1, 0] = pattern[0, -1] = pattern[LAYERS, -1] = 1
    for i in (0, 2):
        pattern[(i + 1) * LAYERS, i * LAYERS] = 1
    memory, start = 0.0, 0
    predictions = []
    for end in TIMES:
        low = pulse and start == 60
        target = float(low)
        tau = coupled.INDUCTION_TIME if low else coupled.RECOVERY_TIME

        def response(t):
            return target + (memory - target) * math.exp(-(t - start) / tau)

        def rhs(t, flat):
            concentrations = flat[:-1].reshape(4, LAYERS)
            diff = np.diff(concentrations, axis=1) * rate
            derivative = np.zeros_like(concentrations)
            derivative[:, :-1] += diff
            derivative[:, 1:] -= diff
            m = response(t)
            glucose, glutamine = np.maximum(0, concentrations[[0, 2], 0])
            glucose_max = mao.MONOLAYER_MAX * (1 + (coupled.HYPOXIC_GLUCOSE_FACTOR - 1) * m)
            lactate_yield = ((1 - m) * coupled.LACTATE_PER_GLUCOSE
                             + m * coupled.HYPOXIC_LACTATE_PER_GLUCOSE)
            available = max(0.0, flat[-1]) if membrane else glucose
            g = glucose_max * available / (mao.MONOLAYER_KM_MM + available)
            if membrane:
                net = (coupled.MEMBRANE_KIN * glucose - coupled.MEMBRANE_KOUT * available)
                net *= mao.CELL_VOLUME_UM3 ** (2 / 3) * 1e-3
            else:
                net = g
            q = coupled.GLUTAMINE_MAX * glutamine / (coupled.GLUTAMINE_KM + glutamine)
            derivative[:, 0] += np.array([-net, lactate_yield * g, -q,
                                           coupled.GLUTAMATE_YIELD * q]) / LAYER_FMOL_PER_MM
            return np.append(derivative.ravel(), (net - g) / mao.CELL_FMOL_PER_MM)

        solution = solve_ivp(rhs, (start, end), np.append(layers.ravel(), inside), method="BDF",
                             jac_sparsity=pattern.tocsr(), rtol=1e-9, atol=1e-11)
        if not solution.success:
            raise RuntimeError(solution.message)
        layers = solution.y[:-1, -1].reshape(4, LAYERS)
        inside = float(solution.y[-1, -1])
        memory = response(end)
        predictions.append({"time_min": end, "fields": layers.copy(), "memory": memory, "inside": inside})
        start = end
    return predictions


def prepare(folder: Path, initial: float, pulse: bool, dt: float, memory: bool, membrane: bool) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    positions = folder / "cells.csv"
    y = ((np.arange(CELLS) + 0.5) / CELLS - 0.5) * DEPTH
    positions.write_text("x,y,z,type\n" + "".join(f"0,{v},0,HCT116\n" for v in y))
    model = coupled.build_settings("full" if memory else "no_memory")
    model["initial_conditions"]["cell_positions"].update(
        folder=str(folder.resolve()), filename=positions.name)
    model["domain"].update(x_min=-DEPTH / 2, x_max=(LAYERS - 0.5) * DEPTH,
                           y_min=-DEPTH / 2, y_max=DEPTH / 2, dx=DEPTH, dy=DEPTH,
                           z_min=-THICKNESS / 2, z_max=THICKNESS / 2, dz=THICKNESS)
    model["overall"].update(max_time=STOP - dt, dt_diffusion=dt, dt_mechanics=dt, dt_phenotype=dt)
    model["save"]["full_data"]["interval"] = 60
    model["boundary_schedule"] = [
        {"time": 60, "substrate": "oxygen", "concentration": coupled.LOW_OXYGEN},
        {"time": 120, "substrate": "oxygen", "concentration": coupled.HIGH_OXYGEN},
    ] if pulse else []
    for substrate in model["microenvironment_setup"]["substrates"]:
        if substrate["name"] == "oxygen":
            substrate["initial_condition"] = coupled.HIGH_OXYGEN
            substrate["Dirichlet_boundary_condition"]["value"] = coupled.HIGH_OXYGEN
        else:
            substrate["physical_parameter_set"] = dict(
                diffusion_coefficient=mao.DIFFUSIVITY_UM2_PER_MIN, decay_rate=0)
        if substrate["name"] == "glucose":
            substrate["initial_condition"] = initial
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["volume"] = {"total": mao.CELL_VOLUME_UM3}
    if membrane:
        phenotype["metabolism"]["membrane"] = [
            {"substrate": "glucose", "kin": coupled.MEMBRANE_KIN,
             "kout": coupled.MEMBRANE_KOUT, "initial_concentration": 0.0}]
    rates = phenotype["metabolism"]["uptake"]
    next(r for r in rates if r["substrate"] == "glucose").update(
        max_rate=mao.MONOLAYER_MAX, half_saturation=mao.MONOLAYER_KM_MM)
    config = folder / "model.yaml"
    config.write_text(yaml.safe_dump(model, sort_keys=False))
    return config


def run_case(folder: Path, initial: float, pulse: bool, dt: float, *,
             memory: bool = True, membrane: bool = False) -> list[dict]:
    """Use a constant-O2 reference for nonoxygen fields when the memory pathway is off."""
    expected = reference(initial, pulse and memory, membrane)
    config = prepare(folder, initial, pulse, dt, memory, membrane)
    run = folder / "run"
    command = [str(coupled.ROOT / "project_gpu"), str(config), "--run-dir", str(run),
               "--snapshots", "on", "--snapshot-format", "compact"]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=120)
    (folder / "native.log").write_text(proc.stdout + proc.stderr)
    proc.check_returncode()
    results = []
    for row in expected:
        time = row["time_min"]
        snap = Snapshot(run / f"output{time // 60:08d}.json")
        if snap.simulation_time != time or snap.cell_count != CELLS:
            raise ValueError("Unexpected sample time or number of cells")
        if not math.isclose(snap.mesh.voxel_volume, PER_CELL_UM3 * CELLS / LAYERS, rel_tol=1e-6):
            raise ValueError("The reduced geometry no longer preserves medium per cell")
        fields = np.asarray([snap.substrate(k) for k in SPECIES], dtype=float)
        if fields.shape != (len(SPECIES), LAYERS) or not np.isfinite(fields).all() or fields.min() < 0:
            raise ValueError("Invalid native concentration profile")
        oxygen = coupled.LOW_OXYGEN if pulse and time == 120 else coupled.HIGH_OXYGEN
        np.testing.assert_allclose(snap.substrate("oxygen"), oxygen, rtol=0, atol=1e-6)
        if memory:
            np.testing.assert_allclose(snap.cell_column("hypoxia_memory"), row["memory"],
                                       rtol=0, atol=MEMORY_TOL)
        np.testing.assert_allclose(snap.cell_column("total_volume"), mao.CELL_VOLUME_UM3, rtol=1e-5)
        inside = 0.0
        if membrane:
            pools = np.asarray(snap.cell_column("intracellular_glucose"), dtype=float)
            if not np.isfinite(pools).all() or pools.min() < 0:
                raise ValueError("Invalid intracellular glucose concentration")
            inside = float(pools.mean())
            np.testing.assert_allclose(pools, row["inside"], atol=FIELD_TOL_MM, rtol=0)
        means = fields.mean(axis=1)
        # Under constant oxygen a fixed product yield also constrains total consumption.
        if not pulse or not memory:
            consumed = initial - means[0] - inside * mao.CELL_VOLUME_UM3 / PER_CELL_UM3
            np.testing.assert_allclose(means[1], consumed * coupled.LACTATE_PER_GLUCOSE,
                                       atol=FIELD_TOL_MM, rtol=0)
        np.testing.assert_allclose(means[3], (coupled.INITIAL["glutamine"] - means[2]) * coupled.GLUTAMATE_YIELD,
                                   atol=FIELD_TOL_MM, rtol=0)
        predicted = row["fields"].mean(axis=1)
        residual = fields - row["fields"]
        errors = np.abs(means - predicted)
        results.append({
            "time_min": time, "oxygen_mM": oxygen,
            "native_pool_mM": inside, "python_pool_mM": row["inside"],
            "native_bulk_mM": dict(zip(SPECIES, means.tolist())),
            "python_bulk_mM": dict(zip(SPECIES, predicted.tolist())),
            "max_bulk_error_mM": float(errors.max()),
            "max_profile_error_mM": float(np.abs(residual).max()),
            "native_profiles_mM": dict(zip(SPECIES, fields.tolist())),
            "python_profiles_mM": dict(zip(SPECIES, row["fields"].tolist())),
            "glucose_cell_layer_mM": float(fields[0, 0]),
            "glucose_far_layer_mM": float(fields[0, -1]),
        })
    return results


def run_series(folder: Path) -> dict:
    report = {"source": mao.DOI, "reference": "SciPy BDF, 40 layers, independent continuous-time solve",
              "cell_volume_um3": mao.CELL_VOLUME_UM3, "medium_um3_per_cell": PER_CELL_UM3,
              "membrane_kin_um_per_min": coupled.MEMBRANE_KIN,
              "membrane_kout_um_per_min": coupled.MEMBRANE_KOUT,
              "sampling": "fixed volume without serial withdrawals",
              "scope": "numerical benchmark and retrospective comparison only",
              "dt_min": 1 / 128, "tolerance_mM": FIELD_TOL_MM, "cases": {}, "errors": []}
    for membrane, mode in ((False, "direct"), (True, "membrane")):
        for initial in (0.10, 0.50, 1.32):
            name = f"{mode}-{initial:.2f}"
            series = run_case(folder / name, initial, False, report["dt_min"], membrane=membrane)
            measured = mao.LOW_SUPPLY_4H_MM if initial == 0.10 else mao.OBSERVED_4H_MM[initial]
            report["cases"][name] = {
                "samples": series, "approx_paper_bulk_4h_mM": measured,
                "native_minus_paper_mM": series[-1]["native_bulk_mM"]["glucose"] - measured,
            }
    for name, memory in (("pulse", True), ("pulse-no-memory", False)):
        report["cases"][name] = {
            "samples": run_case(folder / name, 0.50, True, report["dt_min"], memory=memory, membrane=True)}
    for name, case in report["cases"].items():
        if any(max(r["max_bulk_error_mM"], r["max_profile_error_mM"]) > FIELD_TOL_MM
               for r in case["samples"]):
            report["errors"].append(f"{name} exceeds numerical profile tolerance")

    def final(name):
        return report["cases"][name]["samples"][-1]["native_bulk_mM"]

    control = final("membrane-0.50")
    for substrate in SPECIES:
        if abs(final("pulse-no-memory")[substrate] - control[substrate]) > FIELD_TOL_MM:
            report["errors"].append(f"Pulse changed {substrate} with memory disabled")
    if not (final("pulse")["glucose"] < control["glucose"] and final("pulse")["lactate"] > control["lactate"]):
        report["errors"].append("Oxygen pulse failed to change glycolysis in the expected direction")
    (folder / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=coupled.DEFAULT_OUTPUT.parent / "spatial-coupled-fine")
    summary = run_series(parser.parse_args().output)
    for label, result in summary["cases"].items():
        sample = result["samples"][-1]
        print(label, sample["native_bulk_mM"], "vs Python", sample["python_bulk_mM"])
    if summary["errors"]:
        raise SystemExit(summary["errors"])
