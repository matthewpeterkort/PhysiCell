"""Small reproducible native 3D hybrid-response integration case.

This extends the frozen coupled oxygen-switch, membrane, buffer and biomass
case with a 3D diffusing domain, mobile/dividing cells, a glucose medium
event, and an explicit volume-feedback switch. All biological parameters are
the existing synthetic coupled-case values; the 3D motion, diffusion,
division, and volume-feedback settings below are explicit numerical-test
assumptions, not a biological calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import yaml
from physicell import Snapshot

from examples.metabolism import coupled_switch as coupled
from examples.metabolism.biomass_growth import biomass_cycle_entry_rate

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "output/tumor-biology/hybrid-3d"

DIFFUSION_UM2_PER_MIN = 100.0
MOTILITY_SPEED_UM_PER_MIN = 24.0
PERSISTENCE_TIME_MIN = 1.0
DIVISION_RATE_PER_MIN = 1.5
VOLUME_PER_BIOMASS_FMOL = 500.0
CELLS_TEXT = (
    "x,y,z,type,volume\n"
    "-11,0,0,HCT116,2494\n"
    "9,0,0,HCT116,2000\n"
    "0,-11,0,HCT116,3000\n"
    "0,20,0,HCT116,2494\n"
)
FEEDBACK_CELLS_TEXT = (
    "x,y,z,type,volume\n"
    "-11,0,0,HCT116,2494\n"
    "-11,0.2,0,HCT116,2494\n"
    "9,0,0,HCT116,2000\n"
    "0,-11,0,HCT116,3000\n"
    "0,20,0,HCT116,2494\n"
)

TISSUE_CELLS_TEXT = (
    "x,y,z,type,volume\n"
    "-20,-4,0,HCT116,2494\n"
    "-13,4,0,HCT116,2494\n"
    "9,0,0,HCT116,2000\n"
    "0,-11,0,HCT116,3000\n"
    "0,20,0,HCT116,2494\n"
)
# Optional combined moving/mechanical/gated tissue scenario (synthetic).
# Predeclared comparisons: matched seeds/cells/schedules/rates; moving+mechanical
# tissue with biomass and pressure/crowding gates should show spatial gradients,
# per-cell exposure history, lineage selection and later-demand changes absent
# from static or ungated isolated controls. Domain exits and mesh crossings are
# reported separately and excluded from in-domain causal summaries.
TISSUE_MOTILITY_SPEED_UM_PER_MIN = 12.0
TISSUE_PERSISTENCE_TIME_MIN = 1.0
TISSUE_REPULSION = 10.0
TISSUE_ADHESION = 0.4
TISSUE_RELATIVE_REACH = 1.25
TISSUE_PRESSURE_HALF = 2.0
TISSUE_CAPACITY = 512

ASSUMPTIONS = {
    "base_case": "membrane_biosynthesis from examples/metabolism/coupled_switch.py",
    "domain": "60 x 60 x 60 um^3, 20 um 3D voxels, 27 voxels",
    "diffusion": f"all substrates D={DIFFUSION_UM2_PER_MIN} um^2/min; dt=0.25 min is stable",
    "oxygen": "Dirichlet low 0.02 mM, boundary switch to 0.2 mM at 1.0 min; oxygen-memory recovery follows",
    "medium_events": "coupled assay schedule: 50% glucose replacement at 1.25 min and 20% lactate evaporation at 1.5 min",
    "motility": f"speed={MOTILITY_SPEED_UM_PER_MIN} um/min, persistence={PERSISTENCE_TIME_MIN} min, 3D random walk",
    "division": f"cycle code 5 transition rate={DIVISION_RATE_PER_MIN} /min",
    "volume_feedback": f"{VOLUME_PER_BIOMASS_FMOL} um^3 per fmol biomass; ablation omits this coefficient",
    "sharing": "opt-in cell metabolism and buffer_model share_voxel_response; off is the original per-cell path",
    "no_hypoxia_response": "shared arm with adaptation/hypoxia memory and hypoxic uptake/glycolysis factors removed",
    "ph_semantics": "0 is the native unavailable/ineligible sentinel (for example out-of-domain cells), not a chemistry reading; the range is over nonzero readouts only; new daughters reset to initial_ph=7.4 until the next transport sample; near-initial counts use rtol=0, atol=1e-6",
    "scope": "synthetic numerical integration and conservation test, not HCT116 calibration",
}


# Optional cycle-feedback scenario (synthetic numerical test; not calibration).
# Predeclared comparisons before running:
# 1. Under glucose scarcity (initial 0.002 mM) then restoration (+0.8 mM at
#    2.0 min via medium replace), biomass-gated cycle entry suppresses divisions
#    during scarcity compared with the matched no-gate control, because realized
#    biomass falls before division; after restoration biomass rises before new
#    division IDs appear and lineage growth resumes.
# 2. Matched volume-feedback-disabled gate/no-gate arms retain the suppression
#    direction, isolating the gate from volume effects.
# 2b. A matched gate arm with no restoration event stays scarce through the
#    same elapsed time, seed, oxygen switch and volume response; before the
#    scheduled restoration time it matches the restored gate arm, and afterward
#    only the restored arm gains biomass and new divisions.
# 3. Sharing off/on, restart across restoration, FP32/FP64 and 2-GPU runs agree
#    within numerical tolerance; glucose and acid budgets close including the
#    nutrient addition, intracellular pools, divisions and consumption.
FEEDBACK_FINAL_TIME_MIN = 3.75
FEEDBACK_SCARCITY_GLUCOSE_MM = 0.002
FEEDBACK_RESTORED_GLUCOSE_MM = 0.8
FEEDBACK_RESTORATION_TIME_MIN = 2.0
FEEDBACK_CYCLE_RATE_PER_MIN = 1.0
FEEDBACK_BIOMASS_HALF = 0.5
FEEDBACK_CAPACITY = 512

FEEDBACK_ASSUMPTIONS = {
    "scenario": "optional biomass-gated nutrient scarcity/restoration in native 3D",
    "initial_glucose_mM": FEEDBACK_SCARCITY_GLUCOSE_MM,
    "restoration": f"replace glucose to {FEEDBACK_RESTORED_GLUCOSE_MM} mM at {FEEDBACK_RESTORATION_TIME_MIN} min; matched continuously scarce arm omits only this event",
    "units_and_sampling": "glucose field mM and field amount = sum(C)*voxel_volume/1000 fmol; biomass_produced is fmol biomass/cell/min from the transport step ending at the snapshot; independent gate activation = b^p/(half^p+b^p) with half in fmol/cell/min and gate rate in 1/min, computed only over pre-existing eligible IDs in that step; no-gate arms report configured base rate and no biomass-gate rate; new_ids/realized_divisions counts divisions realized in the phenotype phase of that snapshot; daughters reset biomass/pool until next transport; the 2.0 min restoration amount uses the 2.0 min field before the step ending at 2.25 min",
    "oxygen": "Dirichlet 0.02 mM boundary switches to 0.2 mM at 1.0 min; hypoxia memory recovery remains active",
    "motility": "disabled in the feedback scenario to prevent off-domain loss confounding the gate comparison",
    "cycle": f"base first-live-phase exit rate {FEEDBACK_CYCLE_RATE_PER_MIN}/min unchanged across matched arms",
    "biomass_gate": f"GrowthControl biomass half-response {FEEDBACK_BIOMASS_HALF}, power 1; omitted in no-gate control",
    "volume_feedback": "500 um^3/fmol in coupled arms; separately ablated with matched gate/no-gate controls",
    "starting_population": "five matched cells (including two identical peers in one voxel) and seed 17",
    "sharing": "shared on by default for matched arms, with a shared-off equivalent-gate arm",
    "scope": "synthetic numerical gate/feedback test, not a biological growth-rate calibration",
}


TISSUE_ASSUMPTIONS = {
    **{k: v for k, v in FEEDBACK_ASSUMPTIONS.items() if k not in {"motility"}},
    "scenario": "combined moving/dividing/mechanically interacting biomass-gated 3D tissue",
    "motility": f"speed={TISSUE_MOTILITY_SPEED_UM_PER_MIN} um/min, persistence={TISSUE_PERSISTENCE_TIME_MIN} min, 3D random walk; disabled in static control",
    "mechanics": f"repulsion={TISSUE_REPULSION}, adhesion={TISSUE_ADHESION}, relative reach={TISSUE_RELATIVE_REACH}; disabled together with motility in static control",
    "pressure_gate": f"GrowthControl crowding PressureInhibition half-response={TISSUE_PRESSURE_HALF}, power 1; omitted in no-pressure-gate control",
    "starting_population": "five matched cells across multiple voxels, including a close same-voxel peer pair, seed 17",
    "scope": "synthetic bounded moving tissue integration test, not biological prediction",
}

def voxel_occupancy(settings: dict, cells_text: str) -> float:
    """Return maximum initial cell-volume / voxel-volume ratio over occupied voxels."""
    domain = settings["domain"]
    bounds = (domain["x_min"], domain["x_max"], domain["y_min"], domain["y_max"],
              domain["z_min"], domain["z_max"])
    spacing = (domain["dx"], domain["dy"], domain["dz"])
    occupied = {}
    for line in cells_text.splitlines()[1:]:
        if not line.strip():
            continue
        fields = line.split(",")
        position = tuple(float(value) for value in fields[:3])
        volume = float(fields[4]) if len(fields) > 4 else float(settings["cell_definitions"][0]
                                                                  .get("phenotype", {}).get("volume", {}).get("total", 2494.0))
        voxel = []
        for axis in range(3):
            width = spacing[axis]
            index = int((position[axis] - bounds[axis]) / width)
            voxel.append(index)
        key = tuple(voxel)
        occupied[key] = occupied.get(key, 0.0) + volume
    if not occupied:
        return 0.0
    return max(occupied.values()) / (spacing[0] * spacing[1] * spacing[2])


def validate_voxel_occupancy(settings: dict, cells_text: str) -> float:
    occupancy = voxel_occupancy(settings, cells_text)
    support = any(definition.get("phenotype", {}).get("metabolism", {}).get("support_footprint", False)
                  for definition in settings.get("cell_definitions", []))
    if occupancy > 1.0 and not support:
        raise ValueError(
            f"Initial cell volume exceeds voxel volume (occupancy {occupancy:.3f}); "
            "refine requires a larger voxel, fewer cells per voxel, or support_footprint")
    return occupancy


def build_settings(*, shared: bool = True, volume_feedback: bool = True,
                   memory: bool = True, cells_folder: str = ".") -> dict:
    settings = coupled.build_settings("membrane_biosynthesis")
    settings["domain"].update(x_min=-30, x_max=30, y_min=-30, y_max=30,
                              z_min=-30, z_max=30, dx=20, dy=20, dz=20, use_2D=False)
    settings["overall"].update(max_time=coupled.MAX_TIME, dt_diffusion=coupled.DT,
                               dt_phenotype=coupled.DT, dt_mechanics=coupled.DT)
    settings["save"]["full_data"]["interval"] = coupled.DT
    settings["track_lineage"] = True
    for substrate in settings["microenvironment_setup"]["substrates"]:
        substrate["physical_parameter_set"] = {
            "diffusion_coefficient": DIFFUSION_UM2_PER_MIN,
            "decay_rate": 0,
        }
    settings["initial_conditions"]["cell_positions"].update(
        enabled=True, type="csv", folder=str(cells_folder), filename="cells.csv")
    cell = settings["cell_definitions"][0]
    phenotype = cell["phenotype"]
    phenotype["motility"] = {
        "speed": MOTILITY_SPEED_UM_PER_MIN,
        "persistence_time": PERSISTENCE_TIME_MIN,
        "migration_bias": 0.0,
        "options": {"enabled": True, "use_2D": False},
    }
    phenotype["mechanics"] = {"cell_cell_repulsion_strength": 0,
                              "cell_cell_adhesion_strength": 0}
    phenotype["cycle"]["phase_transition_rates"][0]["value"] = DIVISION_RATE_PER_MIN
    metabolism = phenotype["metabolism"]
    if volume_feedback:
        metabolism["biosynthesis"]["volume_per_biomass_fmol"] = VOLUME_PER_BIOMASS_FMOL
    else:
        metabolism["biosynthesis"].pop("volume_per_biomass_fmol", None)
    if not memory:
        phenotype.pop("adaptation", None)
        for row in metabolism["uptake"]:
            row.pop("hypoxic_uptake_factor", None)
        metabolism.get("glycolysis", {}).pop("hypoxic_lactate_per_glucose", None)
    if shared:
        metabolism["share_voxel_response"] = True
        settings["buffer_model"]["share_voxel_response"] = True
    else:
        metabolism.pop("share_voxel_response", None)
        settings["buffer_model"].pop("share_voxel_response", None)
    return settings


def build_feedback_settings(*, shared: bool = True, biomass_gate: bool = True,
                            volume_feedback: bool = True, memory: bool = True,
                            restoration: bool = True, support_footprint: bool = False,
                            cells_folder: str = ".") -> dict:
    """Optional scarce-then-restored nutrient/cycle-gate scenario.

    Same starting cells, seed, domain, diffusion, membrane/oxygen/buffer/ATP/
    biomass/half-response/cycle base rate across matched arms; only the
    biomass gate, volume-feedback ablation, sharing switch or output schedule
    changes. All values are explicit synthetic numerical-test assumptions.
    """
    settings = build_settings(shared=shared, volume_feedback=volume_feedback,
                              memory=memory, cells_folder=cells_folder)
    settings["overall"]["max_time"] = FEEDBACK_FINAL_TIME_MIN - coupled.DT
    for substrate in settings["microenvironment_setup"]["substrates"]:
        if substrate["name"] == "glucose":
            substrate["initial_condition"] = FEEDBACK_SCARCITY_GLUCOSE_MM
    settings["medium_schedule"] = [
        {"time": FEEDBACK_RESTORATION_TIME_MIN, "substrate": "glucose",
         "action": "replace", "fraction": 1.0,
         "concentration": FEEDBACK_RESTORED_GLUCOSE_MM},
    ] if restoration else []
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype["motility"]["options"]["enabled"] = False
    if support_footprint:
        phenotype["metabolism"]["support_footprint"] = True
    phenotype["cycle"]["phase_transition_rates"][0]["value"] = FEEDBACK_CYCLE_RATE_PER_MIN
    if biomass_gate:
        phenotype["growth"] = {"biomass": {"half_response": FEEDBACK_BIOMASS_HALF,
                                           "power": 1.0}}
    else:
        phenotype.pop("growth", None)
    return settings


def build_tissue_settings(*, shared: bool = True, biomass_gate: bool = True,
                          pressure_gate: bool = True, volume_feedback: bool = True,
                          motility: bool = True, mechanics: bool = True,
                          memory: bool = True, restoration: bool = True,
                          support_footprint: bool = False,
                          cells_folder: str = ".", dx: float = 20.0) -> dict:
    """Combine moving/mechanical tissue with the biomass-gated restoration case."""
    settings = build_feedback_settings(shared=shared, biomass_gate=biomass_gate,
                                       volume_feedback=volume_feedback, memory=memory,
                                       restoration=restoration,
                                       support_footprint=support_footprint,
                                       cells_folder=cells_folder)
    settings["domain"].update(dx=dx, dy=dx, dz=dx)
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype["motility"].update(
        speed=TISSUE_MOTILITY_SPEED_UM_PER_MIN,
        persistence_time=TISSUE_PERSISTENCE_TIME_MIN,
        migration_bias=0.0,
        options={"enabled": motility, "use_2D": False})
    if mechanics:
        phenotype["mechanics"] = {
            "cell_cell_repulsion_strength": TISSUE_REPULSION,
            "cell_cell_adhesion_strength": TISSUE_ADHESION,
            "relative_maximum_adhesion_distance": TISSUE_RELATIVE_REACH,
        }
    else:
        phenotype["mechanics"] = {"cell_cell_repulsion_strength": 0,
                                  "cell_cell_adhesion_strength": 0}
    growth = {}
    if biomass_gate:
        growth["biomass"] = {"half_response": FEEDBACK_BIOMASS_HALF, "power": 1.0}
    if pressure_gate:
        growth["crowding"] = {"half_response": TISSUE_PRESSURE_HALF, "power": 1.0}
    if growth:
        phenotype["growth"] = growth
    else:
        phenotype.pop("growth", None)
    return settings


def run_native(directory: Path, *, shared: bool = True, volume_feedback: bool = True,
               memory: bool = True, resume: Path | None = None, checkpoint: Path | None = None,
               checkpoint_interval: float = 1.1, gpus: int | None = None,
               env: dict | None = None, cells_folder: Path | None = None,
               scenario: str = "stress", biomass_gate: bool = True,
               pressure_gate: bool = True, motility: bool = True, mechanics: bool = True,
               restoration: bool = True, capacity: int = 256,
               support_footprint: bool = False,
               dx: float | None = None, diffusion_dt: float | None = None,
               snapshot_interval: float | None = None, cells_text: str | None = None,
               executable: Path | None = None) -> subprocess.CompletedProcess:
    directory.mkdir(parents=True, exist_ok=True)
    folder = cells_folder if cells_folder is not None else directory
    folder.mkdir(parents=True, exist_ok=True)
    cells = folder / "cells.csv"
    initial_cells_text = cells_text if cells_text is not None else (
        TISSUE_CELLS_TEXT if scenario == "tissue" else
        FEEDBACK_CELLS_TEXT if scenario == "feedback" else CELLS_TEXT)
    cells.write_text(initial_cells_text)
    if scenario == "tissue":
        model = build_tissue_settings(shared=shared, biomass_gate=biomass_gate,
                                      pressure_gate=pressure_gate, volume_feedback=volume_feedback,
                                      motility=motility, mechanics=mechanics, memory=memory,
                                      restoration=restoration, support_footprint=support_footprint,
                                      cells_folder=folder, dx=20.0 if dx is None else dx)
        if diffusion_dt is not None:
            model["overall"].update(max_time=FEEDBACK_FINAL_TIME_MIN - diffusion_dt,
                                    dt_diffusion=diffusion_dt)
            model["save"]["full_data"]["interval"] = (
                diffusion_dt if snapshot_interval is None else snapshot_interval)
    elif scenario == "feedback":
        model = build_feedback_settings(shared=shared, biomass_gate=biomass_gate,
                                        volume_feedback=volume_feedback, memory=memory,
                                        restoration=restoration, cells_folder=folder)
    else:
        model = build_settings(shared=shared, volume_feedback=volume_feedback,
                               memory=memory, cells_folder=folder)
    validate_voxel_occupancy(model, initial_cells_text)
    model_path = directory / "model.yaml"
    model_path.write_text(yaml.safe_dump(model, sort_keys=False))
    command = [str(executable if executable is not None else ROOT / "project_gpu"),
               str(model_path), "--run-dir", str(directory / "run"),
               "--snapshots", "on", "--snapshot-format", "compact", "--capacity", str(capacity)]
    if checkpoint is not None:
        command += ["--checkpoint", str(checkpoint), "--checkpoint-interval", str(checkpoint_interval)]
    if resume is not None:
        command += ["--resume", str(resume)]
    if gpus is not None:
        command += ["--gpus", str(gpus)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120, env=env)


def snapshot_paths(directory: Path) -> list[Path]:
    return sorted((directory / "run").glob("output*.json"))


def in_mesh(snapshot: Snapshot, position) -> bool:
    bounds = snapshot.mesh.bounding_box
    return all(bounds[axis] <= float(position[axis]) <= bounds[axis + 3]
               for axis in range(3))


def voxel_coordinates(snapshot: Snapshot, position) -> tuple[int, int, int]:
    if not in_mesh(snapshot, position):
        raise ValueError("Position is outside the snapshot mesh")
    axes = snapshot.mesh.coordinates
    bounds = snapshot.mesh.bounding_box
    coordinates = []
    for axis, value, centers in zip(range(3), position, axes):
        if len(centers) == 1:
            index = 0
        else:
            spacing = (bounds[axis + 3] - bounds[axis]) / len(centers)
            index = int((float(value) - bounds[axis]) / spacing)
            index = min(max(index, 0), len(centers) - 1)
        coordinates.append(index)
    return tuple(coordinates)


def mesh_transition_events(frames: list[Snapshot]) -> dict:
    """Classify stable-ID transitions using mesh bounds, not clamping."""
    crossings = []
    exits = []
    reentries = []
    for before, after in zip(frames, frames[1:]):
        rows_before = {int(cell_id): row for row, cell_id in enumerate(before.cell_column("ID"))}
        for row_after, cell_id in enumerate(after.cell_column("ID")):
            cell_id = int(cell_id)
            if cell_id not in rows_before:
                continue
            row_before = rows_before[cell_id]
            source_position = before.cell_column("position")[row_before]
            target_position = after.cell_column("position")[row_after]
            source_inside = in_mesh(before, source_position)
            target_inside = in_mesh(after, target_position)
            event = {
                "ID": cell_id,
                "time_before_min": float(before.simulation_time),
                "time_after_min": float(after.simulation_time),
            }
            if source_inside and target_inside:
                source = voxel_coordinates(before, source_position)
                target = voxel_coordinates(after, target_position)
                if source != target:
                    crossings.append({**event, "from_voxel": list(source), "to_voxel": list(target)})
            elif source_inside and not target_inside:
                exits.append({**event, "from_voxel": list(voxel_coordinates(before, source_position))})
            elif not source_inside and target_inside:
                reentries.append({**event, "to_voxel": list(voxel_coordinates(after, target_position))})
    return {"crossings_by_id": crossings, "exits_by_id": exits, "reentries_by_id": reentries}


def crossings_by_id(frames: list[Snapshot]) -> list[dict]:
    return mesh_transition_events(frames)["crossings_by_id"]


def feedback_time_series(frames: list[Snapshot], initial_ids: set[int], *,
                         biomass_gate: bool) -> list[dict]:
    history = []
    previous_ids = set(initial_ids)
    for frame in frames:
        ids = [int(item) for item in frame.cell_column("ID")]
        new_ids = sorted(set(ids) - previous_ids)
        eligible = np.asarray([item in previous_ids for item in ids], dtype=bool)
        scale = frame.mesh.voxel_volume / 1000.0
        biomass = np.asarray(frame.cell_column("biomass_produced"), dtype=float)
        if biomass_gate:
            gate = [biomass_cycle_entry_rate(FEEDBACK_CYCLE_RATE_PER_MIN, value,
                                             FEEDBACK_BIOMASS_HALF)
                    for value in biomass[eligible]]
            activation = float(np.mean([item.biomass_activation for item in gate])) if gate else None
            rate = float(np.mean([item.cycle_entry_rate for item in gate])) if gate else None
        else:
            activation = None
            rate = None
        history.append({
            "time_min": float(frame.simulation_time),
            "cells": frame.cell_count,
            "new_ids": new_ids,
            "realized_divisions": len(new_ids),
            "eligible_preexisting_cells": int(np.sum(eligible)),
            "biomass_gate_enabled": biomass_gate,
            "configured_cycle_entry_rate_per_min": FEEDBACK_CYCLE_RATE_PER_MIN,
            "independent_gate_activation_mean_eligible": activation,
            "independent_gate_cycle_entry_rate_mean_per_min": rate,
            "glucose_field_fmol": float(np.sum(frame.substrate("glucose"))) * scale,
            "biomass_produced_sum_fmol_per_min": float(np.sum(biomass)),
            "mean_biomass_produced_fmol_per_min": float(np.mean(biomass)),
            "consumption_rate_sum_fmol_per_min": float(np.sum(frame.cell_column("metabolic_consumption_glucose"))),
            "max_hypoxia_memory": float(np.max(frame.cell_column("hypoxia_memory"))),
        })
        previous_ids = set(ids)
    return history


def feedback_summary(frames: list[Snapshot], initial_ids: set[int], *,
                     biomass_gate: bool) -> dict:
    final = frames[-1]
    ph = np.asarray(final.cell_column("extracellular_ph"), dtype=float)
    nonzero = ph[ph > 0]
    ids = np.asarray(final.cell_column("ID"), dtype=np.uint64)
    previous_ids = set(int(item) for item in frames[-2].cell_column("ID")) if len(frames) > 1 else set()
    newborn = np.asarray([int(item) not in previous_ids for item in ids])
    initial_value = np.isclose(ph, coupled.BUFFER_INITIAL_PH, rtol=0, atol=1e-6)
    lineage = final.lineage
    transitions = mesh_transition_events(frames)
    return {
        "frames": len(frames),
        "final_time_min": float(final.simulation_time),
        "cells": final.cell_count,
        "time_series": feedback_time_series(frames, initial_ids, biomass_gate=biomass_gate),
        "final_glucose_field_fmol": float(np.sum(final.substrate("glucose"))) *
            final.mesh.voxel_volume / 1000.0,
        "final_consumption_rate_sum_fmol_per_min": float(np.sum(final.cell_column("metabolic_consumption_glucose"))),
        "lineage_max_generation": int(np.max(lineage["generation"])),
        "lineage_nonroot_cells": int(np.sum(lineage["parent"] != np.uint64(2**64 - 1))),
        "ph_nonzero_readout_range": [float(nonzero.min()), float(nonzero.max())] if nonzero.size else None,
        "ph_unavailable_zero_cells": int(np.sum(ph == 0)),
        "ph_at_initial_reset_value_cells": int(np.sum(initial_value)),
        "ph_newborn_at_initial_reset_ids": [int(item) for item in ids[newborn & initial_value]],
        **transitions,
    }


def _voxel_field_value(frame: Snapshot, name: str, position) -> float:
    voxel = voxel_coordinates(frame, position)
    mesh = frame.mesh
    nx, ny, nz = (len(axis) for axis in mesh.coordinates)
    grid = np.asarray(frame.substrate(name), dtype=float).reshape(nz, ny, nx)
    ix, iy, iz = voxel
    return float(grid[iz, iy, ix])


def tissue_time_series(frames: list[Snapshot], initial_ids: set[int]) -> list[dict]:
    history = []
    previous_ids = set(initial_ids)
    scale = frames[0].mesh.voxel_volume / 1000.0
    dt = (float(frames[1].simulation_time) - float(frames[0].simulation_time)
          if len(frames) > 1 else coupled.DT)
    cumulative_consumption = 0.0
    cumulative_net_uptake = 0.0
    cumulative_acid = 0.0
    for frame in frames:
        ids = [int(item) for item in frame.cell_column("ID")]
        positions = frame.cell_column("position")
        inside_mask = np.asarray([in_mesh(frame, position) for position in positions], dtype=bool)
        new_ids = sorted(set(ids) - previous_ids)
        new_inside = [item for item, keep in zip(ids, inside_mask)
                      if keep and item not in previous_ids]
        biomass = np.asarray(frame.cell_column("biomass_produced"), dtype=float)
        pressure = np.asarray(frame.cell_column("pressure"), dtype=float)
        memory = np.asarray(frame.cell_column("hypoxia_memory"), dtype=float)
        glucose = np.asarray(frame.substrate("glucose"), dtype=float)
        oxygen = np.asarray(frame.substrate("oxygen"), dtype=float)
        local_glucose = [_voxel_field_value(frame, "glucose", pos)
                         for pos, keep in zip(positions, inside_mask) if keep]
        local_oxygen = [_voxel_field_value(frame, "oxygen", pos)
                        for pos, keep in zip(positions, inside_mask) if keep]
        cumulative_consumption += float(np.sum(frame.cell_column("metabolic_consumption_glucose"))) * dt
        cumulative_net_uptake += float(np.sum(frame.cell_column("metabolic_uptake_glucose"))) * dt
        cumulative_acid += float(np.sum(frame.cell_column("metabolic_release_acid"))) * dt
        pool = float(np.sum(
            np.asarray(frame.cell_column("intracellular_glucose"), dtype=float) *
            np.asarray(frame.cell_column("total_volume"), dtype=float) * 1e-3))
        history.append({
            "time_min": float(frame.simulation_time),
            "cells": frame.cell_count,
            "in_domain_cells": int(np.sum(inside_mask)),
            "outside_cells": int(np.sum(~inside_mask)),
            "new_ids": new_ids,
            "realized_divisions": len(new_ids),
            "in_domain_new_ids": sorted(new_inside),
            "glucose_field_fmol": float(np.sum(glucose)) * scale,
            "internal_glucose_pool_fmol": pool,
            "cumulative_consumption_fmol": cumulative_consumption,
            "cumulative_net_membrane_uptake_fmol": cumulative_net_uptake,
            "cumulative_acid_release_fmol": cumulative_acid,
            "glucose_field_range_mM": [float(glucose.min()), float(glucose.max())],
            "oxygen_field_range_mM": [float(oxygen.min()), float(oxygen.max())],
            "in_domain_local_glucose_range_mM": [min(local_glucose), max(local_glucose)]
                if local_glucose else None,
            "in_domain_local_oxygen_range_mM": [min(local_oxygen), max(local_oxygen)]
                if local_oxygen else None,
            "in_domain_mean_biomass_produced_fmol_per_min":
                float(np.mean(biomass[inside_mask])) if inside_mask.any() else None,
            "in_domain_max_pressure": float(np.max(pressure[inside_mask])) if inside_mask.any() else None,
            "in_domain_hypoxia_memory_range": [float(memory[inside_mask].min()),
                                               float(memory[inside_mask].max())]
                if inside_mask.any() else None,
        })
        previous_ids = set(ids)
    return history


def tissue_summary(frames: list[Snapshot], initial_ids: set[int], *,
                   initial_pool_fmol: float = 0.0) -> dict:
    final = frames[-1]
    scale = final.mesh.voxel_volume / 1000.0
    voxels = final.fields().shape[0]
    dt = (float(frames[1].simulation_time) - float(frames[0].simulation_time)
          if len(frames) > 1 else coupled.DT)
    initial_field = FEEDBACK_SCARCITY_GLUCOSE_MM * voxels * scale
    before = next(frame for frame in frames
                  if float(frame.simulation_time) == FEEDBACK_RESTORATION_TIME_MIN)
    addition = (FEEDBACK_RESTORED_GLUCOSE_MM * voxels * scale -
                float(np.sum(before.substrate("glucose"))) * scale)
    cumulative_consumption = 0.0
    cumulative_uptake = 0.0
    cumulative_acid = 0.0
    max_glucose_residual = 0.0
    max_acid_residual = 0.0
    max_surface_residual = 0.0
    initial_pool = initial_pool_fmol
    for frame in frames:
        cumulative_consumption += float(np.sum(frame.cell_column("metabolic_consumption_glucose"))) * dt
        cumulative_uptake += float(np.sum(frame.cell_column("metabolic_uptake_glucose"))) * dt
        cumulative_acid += float(np.sum(frame.cell_column("metabolic_release_acid"))) * dt
        field_amount = float(np.sum(frame.substrate("glucose"))) * scale
        pool = float(np.sum(
            np.asarray(frame.cell_column("intracellular_glucose"), dtype=float) *
            np.asarray(frame.cell_column("total_volume"), dtype=float) * 1e-3))
        event_total = addition if float(frame.simulation_time) >= FEEDBACK_RESTORATION_TIME_MIN + dt else 0.0
        max_glucose_residual = max(max_glucose_residual, abs(
            field_amount + pool + cumulative_consumption - (initial_field + event_total)))
        max_surface_residual = max(max_surface_residual, abs(
            cumulative_uptake - (pool - initial_pool + cumulative_consumption)))
        acid_amount = float(np.sum(frame.substrate("acid"))) * scale
        max_acid_residual = max(max_acid_residual, abs(acid_amount - cumulative_acid))
    positions = final.cell_column("position")
    inside = np.asarray([in_mesh(final, pos) for pos in positions], dtype=bool)
    ph = np.asarray(final.cell_column("extracellular_ph"), dtype=float)
    nonzero_ph = ph[(ph > 0) & inside]
    lineage = final.lineage
    return {
        "frames": len(frames),
        "final_time_min": float(final.simulation_time),
        "cells": final.cell_count,
        "in_domain_cells": int(np.sum(inside)),
        "outside_cells": int(np.sum(~inside)),
        "time_series": tissue_time_series(frames, initial_ids),
        "cumulative_consumption_fmol": cumulative_consumption,
        "cumulative_net_membrane_uptake_fmol": cumulative_uptake,
        "cumulative_acid_release_fmol": cumulative_acid,
        "glucose_budget": {
            "initial_field_fmol": initial_field,
            "restoration_addition_fmol": addition,
            "final_field_fmol": float(np.sum(final.substrate("glucose"))) * scale,
            "final_internal_pool_fmol": float(np.sum(
                np.asarray(final.cell_column("intracellular_glucose"), dtype=float) *
                np.asarray(final.cell_column("total_volume"), dtype=float) * 1e-3)),
            "cumulative_consumption_fmol": cumulative_consumption,
            "max_residual_fmol": max_glucose_residual,
            "max_surface_exchange_residual_fmol": max_surface_residual,
            "max_acid_residual_fmol": max_acid_residual,
        },
        "final_glucose_field_fmol": float(np.sum(final.substrate("glucose"))) * scale,
        "final_in_domain_mean_biomass_produced_fmol_per_min":
            float(np.mean(np.asarray(final.cell_column("biomass_produced"), dtype=float)[inside]))
            if inside.any() else None,
        "final_in_domain_max_pressure": float(np.max(
            np.asarray(final.cell_column("pressure"), dtype=float)[inside])) if inside.any() else None,
        "lineage_max_generation": int(np.max(lineage["generation"])),
        "lineage_nonroot_cells": int(np.sum(lineage["parent"] != np.uint64(2**64 - 1))),
        "ph_in_domain_readout_range": [float(nonzero_ph.min()), float(nonzero_ph.max())]
            if nonzero_ph.size else None,
        "ph_unavailable_zero_cells": int(np.sum(ph == 0)),
        **mesh_transition_events(frames),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--scenario", choices=("stress", "feedback", "tissue"), default="stress")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run_root = Path(tempfile.mkdtemp(prefix=f"run-{args.scenario}-", dir=args.output))
    print(f"Example output: {run_root}", flush=True)
    env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1")
    if args.scenario == "tissue":
        arms = {
            "combined": dict(shared=True, biomass_gate=True, pressure_gate=True,
                             volume_feedback=True, motility=True, mechanics=True),
            "static_gate": dict(shared=True, biomass_gate=True, pressure_gate=False,
                                volume_feedback=True, motility=False, mechanics=False),
            "moving_no_gate": dict(shared=True, biomass_gate=False, pressure_gate=False,
                                   volume_feedback=True, motility=True, mechanics=True),
            "no_pressure_gate": dict(shared=True, biomass_gate=True, pressure_gate=False,
                                     volume_feedback=True, motility=True, mechanics=True),
            "no_volume_feedback": dict(shared=True, biomass_gate=True, pressure_gate=True,
                                       volume_feedback=False, motility=True, mechanics=True),
            "combined_shared_off": dict(shared=False, biomass_gate=True, pressure_gate=True,
                                        volume_feedback=True, motility=True, mechanics=True),
        }
        capacity = TISSUE_CAPACITY
        assumptions = {**ASSUMPTIONS, **TISSUE_ASSUMPTIONS}
    elif args.scenario == "feedback":
        arms = {
            "gate": dict(shared=True, biomass_gate=True, volume_feedback=True),
            "no_gate": dict(shared=True, biomass_gate=False, volume_feedback=True),
            "gate_shared_off": dict(shared=False, biomass_gate=True, volume_feedback=True),
            "gate_no_restore": dict(shared=True, biomass_gate=True, volume_feedback=True,
                                    restoration=False),
            "gate_constant_volume": dict(shared=True, biomass_gate=True, volume_feedback=False),
            "no_gate_constant_volume": dict(shared=True, biomass_gate=False, volume_feedback=False),
        }
        capacity = FEEDBACK_CAPACITY
        assumptions = {**ASSUMPTIONS, **FEEDBACK_ASSUMPTIONS}
    else:
        arms = {
            "disabled": dict(shared=False),
            "shared": dict(shared=True),
            "no_volume_feedback": dict(shared=True, volume_feedback=False),
            "no_hypoxia_response": dict(shared=True, memory=False),
        }
        capacity = 256
        assumptions = ASSUMPTIONS
    results = {}
    for name, options in arms.items():
        directory = run_root / name
        process = run_native(directory, gpus=args.gpus, env=env,
                             cells_folder=run_root, capacity=capacity,
                             scenario=args.scenario, **options)
        if process.returncode != 0:
            raise SystemExit(process.stderr[-2000:] + process.stdout[-2000:])
        frames = [Snapshot(path) for path in snapshot_paths(directory)]
        if args.scenario == "tissue":
            initial = Snapshot(directory / "run/initial.json")
            initial_ids = set(int(item) for item in initial.cell_column("ID"))
            initial_pool = float(np.sum(
                np.asarray(initial.cell_column("intracellular_glucose"), dtype=float) *
                np.asarray(initial.cell_column("total_volume"), dtype=float) * 1e-3))
            results[name] = tissue_summary(frames, initial_ids, initial_pool_fmol=initial_pool)
            results[name]["sharing_diagnostics"] = [
                line for line in process.stderr.splitlines()
                if "CUDA hybrid " in line or "CUDA buffer_shared " in line]
        elif args.scenario == "feedback":
            initial = Snapshot(directory / "run/initial.json")
            initial_ids = set(int(item) for item in initial.cell_column("ID"))
            results[name] = feedback_summary(
                frames, initial_ids, biomass_gate=options.get("biomass_gate", True))
            results[name]["sharing_diagnostics"] = [
                line for line in process.stderr.splitlines()
                if "CUDA hybrid " in line or "CUDA buffer_shared " in line]
        else:
            final = frames[-1]
            ph = np.asarray(final.cell_column("extracellular_ph"), dtype=float)
            nonzero = ph[ph > 0]
            scale = final.mesh.voxel_volume / 1000.0
            ids = np.asarray(final.cell_column("ID"), dtype=np.uint64)
            previous_ids = (set(int(item) for item in frames[-2].cell_column("ID"))
                            if len(frames) > 1 else set())
            newborn = np.asarray([int(item) not in previous_ids for item in ids])
            initial = np.isclose(ph, coupled.BUFFER_INITIAL_PH, rtol=0, atol=1e-6)
            transitions = mesh_transition_events(frames)
            results[name] = {
                "frames": len(frames),
                "final_time_min": float(final.simulation_time),
                "cells": final.cell_count,
                "max_volume_um3": float(final.cell_column("total_volume").max()),
                "final_extracellular_glucose_fmol": float(np.sum(final.substrate("glucose"))) * scale,
                "final_glucose_consumption_rate_sum_fmol_per_min":
                    float(np.sum(final.cell_column("metabolic_consumption_glucose"))),
                "ph_nonzero_readout_range": [float(nonzero.min()), float(nonzero.max())]
                    if nonzero.size else None,
                "ph_unavailable_zero_cells": int(np.sum(ph == 0)),
                "ph_at_initial_reset_value_cells": int(np.sum(initial)),
                "ph_newborn_ids_since_previous_frame": [int(item) for item in ids[newborn]],
                "ph_newborn_at_initial_reset_ids": [int(item) for item in ids[newborn & initial]],
                **transitions,
            }
        (directory / "stdout.txt").write_text(process.stdout)
        (directory / "stderr.txt").write_text(process.stderr)
    manifest = {
        "assumptions": assumptions,
        "program_sha256": hashlib.sha256((ROOT / "project_gpu").read_bytes()).hexdigest(),
        "results": results,
    }
    (run_root / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
