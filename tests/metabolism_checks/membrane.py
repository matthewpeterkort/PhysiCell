"""Reference mass-transfer functions for reversible membrane exchange.

The flux uses surface scaling V^(2/3) with mass-transfer coefficients in
micron/min and concentrations in mM (1 mM = 1e-3 fmol/micron^3). All volumes,
capacities, rates and times are explicit caller inputs.
"""

from __future__ import annotations

from math import log
from pathlib import Path

import yaml
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

CELL_VOLUME_UM3 = 1000.0
MEDIUM_PER_CELL_UM3 = 10000.0
INITIAL_MM = 1.0
UPTAKE_MAX = 4.0
UPTAKE_KM = 0.5
MEMBRANE_KIN = 80.0
MEMBRANE_KOUT = 60.0
NATIVE_DT_MIN = 0.25
NATIVE_DURATION_MIN = 1.25
NATIVE_WELL_MIXED_CELLS = 4


def membrane_flux(outside: float, inside: float, kin: float, kout: float,
                  volume_um3: float = CELL_VOLUME_UM3) -> float:
    surface = volume_um3 ** (2.0 / 3.0)
    return 1e-3 * surface * (kin * outside - kout * inside)


def membrane_remaining_s8(initial: float, maximum: float, half: float, kin: float, kout: float, *,
                          volume_um3: float, medium_fmol_per_mM: float,
                          time: float = NATIVE_DURATION_MIN) -> float:
    cell_fmol_per_mM = volume_um3 * 1e-3

    def rate(_t, state):
        outside, inside = state
        flux = membrane_flux(outside, inside, kin, kout, volume_um3)
        consumption = maximum * inside / (half + inside) if inside > 0 else 0.0
        return [-flux / medium_fmol_per_mM, (flux - consumption) / cell_fmol_per_mM]

    solution = solve_ivp(rate, [0.0, time], [initial, 0.0], method="BDF", rtol=1e-8, atol=1e-10)
    return float(solution.y[0, -1])


def direct_remaining(initial: float, *, maximum: float, half: float,
                     medium_fmol_per_mM: float, time: float = NATIVE_DURATION_MIN) -> float:
    demand = maximum * time / medium_fmol_per_mM

    def residual(concentration: float) -> float:
        return initial - concentration + half * log(initial / concentration) - demand

    return brentq(residual, 1e-12, initial)


def native_well_mixed_settings(*, shared: bool, folder: str = ".", filename: str = "cells.csv",
                               cells: int = NATIVE_WELL_MIXED_CELLS) -> dict:
    """Build a one-voxel synthetic native model with four equivalent cells."""
    model = yaml.safe_load((Path(__file__).resolve().parents[2] / "examples/metabolism/model.yaml").read_text())
    width = 100.0
    depth = cells * MEDIUM_PER_CELL_UM3 / width ** 2
    model["domain"].update(x_min=-width / 2, x_max=width / 2,
                           y_min=-width / 2, y_max=width / 2,
                           z_min=-depth / 2, z_max=depth / 2,
                           dx=width, dy=width, dz=depth, use_2D=True)
    model["overall"].update(max_time=NATIVE_DURATION_MIN - NATIVE_DT_MIN,
                            time_units="min", space_units="micron",
                            dt_diffusion=NATIVE_DT_MIN, dt_phenotype=1.0, dt_mechanics=1.0)
    model["save"] = {"folder": "output/membrane-native",
                     "full_data": {"interval": NATIVE_DURATION_MIN, "enable": True}}
    model["options"] = {"random_seed": 17, "disable_automated_spring_adhesions": True}
    fields = model["microenvironment_setup"]["substrates"]
    fields.clear()
    fields.append({"name": "glucose", "units": "mM", "initial_condition": INITIAL_MM,
                   "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0}})
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["cycle"] = {"code": 5, "phase_transition_rates": [
        {"start_index": 0, "end_index": 0, "fixed_duration": False, "value": 0}]}
    phenotype["death"] = [{"code": 100, "name": "apoptosis", "death_rate": 0},
                          {"code": 101, "name": "necrosis", "death_rate": 0}]
    phenotype["volume"] = {"total": CELL_VOLUME_UM3, "nuclear": 300.0,
                           "fluid_fraction": 0.7, "fluid_change_rate": 0,
                           "cytoplasmic_biomass_change_rate": 0,
                           "nuclear_biomass_change_rate": 0, "calcification_rate": 0}
    phenotype["motility"] = {"options": {"enabled": False, "use_2D": True}}
    phenotype["mechanics"] = {"cell_cell_repulsion_strength": 0,
                              "cell_cell_adhesion_strength": 0}
    metabolism = {
        "uptake": [{"substrate": "glucose", "max_rate": UPTAKE_MAX,
                    "half_saturation": UPTAKE_KM}],
        "membrane": [{"substrate": "glucose", "kin": MEMBRANE_KIN,
                      "kout": MEMBRANE_KOUT, "initial_concentration": 0.0}],
    }
    if shared:
        metabolism["share_voxel_response"] = True
    phenotype["metabolism"] = metabolism
    model["initial_conditions"] = {"cell_positions": {
        "enabled": True, "type": "csv", "folder": folder, "filename": filename}}
    model["user_parameters"]["number_of_cells"]["value"] = 0
    return model
