"""Coupled finite-medium feedback reference: uptake -> biomass -> volume -> demand.

Two or more cells share one well-mixed medium voxel. Glucose crosses each cell
membrane by the explicit Eq. S8 backward-Euler step, intracellular consumption
is the realization that biosynthesis allocates between maintenance and biomass,
and realized biomass production can add cell volume at an explicit coefficient.
That volume changes membrane surface/capacity on the next step, closing a return
link to later uptake and the shared medium. No substrate is subtracted a second
time for biomass allocation: the field sees membrane exchange and intracellular
consumption through the existing membrane solve; biosynthesis is an allocation
of that realized consumption.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from examples.metabolism.biomass_volume import apply_biomass_volume, biomass_volume_increment
from examples.metabolism.biosynthesis import (
    BiomassStoichiometry,
    BiosynthesisModel,
    MaintenanceDemand,
    allocate_biomass,
)
from examples.metabolism.transport_step import membrane_step


@dataclass(frozen=True)
class FeedbackParameters:
    medium_volume_um3: float = 20_000.0
    cell_count: int = 2
    initial_glucose_mM: float = 0.5
    initial_internal_glucose_mM: float = 0.0
    kin: float = 83.4
    kout: float = 83.4
    uptake_max: float = 4.272
    uptake_km: float = 0.092
    volume_initial_um3: float = 1200.0
    nuclear_volume_um3: float = 400.0
    fluid_fraction: float = 0.7
    biomass_glucose_per_biomass: float = 1.0
    maintenance_glucose_rate: float = 0.0
    requested_biomass_rate: float = 0.5
    volume_per_biomass_fmol: float = 500.0
    volume_feedback: bool = True
    biosynthesis_enabled: bool = True

    def __post_init__(self) -> None:
        for name in ("medium_volume_um3", "kin", "kout", "uptake_max", "uptake_km",
                     "volume_initial_um3", "nuclear_volume_um3", "biomass_glucose_per_biomass"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.volume_per_biomass_fmol < 0 or not math.isfinite(self.volume_per_biomass_fmol):
            raise ValueError("volume_per_biomass_fmol must be finite and nonnegative")
        if not 0 < self.fluid_fraction <= 1:
            raise ValueError("fluid_fraction must be in (0, 1]")
        if not 0 < self.nuclear_volume_um3 < self.volume_initial_um3:
            raise ValueError("nuclear_volume_um3 must be within initial cell volume")
        if not isinstance(self.cell_count, int) or self.cell_count <= 0:
            raise ValueError("cell_count must be a positive integer")
        if self.initial_glucose_mM < 0 or self.initial_internal_glucose_mM < 0:
            raise ValueError("initial glucose concentrations must be nonnegative")


def _initial_cells(params: FeedbackParameters):
    total = params.volume_initial_um3
    nuclear = params.nuclear_volume_um3
    cytoplasmic = total - nuclear
    fluid = params.fluid_fraction * total
    nuclear_fluid = (nuclear / total) * fluid
    cytoplasmic_fluid = fluid - nuclear_fluid
    cytoplasmic_solid = cytoplasmic - cytoplasmic_fluid
    amounts = [params.initial_internal_glucose_mM * total * 1e-3] * params.cell_count
    cells = [{
        "total": total, "fluid": fluid, "nuclear": nuclear,
        "cytoplasmic": cytoplasmic, "cytoplasmic_fluid": cytoplasmic_fluid,
        "cytoplasmic_solid": cytoplasmic_solid, "fluid_fraction": params.fluid_fraction,
    } for _ in range(params.cell_count)]
    return cells, amounts


def simulate_volume_feedback(params: FeedbackParameters, dt: float, steps: int) -> list[dict]:
    """Run the coupled well-mixed reference and return one row per diffusion step."""
    if dt <= 0 or steps <= 0:
        raise ValueError("dt and steps must be positive")
    cells, internal = _initial_cells(params)
    external = params.initial_glucose_mM
    glucose_model = BiosynthesisModel(
        stoichiometry=[BiomassStoichiometry(substrate="glucose",
                                            coefficient=params.biomass_glucose_per_biomass)],
        maintenance=([MaintenanceDemand(substrate="glucose", rate=params.maintenance_glucose_rate)]
                     if params.maintenance_glucose_rate > 0 else []),
        requested_biomass_rate=params.requested_biomass_rate,
    )
    per_fmol = 1000.0 / params.medium_volume_um3
    rows = []
    for index in range(steps):
        volumes = [cell["total"] for cell in cells]
        new_external, xs, fluxes, consumptions = membrane_step(
            external, internal, volumes, kin=params.kin, kout=params.kout,
            uptake_max=[params.uptake_max] * params.cell_count,
            half_saturation=params.uptake_km, dt=dt,
            concentration_per_fmol=per_fmol)
        internal = [x * volume * 1e-3 for x, volume in zip(xs, volumes)]
        biomass_rows = []
        if params.biosynthesis_enabled:
            for i in range(params.cell_count):
                allocation = allocate_biomass(glucose_model, {"glucose": consumptions[i]})
                increment = (biomass_volume_increment(
                    allocation.biomass_produced, params.volume_per_biomass_fmol, dt)
                    if params.volume_feedback else 0.0)
                if increment > 0:
                    updated = apply_biomass_volume(
                        cells[i]["total"], cells[i]["fluid"], cells[i]["nuclear"],
                        cells[i]["cytoplasmic"], cells[i]["cytoplasmic_fluid"],
                        cells[i]["cytoplasmic_solid"], increment)
                    cells[i] = {
                        "total": updated.total_volume, "fluid": updated.fluid_volume,
                        "nuclear": updated.nuclear_volume,
                        "cytoplasmic": updated.cytoplasmic_volume,
                        "cytoplasmic_fluid": updated.cytoplasmic_fluid,
                        "cytoplasmic_solid": updated.cytoplasmic_solid,
                        "fluid_fraction": updated.fluid_fraction,
                        "radius": updated.radius, "surface_area": updated.surface_area,
                    }
                else:
                    fraction = cells[i]["fluid"] / cells[i]["total"]
                    radius = (cells[i]["total"] / 4.188790204786391) ** (1.0 / 3.0)
                    cells[i]["fluid_fraction"] = fraction
                    cells[i]["radius"] = radius
                    cells[i]["surface_area"] = 3.0 * cells[i]["total"] / radius
                biomass_rows.append({
                    "biomass_produced": allocation.biomass_produced,
                    "maintenance_satisfied": 1.0 if allocation.maintenance_satisfied else 0.0,
                    "maintenance_shortfall": sum(allocation.maintenance_shortfall.values()),
                    "unallocated_glucose": sum(allocation.leftover.values()),
                })
        else:
            for i in range(params.cell_count):
                fraction = cells[i]["fluid"] / cells[i]["total"]
                radius = (cells[i]["total"] / 4.188790204786391) ** (1.0 / 3.0)
                cells[i]["fluid_fraction"] = fraction
                cells[i]["radius"] = radius
                cells[i]["surface_area"] = 3.0 * cells[i]["total"] / radius
                biomass_rows.append({
                    "biomass_produced": 0.0, "maintenance_satisfied": 0.0,
                    "maintenance_shortfall": 0.0, "unallocated_glucose": consumptions[i],
                })
        external = new_external
        rows.append({
            "time_min": (index + 1) * dt,
            "glucose_mM": external,
            "total_volume_um3": [cell["total"] for cell in cells],
            "fluid_fraction": [cell["fluid_fraction"] for cell in cells],
            "radius_um": [cell["radius"] for cell in cells],
            "intracellular_glucose_mM": [amount / (cell["total"] * 1e-3)
                                          for amount, cell in zip(internal, cells)],
            "uptake_fmol_per_cell_min": fluxes,
            "consumption_fmol_per_cell_min": consumptions,
            "biomass_produced": [item["biomass_produced"] for item in biomass_rows],
            "maintenance_satisfied": [item["maintenance_satisfied"] for item in biomass_rows],
            "maintenance_shortfall": [item["maintenance_shortfall"] for item in biomass_rows],
            "unallocated_glucose": [item["unallocated_glucose"] for item in biomass_rows],
        })
    return rows


def mass_budget(rows: list[dict], params: FeedbackParameters, dt: float) -> dict:
    """Reconcile medium + intracellular glucose with cumulative membrane exchange."""
    initial_external = params.initial_glucose_mM * params.medium_volume_um3 / 1000.0
    initial_internal = (params.initial_internal_glucose_mM * params.volume_initial_um3 * 1e-3
                        * params.cell_count)
    final_external = rows[-1]["glucose_mM"] * params.medium_volume_um3 / 1000.0
    final_internal = sum(
        rows[-1]["intracellular_glucose_mM"][i] * rows[-1]["total_volume_um3"][i] * 1e-3
        for i in range(params.cell_count))
    exchange = sum(sum(row["uptake_fmol_per_cell_min"]) * dt for row in rows)
    consumption = sum(sum(row["consumption_fmol_per_cell_min"]) * dt for row in rows)
    allocated = sum(
        (params.maintenance_glucose_rate * dt if row["maintenance_satisfied"][i] else 0.0)
        + row["biomass_produced"][i] * params.biomass_glucose_per_biomass * dt
        for row in rows for i in range(params.cell_count)) if params.biosynthesis_enabled else 0.0
    return {
        "initial_fmol": initial_external + initial_internal,
        "final_external_fmol": final_external,
        "final_internal_fmol": final_internal,
        "cumulative_exchange_fmol": exchange,
        "cumulative_consumption_fmol": consumption,
        "allocation_to_maintenance_and_biomass_fmol": allocated,
        "mass_residual_fmol": (initial_external + initial_internal - final_external - final_internal
                               - consumption),
        "field_exchange_residual_fmol": (
            initial_external - final_external
            - sum(sum(row["uptake_fmol_per_cell_min"]) for row in rows) * dt),
    }
