"""Explicit numerical integration fixture for coupled metabolism.

Two cells share one voxel with saturable glucose/oxygen/glutamine uptake,
glucose->lactate glycolysis with oxygen-memory factors, glutamine->glutamate
conversion, and hypoxia memory. The voxel volume is 20,000 um^3 (0.02 nL) and
concentrations are in mM. Cell labels and historic coefficients are retained
fixture inputs, not healthy or universal defaults; see examples/metabolism/README.md
for equation attribution.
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from physicell import Snapshot

from metabolism_checks.biosynthesis import (
    BiomassStoichiometry,
    BiosynthesisModel,
    MaintenanceDemand,
    allocate_biomass,
)
from metabolism_checks.buffer import equilibrium_ph
from metabolism_checks.carbon_entry import (
    CarbonNetwork,
    carbon_entry_step,
)
from metabolism_checks.carbon_entry import (
    CarbonReaction as CarbonEntryReaction,
)
from metabolism_checks.carbon_entry import (
    CarbonSpecies as CarbonEntrySpecies,
)
from metabolism_checks.fatty_acid_exchange import allocate_oxidation
from metabolism_checks.lactate_exchange import membrane_step
from metabolism_checks.respiration import atp_production_rate

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent
BASE = ROOT / "examples/metabolism/model.yaml"
CELLS = FIXTURES / "coupled_cells.csv"
DEFAULT_OUTPUT = ROOT / "output/tumor-biology/coupled-switch"
FREEZE = FIXTURES / "coupled_switch_freeze.json"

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
ATP_P_TO_O2 = 5.45
ATP_LEAK_WEIGHT = 0.1
ATP_LINKED_FRACTION = 0.7
ATP_LEAK_FRACTION = 0.2
ATP_GLYCOLYTIC_PER_LACTATE = 1.0
ACID_EQUIVALENTS_YIELD = 0.8
BUFFER_INITIAL_PH = 7.4
BUFFER_WATER_PKW = 13.62
BUFFER_COMPONENTS = (
    {"name": "HEPES", "kind": "closed", "pka": 7.3, "total_mM": 10.0, "co2_mM": 0.0},
    {"name": "CO2", "kind": "open_co2", "pka": 6.15, "total_mM": 0.0, "co2_mM": 1.2},
)
BIOSYNTHESIS_STOICHIOMETRY = (("glucose", 1.0), ("glutamine", 0.5))
BIOSYNTHESIS_MAINTENANCE = (("glucose", 0.02),)
BIOSYNTHESIS_REQUESTED_RATE = 2.0
LACTATE_INITIAL = 2.0
LACTATE_UPTAKE_MAX = 2.0
LACTATE_UPTAKE_KM = 1.0
LACTATE_MEMBRANE_KIN = 83.4
LACTATE_MEMBRANE_KOUT = 41.7
LACTATE_MEMBRANE_INITIAL = 5.0
LACTATE_OXIDATION_YIELD = 0.5
FATTY_ACID_INITIAL = 2.0
FATTY_ACID_UPTAKE_MAX = 0.1
FATTY_ACID_UPTAKE_KM = 1.0
FATTY_ACID_MEMBRANE_KIN = 83.4
FATTY_ACID_MEMBRANE_KOUT = 41.7
FATTY_ACID_MEMBRANE_INITIAL = 5.0
FATTY_ACID_PRODUCT_YIELD = 0.5
FATTY_ACID_O2_PER = 2.0
STORED_CARBON_INITIAL = 0.0
STORED_CARBON_UPTAKE_MAX = 1e-6
STORED_CARBON_UPTAKE_KM = 1.0
STORED_CARBON_MEMBRANE_INITIAL = 0.0
STORED_CARBON_PER_GLUCOSE = 6.0
CARBON_ENTRY_REQUESTED_RATE = 0.25
GLYCOLYSIS_ACID_PER_LACTATE = 1.0

def build_settings(case: str = "full") -> dict:
    if case not in {"full", "no_conversion", "no_glycolysis", "no_memory", "membrane",
                    "membrane_assay", "membrane_buffer", "membrane_biosynthesis",
                    "membrane_lactate", "membrane_fatty_acid", "membrane_carbon_entry",
                    "membrane_glycolysis_acid"}:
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
    buffer_case = case in {"membrane_buffer", "membrane_biosynthesis", "membrane_lactate",
                           "membrane_fatty_acid", "membrane_carbon_entry",
                           "membrane_glycolysis_acid"}
    biosynthesis_case = case in {"membrane_biosynthesis", "membrane_lactate",
                                 "membrane_fatty_acid", "membrane_carbon_entry",
                                 "membrane_glycolysis_acid"}
    lactate_case = case in {"membrane_lactate", "membrane_carbon_entry",
                            "membrane_glycolysis_acid"}
    fatty_acid_case = case == "membrane_fatty_acid"
    carbon_entry_case = case == "membrane_carbon_entry"
    glycolysis_acid_case = case == "membrane_glycolysis_acid"
    if buffer_case:
        settings["microenvironment_setup"]["substrates"].append(
            {"name": "acid", "units": "mM", "initial_condition": 0.0,
             "physical_parameter_set": protocol})
    if lactate_case:
        settings["microenvironment_setup"]["substrates"].append(
            {"name": "oxidized", "units": "mM", "initial_condition": 0.0,
             "physical_parameter_set": protocol})
        settings["microenvironment_setup"]["substrates"][2]["initial_condition"] = LACTATE_INITIAL
    if fatty_acid_case:
        settings["microenvironment_setup"]["substrates"].append(
            {"name": "palmitate", "units": "mM", "initial_condition": FATTY_ACID_INITIAL,
             "physical_parameter_set": protocol})
        settings["microenvironment_setup"]["substrates"].append(
            {"name": "lipid_product", "units": "mM", "initial_condition": 0.0,
             "physical_parameter_set": protocol})
    if carbon_entry_case:
        settings["microenvironment_setup"]["substrates"].append(
            {"name": "stored_carbon", "units": "mM", "initial_condition": STORED_CARBON_INITIAL,
             "physical_parameter_set": protocol})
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
    if lactate_case:
        uptake.append({"substrate": "lactate", "max_rate": LACTATE_UPTAKE_MAX,
                       "half_saturation": LACTATE_UPTAKE_KM})
    if fatty_acid_case:
        uptake.append({"substrate": "palmitate", "max_rate": FATTY_ACID_UPTAKE_MAX,
                       "half_saturation": FATTY_ACID_UPTAKE_KM})
    if carbon_entry_case:
        uptake.append({"substrate": "stored_carbon", "max_rate": STORED_CARBON_UPTAKE_MAX,
                       "half_saturation": STORED_CARBON_UPTAKE_KM})
    metabolism: dict = {"uptake": uptake}
    memory = case != "no_memory"
    if memory:
        uptake[1]["hypoxic_uptake_factor"] = OXYGEN_HYPOXIC_FACTOR
        cell["phenotype"]["adaptation"] = {"oxygen": "oxygen", "threshold": HYPOXIA_THRESHOLD,
                                           "induction_time": INDUCTION_TIME, "recovery_time": RECOVERY_TIME, "initial": 0}
    if memory:
        uptake[0]["hypoxic_uptake_factor"] = HYPOXIC_GLUCOSE_FACTOR
    glycolysis = case != "no_glycolysis"
    if glycolysis:
        pathway = {"glucose": "glucose", "lactate": "lactate",
                   "lactate_per_glucose": LACTATE_PER_GLUCOSE}
        if memory:
            pathway.update(hypoxic_lactate_per_glucose=HYPOXIC_LACTATE_PER_GLUCOSE)
        if glycolysis_acid_case:
            pathway.update(acid="acid", acid_per_lactate=GLYCOLYSIS_ACID_PER_LACTATE)
        metabolism["glycolysis"] = pathway
    if case != "no_conversion":
        metabolism["conversions"] = [{"substrate": "glutamine", "product": "glutamate",
                                      "yield_per_uptake": GLUTAMATE_YIELD}]
    if lactate_case:
        metabolism.setdefault("conversions", []).append({
            "substrate": "lactate", "product": "oxidized", "yield_per_uptake": LACTATE_OXIDATION_YIELD})
    membrane_case = case in {"membrane", "membrane_assay", "membrane_buffer",
                             "membrane_biosynthesis", "membrane_lactate", "membrane_fatty_acid",
                             "membrane_carbon_entry", "membrane_glycolysis_acid"}
    atp_case = case in {"membrane", "membrane_assay", "membrane_buffer",
                        "membrane_biosynthesis", "membrane_lactate", "membrane_fatty_acid",
                        "membrane_carbon_entry", "membrane_glycolysis_acid"}
    assay_case = case in {"membrane_assay", "membrane_buffer",
                          "membrane_biosynthesis", "membrane_lactate", "membrane_fatty_acid",
                          "membrane_carbon_entry", "membrane_glycolysis_acid"}
    if membrane_case:
        metabolism["membrane"] = [{"substrate": "glucose", "kin": MEMBRANE_KIN,
                                   "kout": MEMBRANE_KOUT, "initial_concentration": MEMBRANE_INITIAL}]
    if lactate_case:
        metabolism["membrane"].append({"substrate": "lactate", "kin": LACTATE_MEMBRANE_KIN,
                                       "kout": LACTATE_MEMBRANE_KOUT,
                                       "initial_concentration": LACTATE_MEMBRANE_INITIAL})
    if fatty_acid_case:
        metabolism["membrane"].append({"substrate": "palmitate", "kin": FATTY_ACID_MEMBRANE_KIN,
                                       "kout": FATTY_ACID_MEMBRANE_KOUT,
                                       "initial_concentration": FATTY_ACID_MEMBRANE_INITIAL})
    if carbon_entry_case:
        metabolism["membrane"].append({"substrate": "stored_carbon", "kin": MEMBRANE_KIN,
                                       "kout": MEMBRANE_KOUT,
                                       "initial_concentration": STORED_CARBON_MEMBRANE_INITIAL})
    if fatty_acid_case:
        metabolism["oxidation"] = {
            "substrate": "palmitate", "oxygen": "oxygen", "product": "lipid_product",
            "oxygen_per_substrate": FATTY_ACID_O2_PER,
            "product_per_substrate": FATTY_ACID_PRODUCT_YIELD,
        }
    if carbon_entry_case:
        metabolism["carbon_entry"] = {
            "species": [
                {"substrate": "glucose", "carbon_atoms": 6},
                {"substrate": "stored_carbon", "carbon_atoms": 1},
            ],
            "reactions": [{
                "name": "stored_carbon_synthesis",
                "inputs": [{"substrate": "glucose", "coefficient": 1.0}],
                "outputs": [{"substrate": "stored_carbon", "coefficient": STORED_CARBON_PER_GLUCOSE}],
                "requested_rate": CARBON_ENTRY_REQUESTED_RATE,
            }],
        }
    if atp_case:
        metabolism["atp"] = {
            "oxygen": "oxygen", "lactate": "lactate",
            "p_to_o2": ATP_P_TO_O2, "leak_weight": ATP_LEAK_WEIGHT,
            "atp_linked_fraction": ATP_LINKED_FRACTION, "leak_fraction": ATP_LEAK_FRACTION,
            "glycolytic_atp_per_lactate": ATP_GLYCOLYTIC_PER_LACTATE,
        }
    if buffer_case:
        if not glycolysis_acid_case:
            metabolism.setdefault("conversions", []).append({
                "substrate": "glucose", "product": "acid", "yield_per_uptake": ACID_EQUIVALENTS_YIELD})
        settings["buffer_model"] = {
            "acid_field": "acid", "initial_ph": BUFFER_INITIAL_PH,
            "water_p_kw": BUFFER_WATER_PKW,
            "components": [dict(component) for component in BUFFER_COMPONENTS],
        }
    if biosynthesis_case:
        metabolism["biosynthesis"] = {
            "stoichiometry": [{"substrate": name, "coefficient": coefficient}
                              for name, coefficient in BIOSYNTHESIS_STOICHIOMETRY],
            "maintenance": [{"substrate": name, "rate": rate}
                            for name, rate in BIOSYNTHESIS_MAINTENANCE],
            "requested_biomass_rate": BIOSYNTHESIS_REQUESTED_RATE,
        }
    cell["phenotype"]["metabolism"] = metabolism
    if assay_case:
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
    membrane_case = case in {"membrane", "membrane_assay", "membrane_buffer",
                             "membrane_biosynthesis", "membrane_lactate", "membrane_fatty_acid",
                             "membrane_carbon_entry", "membrane_glycolysis_acid"}
    atp_case = case in {"membrane", "membrane_assay", "membrane_buffer",
                        "membrane_biosynthesis", "membrane_lactate", "membrane_fatty_acid",
                        "membrane_carbon_entry", "membrane_glycolysis_acid"}
    buffer_case = case in {"membrane_buffer", "membrane_biosynthesis", "membrane_lactate",
                           "membrane_fatty_acid", "membrane_carbon_entry",
                           "membrane_glycolysis_acid"}
    biosynthesis_case = case in {"membrane_biosynthesis", "membrane_lactate",
                                 "membrane_fatty_acid", "membrane_carbon_entry",
                                 "membrane_glycolysis_acid"}
    lactate_case = case in {"membrane_lactate", "membrane_carbon_entry",
                            "membrane_glycolysis_acid"}
    fatty_acid_case = case == "membrane_fatty_acid"
    carbon_entry_case = case == "membrane_carbon_entry"
    glycolysis_acid_case = case == "membrane_glycolysis_acid"
    initial_fields = dict(INITIAL)
    if buffer_case:
        initial_fields["acid"] = 0.0
    if lactate_case:
        initial_fields["lactate"] = LACTATE_INITIAL
        initial_fields["oxidized"] = 0.0
    if fatty_acid_case:
        initial_fields["palmitate"] = FATTY_ACID_INITIAL
        initial_fields["lipid_product"] = 0.0
    if carbon_entry_case:
        initial_fields["stored_carbon"] = STORED_CARBON_INITIAL
    fields = dict(initial_fields)
    memory = [0.0] * CELL_COUNT
    intracellular_glucose = [MEMBRANE_INITIAL * MEMBRANE_CELL_VOLUME_UM3 * 1e-3] * CELL_COUNT
    intracellular_lactate = [LACTATE_MEMBRANE_INITIAL * MEMBRANE_CELL_VOLUME_UM3 * 1e-3] * CELL_COUNT
    lactate_net = [0.0] * CELL_COUNT
    lactate_consumption = [0.0] * CELL_COUNT
    intracellular_palmitate = [FATTY_ACID_MEMBRANE_INITIAL * MEMBRANE_CELL_VOLUME_UM3 * 1e-3] * CELL_COUNT
    stored_carbon_net = [0.0] * CELL_COUNT
    intracellular_stored_carbon = [STORED_CARBON_MEMBRANE_INITIAL * MEMBRANE_CELL_VOLUME_UM3 * 1e-3] * CELL_COUNT
    carbon_entry_network = CarbonNetwork(
        species={"glucose": CarbonEntrySpecies("glucose", 6),
                 "stored_carbon": CarbonEntrySpecies("stored_carbon", 1)},
        reactions=(CarbonEntryReaction(
            "stored_carbon_synthesis", {"glucose": 1.0},
            {"stored_carbon": STORED_CARBON_PER_GLUCOSE}),),
    ) if carbon_entry_case else None
    palmitate_net = [0.0] * CELL_COUNT
    palmitate_oxidation = [0.0] * CELL_COUNT
    lipid_product_release = [0.0] * CELL_COUNT
    fatty_acid_oxygen_demand = [0.0] * CELL_COUNT
    cumulative = {name: 0.0 for name in fields}
    cumulative_event = dict.fromkeys(cumulative, 0.0)
    medium_schedule = settings.get("medium_schedule", [])
    biosynthesis_model = BiosynthesisModel(
        stoichiometry=[BiomassStoichiometry(substrate=name, coefficient=coefficient)
                       for name, coefficient in BIOSYNTHESIS_STOICHIOMETRY],
        maintenance=[MaintenanceDemand(substrate=name, rate=rate)
                     for name, rate in BIOSYNTHESIS_MAINTENANCE],
        requested_biomass_rate=BIOSYNTHESIS_REQUESTED_RATE,
    ) if biosynthesis_case else None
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
        rates = {name: [0.0] * CELL_COUNT for name in fields}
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
        if lactate_case:
            lactate_external, lactate_xs, lactate_net, lactate_consumption = membrane_step(
                fields["lactate"], intracellular_lactate,
                [MEMBRANE_CELL_VOLUME_UM3] * CELL_COUNT,
                kin=LACTATE_MEMBRANE_KIN, kout=LACTATE_MEMBRANE_KOUT,
                uptake_max=[LACTATE_UPTAKE_MAX] * CELL_COUNT,
                half_saturation=LACTATE_UPTAKE_KM, dt=DT,
                concentration_per_fmol=per_fmol)
            fields["lactate"] = lactate_external
            intracellular_lactate = [x * volume * 1e-3 for x, volume in
                                     zip(lactate_xs, [MEMBRANE_CELL_VOLUME_UM3] * CELL_COUNT)]
            cumulative["lactate"] += sum(lactate_net) * DT
        if carbon_entry_case:
            stored_external, stored_xs, stored_carbon_net, _ = _membrane_glucose_step(
                fields["stored_carbon"], intracellular_stored_carbon,
                [MEMBRANE_CELL_VOLUME_UM3] * CELL_COUNT,
                [STORED_CARBON_UPTAKE_MAX] * CELL_COUNT,
                STORED_CARBON_UPTAKE_KM, DT, per_fmol)
            fields["stored_carbon"] = stored_external
            intracellular_stored_carbon = [x * MEMBRANE_CELL_VOLUME_UM3 * 1e-3 for x in stored_xs]
            cumulative["stored_carbon"] += sum(stored_carbon_net) * DT
            entry = carbon_entry_step(
                carbon_entry_network,
                {"glucose": sum(intracellular_glucose) / CELL_COUNT,
                 "stored_carbon": sum(intracellular_stored_carbon) / CELL_COUNT},
                {"stored_carbon_synthesis": CARBON_ENTRY_REQUESTED_RATE}, DT)
            # Both coupled cells are identical, so apply the same finite-dt step per cell.
            intracellular_glucose = [entry.leftover["glucose"]] * CELL_COUNT
            intracellular_stored_carbon = [entry.leftover["stored_carbon"]] * CELL_COUNT
        if fatty_acid_case:
            palmitate_external, palmitate_xs, palmitate_net, _ = membrane_step(
                fields["palmitate"], intracellular_palmitate,
                [MEMBRANE_CELL_VOLUME_UM3] * CELL_COUNT,
                kin=FATTY_ACID_MEMBRANE_KIN, kout=FATTY_ACID_MEMBRANE_KOUT,
                uptake_max=[0.0] * CELL_COUNT,
                half_saturation=FATTY_ACID_UPTAKE_KM, dt=DT,
                concentration_per_fmol=per_fmol)
            fields["palmitate"] = palmitate_external
            intracellular_palmitate = [x * MEMBRANE_CELL_VOLUME_UM3 * 1e-3 for x in palmitate_xs]
            palmitate_oxidation = []
            lipid_product_release = []
            fatty_acid_oxygen_demand = []
            for i in range(CELL_COUNT):
                oxidation = allocate_oxidation(
                    intracellular_palmitate[i], MEMBRANE_CELL_VOLUME_UM3,
                    max_rate=FATTY_ACID_UPTAKE_MAX, half_saturation=FATTY_ACID_UPTAKE_KM,
                    oxygen_amount_fmol=fields["oxygen"] * VOLUME_UM3 / 1000.0,
                    oxygen_per_substrate=FATTY_ACID_O2_PER,
                    product_per_substrate=FATTY_ACID_PRODUCT_YIELD, dt=DT)
                intracellular_palmitate[i] = oxidation.remaining_internal_amount_fmol
                fields["oxygen"] = oxidation.remaining_oxygen_amount_fmol * per_fmol
                palmitate_oxidation.append(oxidation.oxidation_rate)
                lipid_product_release.append(oxidation.product_release_rate)
                fatty_acid_oxygen_demand.append(oxidation.oxygen_used_rate)
            cumulative["palmitate"] += sum(palmitate_net) * DT
        if glycolysis_on:
            releases = []
            for i in range(CELL_COUNT):
                yield_ratio = LACTATE_PER_GLUCOSE + memory[i] * (
                    HYPOXIC_LACTATE_PER_GLUCOSE - LACTATE_PER_GLUCOSE) if memory_on else LACTATE_PER_GLUCOSE
                source = consumptions[i] if membrane_case else rates["glucose"][i]
                releases.append(source * yield_ratio)
            rates["lactate"] = releases
            fields["lactate"] += sum(releases) * DT * per_fmol
            cumulative["lactate"] += (-1.0 if lactate_case else 1.0) * sum(releases) * DT
        if conversion_on:
            releases = [rates["glutamine"][i] * GLUTAMATE_YIELD for i in range(CELL_COUNT)]
            rates["glutamate"] = releases
            fields["glutamate"] += sum(releases) * DT * per_fmol
            cumulative["glutamate"] += sum(releases) * DT
        if buffer_case:
            if glycolysis_acid_case:
                acid_release = [rate * GLYCOLYSIS_ACID_PER_LACTATE for rate in rates["lactate"]]
            else:
                acid_release = [consumptions[i] * ACID_EQUIVALENTS_YIELD for i in range(CELL_COUNT)]
            rates["acid"] = acid_release
            fields["acid"] += sum(acid_release) * DT * per_fmol
            cumulative["acid"] += sum(acid_release) * DT
        if lactate_case:
            oxidized_release = [lactate_consumption[i] * LACTATE_OXIDATION_YIELD
                                for i in range(CELL_COUNT)]
            rates["oxidized"] = oxidized_release
            fields["oxidized"] += sum(oxidized_release) * DT * per_fmol
            cumulative["oxidized"] += sum(oxidized_release) * DT
        if fatty_acid_case:
            rates["lipid_product"] = lipid_product_release
            fields["lipid_product"] += sum(lipid_product_release) * DT * per_fmol
            cumulative["lipid_product"] += sum(lipid_product_release) * DT
        biosynthesis_rows = []
        if biosynthesis_case:
            for i in range(CELL_COUNT):
                available = {
                    "glucose": consumptions[i] if membrane_case else rates["glucose"][i],
                    "glutamine": rates["glutamine"][i],
                }
                allocation = allocate_biomass(biosynthesis_model, available)
                biosynthesis_rows.append({
                    "biomass_produced": allocation.biomass_produced,
                    "biomass_maintenance_satisfied": 1.0 if allocation.maintenance_satisfied else 0.0,
                    "biomass_maintenance_shortfall": sum(allocation.maintenance_shortfall.values()),
                })
        # Fixed Dirichlet face finalization after exchange; oxygen uptake is open-boundary.
        fields["oxygen"] = oxygen_boundary
        if memory_on:
            low = fields["oxygen"] < HYPOXIA_THRESHOLD
            target = 1.0 if low else 0.0
            rate = INDUCTION_TIME if low else RECOVERY_TIME
            memory = [value + (target - value) * -math.expm1(-DT / rate) for value in memory]
        atp_rows = []
        if atp_case:
            for i in range(CELL_COUNT):
                result = atp_production_rate(
                    rates["oxygen"][i], rates["lactate"][i],
                    p_to_o2=ATP_P_TO_O2, leak_weight=ATP_LEAK_WEIGHT,
                    atp_linked_fraction=ATP_LINKED_FRACTION, leak_fraction=ATP_LEAK_FRACTION,
                    glycolytic_atp_per_lactate=ATP_GLYCOLYTIC_PER_LACTATE)
                atp_rows.append({
                    "atp_oxidative": result["atp_oxidative_fmol_cell_min"],
                    "atp_glycolytic": result["atp_glycolytic_fmol_cell_min"],
                    "atp_total": result["atp_total_fmol_cell_min"],
                    "oxygen_atp_linked": result["oxygen_atp_linked_fmol_cell_min"],
                    "oxygen_leak": result["oxygen_leak_fmol_cell_min"],
                    "oxygen_unassigned": result["oxygen_unassigned_fmol_cell_min"],
                })
        rows.append({
            "time_min": (index + 1) * DT,
            "boundary_oxygen_mM": oxygen_boundary,
            "oxygen_before_exchange_mM": oxygen_before,
            "fields_mM": dict(fields),
            "uptake_fmol_per_cell_min": {
                "glucose": list(rates["glucose"]),
                "oxygen": list(rates["oxygen"]),
                "glutamine": list(rates["glutamine"]),
                **({"lactate": list(lactate_net)} if lactate_case else {}),
                **({"palmitate": list(palmitate_net)} if fatty_acid_case else {}),
                **({"stored_carbon": list(stored_carbon_net)} if carbon_entry_case else {}),
            },
            "release_fmol_per_cell_min": {
                "lactate": list(rates["lactate"]),
                "glutamate": list(rates["glutamate"]),
                **({"acid": list(rates["acid"])} if buffer_case else {}),
                **({"oxidized": list(rates["oxidized"])} if lactate_case else {}),
                **({"lipid_product": list(rates["lipid_product"])} if fatty_acid_case else {}),
            },
            "consumption_fmol_per_cell_min": list(consumptions),
            "intracellular_glucose_mM": [amount / (MEMBRANE_CELL_VOLUME_UM3 * 1e-3)
                                          for amount in intracellular_glucose],
            **({"consumption_lactate_fmol_per_cell_min": list(lactate_consumption),
                "intracellular_lactate_mM": [amount / (MEMBRANE_CELL_VOLUME_UM3 * 1e-3)
                                              for amount in intracellular_lactate]}
               if lactate_case else {}),
            **({"consumption_palmitate_fmol_per_cell_min": list(palmitate_oxidation),
                "intracellular_palmitate_mM": [amount / (MEMBRANE_CELL_VOLUME_UM3 * 1e-3)
                                                for amount in intracellular_palmitate],
                "oxygen_demand_for_palmitate_oxidation_fmol_per_cell_min":
                    list(fatty_acid_oxygen_demand)}
               if fatty_acid_case else {}),
            **({"intracellular_stored_carbon_mM": [amount / (MEMBRANE_CELL_VOLUME_UM3 * 1e-3)
                                                    for amount in intracellular_stored_carbon]}
               if carbon_entry_case else {}),
            **({"atp_fmol_per_cell_min": {
                key: [row[key] for row in atp_rows]
                for key in ("atp_oxidative", "atp_glycolytic", "atp_total",
                            "oxygen_atp_linked", "oxygen_leak", "oxygen_unassigned")
            }} if atp_case else {}),
            **({"extracellular_ph": [equilibrium_ph(
                fields["acid"], initial_ph=BUFFER_INITIAL_PH, water_p_kw=BUFFER_WATER_PKW,
                components=BUFFER_COMPONENTS)] * CELL_COUNT} if buffer_case else {}),
            **({"biosynthesis": {
                key: [row[key] for row in biosynthesis_rows]
                for key in ("biomass_produced", "biomass_maintenance_satisfied",
                            "biomass_maintenance_shortfall")
            }} if biosynthesis_case else {}),
            "hypoxia_memory": list(memory),
            "cumulative_fmol": dict(cumulative),
            "medium_event_fmol": dict(event_step),
            "cumulative_event_fmol": dict(cumulative_event),
        })
    return {"case": case, "steps": rows, "initial_mM": initial_fields}


def freeze() -> dict:
    references = {case: reference(case) for case in
                  ("full", "no_conversion", "no_glycolysis", "no_memory", "membrane",
                   "membrane_assay", "membrane_buffer", "membrane_biosynthesis",
                   "membrane_lactate", "membrane_fatty_acid", "membrane_carbon_entry",
                   "membrane_glycolysis_acid")}
    return {
        "units": {"time": "min", "length": "micron", "concentration": "mM", "cell_flux": "fmol/cell/min"},
        "geometry": {"voxel_volume_um3": VOLUME_UM3, "cell_count": CELL_COUNT,
                     "membrane_cell_volume_um3": MEMBRANE_CELL_VOLUME_UM3,
                     "cells": "tests/metabolism_checks/coupled_cells.csv"},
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
            "intracellular_mM_abs": 5e-6,
            "atp_fmol_per_cell_min_abs": 1e-5,
            "ph_abs": 1e-5,
            "biosynthesis_fmol_abs": 1e-5,
            "biosynthesis_flag_abs": 1e-6,
        },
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
    membrane_case = case in {"membrane", "membrane_assay", "membrane_buffer",
                             "membrane_biosynthesis", "membrane_lactate", "membrane_fatty_acid",
                             "membrane_carbon_entry", "membrane_glycolysis_acid"}
    buffer_case = case in {"membrane_buffer", "membrane_biosynthesis", "membrane_lactate",
                           "membrane_fatty_acid", "membrane_carbon_entry",
                           "membrane_glycolysis_acid"}
    biosynthesis_case = case in {"membrane_biosynthesis", "membrane_lactate",
                                 "membrane_fatty_acid", "membrane_carbon_entry",
                                 "membrane_glycolysis_acid"}
    lactate_case = case in {"membrane_lactate", "membrane_carbon_entry",
                            "membrane_glycolysis_acid"}
    fatty_acid_case = case == "membrane_fatty_acid"
    carbon_entry_case = case == "membrane_carbon_entry"
    count = frozen["geometry"]["cell_count"]
    scale = frozen["geometry"]["voxel_volume_um3"] / 1000.0
    initial = frozen["cases"][case].get("initial_mM", frozen["initial_mM"])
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

            cell_loss = 0.0
            if name in row["uptake_fmol_per_cell_min"]:
                rates = column(f"metabolic_uptake_{name}")
                predicted = row["uptake_fmol_per_cell_min"][name]
                for i, rate in enumerate(rates):
                    if rate < 0 and not (membrane_case and name in {"glucose", "lactate", "palmitate", "stored_carbon"}):
                        raise ValueError(f"Negative uptake for {name} in {path}")
                    compare(time, "uptake", name, rate, predicted[i],
                            tol["flux_fmol_per_cell_min_abs"], i)
                cell_loss += math.fsum(rates) * delta
            if name in row["release_fmol_per_cell_min"]:
                rates = column(f"metabolic_release_{name}")
                predicted = row["release_fmol_per_cell_min"][name]
                for i, rate in enumerate(rates):
                    if rate < 0:
                        raise ValueError(f"Negative release for {name} in {path}")
                    compare(time, "release", name, rate, predicted[i],
                            tol["flux_fmol_per_cell_min_abs"], i)
                cell_loss -= math.fsum(rates) * delta
            cumulative[name] += cell_loss
            # The oxygen boundary replenishes the voxel after cellular exchange.
            if name != "oxygen":
                event_total = row.get("cumulative_event_fmol", {}).get(name, 0.0)
                net_loss = initial[name] * scale - amounts[name]
                residuals[name] = net_loss - (cumulative[name] - event_total)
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
            if lactate_case:
                for i, value in enumerate(column("metabolic_consumption_lactate")):
                    compare(time, "consumption", "lactate", value,
                            row["consumption_lactate_fmol_per_cell_min"][i],
                            tol["flux_fmol_per_cell_min_abs"], i)
                for i, value in enumerate(column("intracellular_lactate")):
                    compare(time, "intracellular", "lactate", value,
                            row["intracellular_lactate_mM"][i], tol["intracellular_mM_abs"], i)
            if fatty_acid_case:
                for i, value in enumerate(column("metabolic_consumption_palmitate")):
                    compare(time, "consumption", "palmitate", value,
                            row["consumption_palmitate_fmol_per_cell_min"][i],
                            tol["flux_fmol_per_cell_min_abs"], i)
                for i, value in enumerate(column("intracellular_palmitate")):
                    compare(time, "intracellular", "palmitate", value,
                            row["intracellular_palmitate_mM"][i], tol["intracellular_mM_abs"], i)
            if carbon_entry_case:
                for i, value in enumerate(column("intracellular_stored_carbon")):
                    compare(time, "intracellular", "stored_carbon", value,
                            row["intracellular_stored_carbon_mM"][i], tol["intracellular_mM_abs"], i)
            for name, expected in row["atp_fmol_per_cell_min"].items():
                for i, value in enumerate(column(name)):
                    compare(time, "atp", name, value, expected[i],
                            tol["atp_fmol_per_cell_min_abs"], i)
        if buffer_case:
            for i, value in enumerate(column("extracellular_ph")):
                compare(time, "buffer", "extracellular_ph", value, row["extracellular_ph"][i],
                        tol["ph_abs"], i)
        if biosynthesis_case:
            for name, expected in row["biosynthesis"].items():
                tolerance = tol["biosynthesis_flag_abs"] if name == "biomass_maintenance_satisfied" \
                    else tol["biosynthesis_fmol_abs"]
                for i, value in enumerate(column(name)):
                    compare(time, "biosynthesis", name, value, expected[i], tolerance, i)
        budget_rows.append({"time_min": time, "field_amounts_fmol": amounts,
                            "cumulative_fmol": cumulative.copy(), "residual_fmol": residuals})
        previous_time = time
    return {"case": case, "errors": errors, "frames": len(paths),
            "final_time_min": previous_time, "budget_rows": budget_rows}



def format_freeze(reference: dict) -> str:
    """Keep each expected timestep on one line while indenting fixture metadata."""
    cases = []
    for name, case in sorted(reference["cases"].items()):
        metadata = {key: value for key, value in case.items() if key != "steps"}
        fields = json.dumps(metadata, indent=2, sort_keys=True).splitlines()[1:-1]
        fields = [f"    {line}" for line in fields]
        if fields:
            fields[-1] += ","
        steps = [
            "        " + json.dumps(step, sort_keys=True, separators=(",", ":"))
            for step in case["steps"]
        ]
        cases.append("\n".join([
            f"    {json.dumps(name)}: {{",
            *fields,
            '      "steps": [',
            ",\n".join(steps),
            "      ]",
            "    }",
        ]))

    metadata = {key: value for key, value in reference.items() if key != "cases"}
    fields = json.dumps(metadata, indent=2, sort_keys=True).splitlines()[1:]
    return "\n".join(["{", '  "cases": {', ",\n".join(cases), "  },", *fields, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--run", nargs="?", const=str(DEFAULT_OUTPUT), type=Path)
    parser.add_argument("--case", default="full")
    args = parser.parse_args()
    if args.freeze:
        FREEZE.write_text(format_freeze(freeze()), encoding="utf-8")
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
