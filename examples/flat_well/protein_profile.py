"""Synthetic epithelial protein and energy inputs, independent of the well and drug."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from physicell.study_profiles import Measurement, Profile, read_input

COMPONENTS = Path(__file__).parent / "profiles" / "components"


@dataclass(frozen=True)
class Renewal:
    """One point in the three-route renewal matrix."""

    protein: bool
    cdp: bool
    adenylate: bool

    @property
    def label(self) -> str:
        return "".join(f"{prefix}{int(value)}" for prefix, value in zip(("P", "C", "A"), self.values))

    @property
    def values(self) -> tuple[bool, bool, bool]:
        return self.protein, self.cdp, self.adenylate


INVENTORIES = {"drug": "drug", "amino_acids": "residues", "cdp_precursor": "cytidine",
               "adenylate_precursor": "adenosine"}


def renewal_recipe(*, dosing: bool, components=COMPONENTS) -> dict:
    """Complete synthetic formulation in the well protocol's nM units."""
    sustained = read_input(components / "renewal.yaml")["sustained"]
    return {**{k: v * 1e6 for k, v in sustained["medium_mM"].items()},
            "drug": "dose" if dosing else 0, "mitogen": sustained["mitogen_nM"]}


def _tag(species: dict, **identities: float) -> None:
    inventory = species.setdefault("inventory", {})
    for name, count in identities.items():
        if name in inventory and inventory[name] != count:
            raise ValueError(f"Conflicting inventory tag {name} on {species['name']}")
        inventory[name] = count


def _regulated_proteins(chemistry: dict, config: dict) -> list[dict]:
    """Move source and free loss laws onto the shared budget without duplicating their rates."""
    reactions = {r["name"]: r for r in chemistry["reactions"]}
    targets = []
    for entry in config["sources"]:
        source = reactions.pop(entry.pop("production"))
        decay = reactions.pop(entry.pop("turnover"))
        name = decay["driver"]
        if source["products"] != {name: 1} or decay["reactants"] != {name: 1}:
            raise ValueError(f"Incompatible source or turnover for {name}")
        target = dict(name=name, synthesis_fmol_per_min=source["rate"], priority=0)
        if not math.isfinite(decay["rate"]) or decay["rate"] < 0:
            raise ValueError(f"Invalid turnover rate for {name}")
        if decay["rate"] > 0:
            target["half_life_min"] = math.log(2) / decay["rate"]
        elif not entry.get("degradation_reactions") and "half_life_min" not in entry:
            entry.pop("recycling_fraction", None)
        for key in ("regulators", "phase"):
            if key in source:
                target[key] = source[key]
        if "regulators" in decay and decay["rate"] > 0:
            target["turnover_regulators"] = decay["regulators"]
        target.update(entry)
        targets.append(target)
    # Move the original E2F dependence from assembly to free cyclin synthesis.
    proteins = config["protein_synthesis"]["proteins"]
    cyclin = next(protein for protein in proteins if protein["name"] == "cyclin_A")
    cyclin.setdefault("regulators", reactions["A_CDK_assembly"].get("regulators", []))
    reactions["A_CDK_assembly"] = config["cyclin_assembly"]
    reactions.pop("ATP_regeneration")
    chemistry["reactions"] = list(reactions.values())
    return targets + proteins


def bax_traffic_profile(cell: Profile, *, components=COMPONENTS) -> Profile:
    """Move BAX onto the membrane before pore assembly and allow return to cytosol."""
    data = read_input(components / "bax-traffic.yaml")
    settings = deepcopy(cell.settings)
    definition = next(item for item in settings["cell_definitions"] if item["name"] == "epithelial")
    chemistry = definition["phenotype"]["intracellular_chemistry"]
    assembly = next(r for r in chemistry["reactions"] if r["name"] == "assemble_pore")
    if assembly["reactants"] != {"BAX": 4} or assembly["driver"] != "BAX":
        raise ValueError("BAX trafficking requires the epithelial four-BAX pore reaction")
    reference_um3 = definition["phenotype"]["volume"]["total"]
    fraction = data["mitochondrial_fraction"]
    if isinstance(fraction, bool) or not 0 < fraction <= 1:
        raise ValueError("mitochondrial_fraction must be in (0, 1]")
    reactions = {r["name"]: r for r in data["reactions"]}
    reactions["recruit_BAX"].setdefault("rate", assembly["rate"])
    reactions["recruit_BAX"].setdefault("regulators", assembly.get("regulators", []))
    for name, rate in data["association_per_molecule_s"].items():
        if "rate" in reactions[name]:
            raise ValueError(f"Choose a native rate or association_per_molecule_s for {name}")
        reactions[name]["rate"] = rate * 60 * 602214076 * (reference_um3 / 1000) / fraction
    chemistry["species"].extend(data["species"])
    chemistry["reactions"].remove(assembly)
    chemistry["reactions"].extend(data["reactions"])
    chemistry["intrinsic_apoptosis"]["pore_counting"] = data["pore_counting"]
    measurements = {name: Measurement.read(row) for name, row in data["parameters"].items()}
    return replace(cell, name=cell.name + "-bax-traffic", settings=settings,
                   parameters={**cell.parameters, **measurements})


def _resources(phenotype, config, renewal, size_basis, sustained, maintenance_feedback):
    metabolism = config["metabolism"]
    coupling = metabolism["atp"]["coupling"]
    program = config["protein_synthesis"]
    reference = config["reference_volume_um3"][size_basis]
    if size_basis == "total":
        program.pop("solid_growth")
    for row in (program, coupling):
        row.update(size_basis=size_basis, reference_volume_um3=reference)
    if not maintenance_feedback:
        coupling.pop("maintenance_memory_min", None)
        program["capacity_regulators"] = []
    membrane = {entry["substrate"]: entry for entry in metabolism["membrane"]}
    if sustained:
        long_run = config["sustained"]
        uptake = {entry["substrate"]: entry for entry in metabolism["uptake"]}
        for name, rate in long_run["kin"].items():
            membrane[name]["kin"] = rate
        for name, rate in long_run["max_rate"].items():
            uptake[name]["max_rate"] = rate
        coupling["max_recharges_per_carrier_per_min"] = long_run["max_recharges_per_carrier_per_min"]
        program["capacity_fmol_residues_per_min"] = long_run["capacity_fmol_residues_per_min"]
    if not renewal.cdp:
        membrane["cdp_precursor"]["kin"] = 0
    if not renewal.adenylate:
        membrane["adenylate_precursor"]["kin"] = 0
    phenotype.setdefault("metabolism", {}).update(metabolism)


def renewal_profile(cell: Profile, renewal: Renewal = Renewal(True, True, True), *,
                    size_basis: Literal["total", "solid"] = "solid", sustained: bool = False,
                    replication_control: bool = False, components=COMPONENTS,
                    translation_inhibitor: float = 0, target_inhibitor: bool = False,
                    background_rate: float | None = None, recycling_fraction: float | None = None,
                    maturation: bool = True, maintenance_feedback: bool = True, turnover: bool = True,
                    maturation_rate: float | None = None) -> Profile:
    """Prepare the synthetic cell before compound and condition resolution."""
    if size_basis not in ("total", "solid"):
        raise ValueError("Use size_basis total or solid")
    settings = deepcopy(cell.settings)
    config = read_input(components / "renewal.yaml")
    for name, diffusion in config["diffusion_um2_per_min"].items():
        settings["microenvironment_setup"]["substrates"].append({
            "name": name, "units": "mM", "initial_condition": 0,
            "physical_parameter_set": {"diffusion_coefficient": diffusion, "decay_rate": 0}})
    definition = next(entry for entry in settings["cell_definitions"] if entry["name"] == "epithelial")
    phenotype = definition["phenotype"]
    phenotype["volume"] = config["volume"]
    chemistry = phenotype["intracellular_chemistry"]
    protein_synthesis = config["protein_synthesis"]
    protein_synthesis["proteins"] = _regulated_proteins(chemistry, config)
    if replication_control:
        checkpoint = read_input(components / "replication-control.yaml")
        forks = chemistry["replication"]["forks"]
        forks.setdefault("firing_regulators", []).extend(checkpoint["forks"].pop("firing_regulators"))
        forks.update(checkpoint["forks"])
        for key in ("species", "reactions"):
            chemistry[key].extend(checkpoint[key])
        protein_synthesis["proteins"].extend(checkpoint["proteins"])
    _resources(phenotype, config, renewal, size_basis, sustained, maintenance_feedback)
    species = {item["name"]: item for item in chemistry["species"]}
    for target in protein_synthesis["proteins"]:
        name = target["name"]
        if name in species:
            _tag(species[name], **{name: 1})
    for name, tags in config["inventory_tags"].items():
        _tag(species[name], **tags)
    for item in config["species"]:
        if item["name"] in species:
            raise ValueError(f"Duplicate renewal species {item['name']}")
        chemistry["species"].append(item)
        species[item["name"]] = item
    for name, amount in config["initial_fmol"].items():
        species[name]["initial_fmol"] = amount
    chemistry["reactions"].extend(config["precursor_reactions"])
    bound_losses = {loss for target in protein_synthesis["proteins"]
                    for loss in target.get("degradation_reactions", ())}
    for target in protein_synthesis["proteins"]:
        if not renewal.protein and target["name"] in ("CDK2", "CDC7", "RNR"):
            target["synthesis_fmol_per_min"] = 0
        if target.get("immature_pool"):
            if not maturation:
                del target["immature_pool"], target["maturation_per_min"]
            elif maturation_rate is not None:
                target["maturation_per_min"] = maturation_rate
        if turnover and recycling_fraction is not None and "recycling_fraction" in target:
            target["recycling_fraction"] = recycling_fraction
        if not turnover:
            for key in ("half_life_min", "turnover_regulators", "degradation_reactions", "recycling_fraction"):
                target.pop(key, None)
    if not turnover:
        chemistry["reactions"] = [r for r in chemistry["reactions"] if r["name"] not in bound_losses]
    bulk = next(p for p in protein_synthesis["proteins"] if p["name"] == "bulk_protein")
    if sustained:
        bulk["synthesis_fmol_per_min"] = config["sustained"]["bulk_synthesis_fmol_per_min"]
    if background_rate is not None:
        bulk["synthesis_fmol_per_min"] = background_rate
    if translation_inhibitor:
        chemistry["species"].append({"name": "translation_inhibitor",
                                     "initial_fmol": translation_inhibitor * phenotype["volume"]["total"] / 1000})
    if target_inhibitor:
        cdc7 = next(p for p in protein_synthesis["proteins"] if p["name"] == "CDC7")
        cdc7.setdefault("regulators", []).append(config["inhibitor"])
    elif translation_inhibitor:
        protein_synthesis["capacity_regulators"].append(config["inhibitor"])
    phenotype["protein_synthesis"] = protein_synthesis
    evidence = replace(cell.evidence, status="synthetic",
                       source="Synthetic epithelial inputs in profiles/components/renewal.yaml",
                       method="Finite precursors and ATP shared by translation and chemical reactions")
    suffix = "-licensed" if replication_control else ""
    return replace(cell, name=f"{cell.name}-renewal-{renewal.label}{suffix}", settings=settings, evidence=evidence)
