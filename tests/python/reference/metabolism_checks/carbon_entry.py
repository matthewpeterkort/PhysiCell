"""Explicit conserved carbon-entry network for anaplerosis and stored carbon.

Each species declares its carbon atom count. Each reaction maps input and output
stoichiometric coefficients and must balance carbon exactly. Allocation processes
reactions in the declared order against initial supplies plus products already
made, caps each reaction by its requested rate and currently available inputs,
and records consumed, produced, leftover and unmet request amounts. No HCT116
rate or composition is implied; callers supply explicit network stoichiometry
and synthetic or sourced rates.

Evidence context: Gaglio et al. 2020 (DOI 10.1186/s40170-020-00227-4) provides
relative HCT116 glutamine/glutamate/TCA 13C-MFA flux ratios in unstated units;
Hao et al. 2016 (DOI 10.1038/ncomms11971) provides one absolute 2 mM glutamine
uptake condition; Lin et al. 2014 and Blondeel et al. 2025 motivate stored-carbon
and turnover questions without untreated HCT116 carbon-pool flux data. All test
rates and network examples here are synthetic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("species name must be a nonempty string")
    return value


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _coefficient(name: str, value: Any, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return float(value)


@dataclass(frozen=True)
class CarbonSpecies:
    name: str
    carbon_atoms: int

    def __post_init__(self) -> None:
        _name(self.name)
        _positive_int("carbon_atoms", self.carbon_atoms)


@dataclass(frozen=True)
class CarbonReaction:
    name: str
    inputs: Mapping[str, float]
    outputs: Mapping[str, float]

    def __post_init__(self) -> None:
        _name(self.name)
        for label, mapping in (("inputs", self.inputs), ("outputs", self.outputs)):
            if not isinstance(mapping, Mapping) or not mapping:
                raise ValueError(f"{self.name} {label} must be a nonempty mapping")
            for species, coefficient in mapping.items():
                _name(species)
                _coefficient(f"{self.name} {label}[{species}]", coefficient)
            if len(set(mapping)) != len(mapping):
                raise ValueError(f"{self.name} {label} requires unique species")
        if set(self.inputs) & set(self.outputs):
            raise ValueError(f"{self.name} cannot have the same species as input and output")


@dataclass(frozen=True)
class CarbonNetwork:
    species: Mapping[str, CarbonSpecies]
    reactions: Sequence[CarbonReaction]

    def __post_init__(self) -> None:
        if not isinstance(self.species, Mapping):
            raise TypeError("species must be a mapping")
        parsed_species = {}
        for name, item in self.species.items():
            if not isinstance(item, CarbonSpecies):
                raise TypeError("species must contain CarbonSpecies values")
            if _name(name) != item.name:
                raise ValueError("species mapping key must match CarbonSpecies name")
            if name in parsed_species:
                raise ValueError(f"Duplicate carbon species {name}")
            parsed_species[name] = item
        reactions = tuple(self.reactions)
        if not reactions:
            raise ValueError("At least one carbon reaction is required")
        if any(not isinstance(item, CarbonReaction) for item in reactions):
            raise TypeError("reactions must contain CarbonReaction values")
        names = set()
        for reaction in reactions:
            if reaction.name in names:
                raise ValueError(f"Duplicate carbon reaction {reaction.name}")
            names.add(reaction.name)
            for label, mapping in (("inputs", reaction.inputs), ("outputs", reaction.outputs)):
                for name in mapping:
                    if name not in parsed_species:
                        raise ValueError(f"{reaction.name} {label} references unknown species {name}")
            carbon_in = sum(parsed_species[name].carbon_atoms * coefficient
                            for name, coefficient in reaction.inputs.items())
            carbon_out = sum(parsed_species[name].carbon_atoms * coefficient
                             for name, coefficient in reaction.outputs.items())
            if abs(carbon_in - carbon_out) > 1e-9 * max(1.0, carbon_in, carbon_out):
                raise ValueError(
                    f"{reaction.name} does not conserve carbon: {carbon_in} in vs {carbon_out} out")
        object.__setattr__(self, "species", parsed_species)
        object.__setattr__(self, "reactions", reactions)


@dataclass(frozen=True)
class CarbonEntryResult:
    reaction_rates: dict[str, float]
    consumed: dict[str, float]
    produced: dict[str, float]
    leftover: dict[str, float]
    unmet_request: dict[str, float]
    initial_carbon_fmol: float
    final_carbon_fmol: float


def carbon_entry_step(
    network: CarbonNetwork,
    initial_amounts_fmol: Mapping[str, float],
    requests_fmol_per_min: Mapping[str, float],
    dt: float,
) -> CarbonEntryResult:
    """Allocate ordered carbon reactions over a finite timestep from pool amounts.

    Amounts are fmol and dt is minutes. Each reaction is processed in declared
    order, capped by its requested rate, available input pools and the timestep,
    then consumes inputs and produces outputs in place before the next reaction.
    Reaction rates are fmol/cell/min; consumed, produced and leftover are fmol.
    """
    if not isinstance(network, CarbonNetwork):
        raise TypeError("network must be a CarbonNetwork")
    if not isinstance(initial_amounts_fmol, Mapping) or not isinstance(requests_fmol_per_min, Mapping):
        raise TypeError("amounts and requests must be mappings")
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    available: dict[str, float] = {name: 0.0 for name in network.species}
    for name, value in initial_amounts_fmol.items():
        if name not in network.species:
            raise ValueError(f"Unknown supply species {name}")
        available[name] = _coefficient(f"supply[{name}]", value, allow_zero=True)
    requests: dict[str, float] = {reaction.name: 0.0 for reaction in network.reactions}
    for name, value in requests_fmol_per_min.items():
        if name not in requests:
            raise ValueError(f"Unknown carbon reaction request {name}")
        requests[name] = _coefficient(f"request[{name}]", value, allow_zero=True)
    initial = dict(available)
    consumed = {name: 0.0 for name in network.species}
    produced = {name: 0.0 for name in network.species}
    reaction_rates: dict[str, float] = {}
    unmet: dict[str, float] = {}
    for reaction in network.reactions:
        amount_limit = requests[reaction.name] * dt
        for name, coefficient in reaction.inputs.items():
            amount_limit = min(amount_limit, available[name] / coefficient)
        rate = max(0.0, amount_limit / dt)
        reaction_rates[reaction.name] = rate
        unmet[reaction.name] = max(0.0, requests[reaction.name] - rate)
        for name, coefficient in reaction.inputs.items():
            consumed[name] += rate * dt * coefficient
            available[name] -= rate * dt * coefficient
        for name, coefficient in reaction.outputs.items():
            produced[name] += rate * dt * coefficient
            available[name] += rate * dt * coefficient
        if any(value < -1e-12 for value in available.values()):
            raise AssertionError("Carbon reaction allocation produced a negative pool")
    leftover = {name: max(0.0, value) for name, value in available.items()}
    initial_carbon = sum(network.species[name].carbon_atoms * value for name, value in initial.items())
    final_carbon = sum(network.species[name].carbon_atoms * value for name, value in leftover.items())
    if abs(initial_carbon - final_carbon) > 1e-8 * max(1.0, initial_carbon, final_carbon):
        raise AssertionError("Carbon-entry budget failed to conserve carbon")
    for name in network.species:
        if abs(leftover[name] - (initial[name] + produced[name] - consumed[name])) > 1e-8 * max(
                1.0, initial[name], produced[name], consumed[name]):
            raise AssertionError(f"Species budget failed for {name}")
    return CarbonEntryResult(
        reaction_rates=reaction_rates,
        consumed=consumed,
        produced=produced,
        leftover=leftover,
        unmet_request=unmet,
        initial_carbon_fmol=initial_carbon,
        final_carbon_fmol=final_carbon,
    )


def allocate_carbon_entry(
    network: CarbonNetwork,
    supply_fmol_per_min: Mapping[str, float],
    requests_fmol_per_min: Mapping[str, float],
) -> CarbonEntryResult:
    """Allocate ordered carbon reactions from one minute of initial supply."""
    return carbon_entry_step(network, supply_fmol_per_min, requests_fmol_per_min, 1.0)


def anaplerosis_storage_network() -> CarbonNetwork:
    """Explicit illustrative network: glutamine entry, PC anaplerosis and C storage."""
    return CarbonNetwork(
        species={
            "glutamine": CarbonSpecies("glutamine", 5),
            "glutamate": CarbonSpecies("glutamate", 5),
            "alpha_ketoglutarate": CarbonSpecies("alpha_ketoglutarate", 5),
            "pyruvate": CarbonSpecies("pyruvate", 3),
            "co2": CarbonSpecies("co2", 1),
            "oxaloacetate": CarbonSpecies("oxaloacetate", 4),
            "glucose": CarbonSpecies("glucose", 6),
            "stored_carbon": CarbonSpecies("stored_carbon", 1),
        },
        reactions=(
            CarbonReaction("glutaminolysis", {"glutamine": 1}, {"glutamate": 1}),
            CarbonReaction("glutamate_entry", {"glutamate": 1}, {"alpha_ketoglutarate": 1}),
            CarbonReaction("pyruvate_carboxylase", {"pyruvate": 1, "co2": 1}, {"oxaloacetate": 1}),
            CarbonReaction("carbon_storage", {"glucose": 1}, {"stored_carbon": 6}),
        ),
    )
