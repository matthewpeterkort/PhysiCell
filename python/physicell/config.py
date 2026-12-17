"""Typed settings for cell phenotypes and initial populations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from os import PathLike
from typing import Any, Literal


def _specified(config: Any) -> dict[str, Any]:
    return {
        item.name: value for item in fields(config)
        if (value := getattr(config, item.name)) is not None
    }


@dataclass(kw_only=True)
class PhaseTransition:
    """Set a transition rate between two phase indices."""

    start_index: int
    end_index: int
    rate: float
    fixed_duration: bool = False

    def _settings(self) -> dict[str, Any]:
        return {"start_index": self.start_index, "end_index": self.end_index,
                "value": self.rate, "fixed_duration": self.fixed_duration}


@dataclass(kw_only=True)
class PhaseDuration:
    """Set the duration of a phase by index."""

    index: int
    duration: float
    fixed_duration: bool = True

    def _settings(self) -> dict[str, Any]:
        return {"index": self.index, "value": self.duration, "fixed_duration": self.fixed_duration}


def _phases(
    transitions: Sequence[PhaseTransition] | None, durations: Sequence[PhaseDuration] | None
) -> dict[str, Any]:
    settings = {}
    if transitions is not None:
        settings["phase_transition_rates"] = [transition._settings() for transition in transitions]
    if durations is not None:
        settings["phase_durations"] = [duration._settings() for duration in durations]
    return settings


@dataclass(kw_only=True)
class Cycle:
    """Select a cell cycle and optionally customize its transitions."""

    model: Literal["live", "advanced_ki67"]
    transitions: Sequence[PhaseTransition] | None = None
    durations: Sequence[PhaseDuration] | None = None
    asymmetric_division: Mapping[str, float] | None = None

    def _settings(self) -> dict[str, Any]:
        settings = _phases(self.transitions, self.durations)
        settings["code"] = {"live": 5, "advanced_ki67": 0}[self.model]
        if self.asymmetric_division is not None:
            settings["standard_asymmetric_division"] = {
                "enabled": bool(self.asymmetric_division),
                "probabilities": [
                    {"name": name, "value": probability}
                    for name, probability in self.asymmetric_division.items()
                ],
            }
        return settings


@dataclass(kw_only=True)
class DeathParameters:
    """Volume, calcification, and rupture settings during cell death."""

    unlysed_fluid_change_rate: float | None = None
    lysed_fluid_change_rate: float | None = None
    cytoplasmic_biomass_change_rate: float | None = None
    nuclear_biomass_change_rate: float | None = None
    calcification_rate: float | None = None
    relative_rupture_volume: float | None = None


@dataclass(kw_only=True)
class DeathModel:
    """Configure apoptosis or necrosis for a cell type."""

    model: Literal["apoptosis", "necrosis"]
    rate: float
    transitions: Sequence[PhaseTransition] | None = None
    durations: Sequence[PhaseDuration] | None = None
    parameters: DeathParameters | None = None

    def _settings(self) -> dict[str, Any]:
        settings = _phases(self.transitions, self.durations)
        settings.update(code={"apoptosis": 100, "necrosis": 101}[self.model], death_rate=self.rate)
        if self.parameters is not None:
            settings["parameters"] = _specified(self.parameters)
        return settings


@dataclass(kw_only=True)
class Chemotaxis:
    """Bias migration along or against a single substrate gradient."""

    substrate: str
    direction: Literal[1, -1] = 1
    enabled: bool = True


@dataclass(kw_only=True)
class AdvancedChemotaxis:
    """Bias migration using weighted gradients from multiple substrates."""

    sensitivities: Mapping[str, float]
    normalize_each_gradient: bool | None = None
    enabled: bool = True

    def _settings(self) -> dict[str, Any]:
        settings = _specified(self)
        settings["chemotactic_sensitivities"] = [
            {"substrate": name, "value": weight} for name, weight in settings.pop("sensitivities").items()
        ]
        return settings


@dataclass(kw_only=True)
class Motility:
    """Configure migration speed, persistence, and bias."""

    speed: float | None = None
    persistence_time: float | None = None
    migration_bias: float | None = None
    enabled: bool | None = None
    use_2d: bool | None = None
    chemotaxis: Chemotaxis | None = None
    advanced_chemotaxis: AdvancedChemotaxis | None = None

    def _settings(self) -> dict[str, Any]:
        settings = _specified(self)
        options = {}
        for field_name, yaml_key in (("enabled", "enabled"), ("use_2d", "use_2D")):
            if field_name in settings:
                options[yaml_key] = settings.pop(field_name)
        if self.chemotaxis is not None:
            options["chemotaxis"] = _specified(settings.pop("chemotaxis"))
        if self.advanced_chemotaxis is not None:
            options["advanced_chemotaxis"] = settings.pop("advanced_chemotaxis")._settings()
        if options:
            settings["options"] = options
        return settings


@dataclass(kw_only=True)
class Volume:
    """Configure initial cell volumes and live-cell volume dynamics."""

    total: float | None = None
    nuclear: float | None = None
    fluid_fraction: float | None = None
    calcified_fraction: float | None = None
    relative_rupture_volume: float | None = None
    fluid_change_rate: float | None = None
    cytoplasmic_biomass_change_rate: float | None = None
    nuclear_biomass_change_rate: float | None = None
    calcification_rate: float | None = None


@dataclass(kw_only=True)
class Mechanics:
    """Configure cell forces, adhesion affinities, and automatic springs."""

    cell_cell_adhesion_strength: float | None = None
    cell_cell_repulsion_strength: float | None = None
    relative_maximum_adhesion_distance: float | None = None
    cell_adhesion_affinities: Mapping[str, float] | None = None
    attachment_elastic_constant: float | None = None
    attachment_rate: float | None = None
    detachment_rate: float | None = None
    maximum_number_of_attachments: int | None = None

    def _settings(self) -> dict[str, Any]:
        settings = _specified(self)
        if self.cell_adhesion_affinities is not None:
            settings["cell_adhesion_affinities"] = [
                {"name": name, "value": affinity} for name, affinity in self.cell_adhesion_affinities.items()
            ]
        return settings


@dataclass(kw_only=True)
class Secretion:
    """Set secretion, uptake, and net export for a named substrate."""

    name: str
    secretion_rate: float | None = None
    secretion_target: float | None = None
    uptake_rate: float | None = None
    net_export_rate: float | None = None


@dataclass(kw_only=True)
class Phenotype:
    """Describe how a cell type divides, dies, moves, and interacts with fields."""

    cycle: Cycle | None = None
    death: Sequence[DeathModel] | None = None
    motility: Motility | None = None
    volume: Volume | None = None
    mechanics: Mechanics | None = None
    secretion: Sequence[Secretion] | None = None

    def _settings(self) -> dict[str, Any]:
        settings = _specified(self)
        for key in ("cycle", "motility", "mechanics"):
            if key in settings:
                settings[key] = settings[key]._settings()
        if self.death is not None:
            settings["death"] = [model._settings() for model in self.death]
        if self.volume is not None:
            settings["volume"] = _specified(self.volume)
        if self.secretion is not None:
            settings["secretion"] = [_specified(substrate) for substrate in self.secretion]
        return settings


@dataclass(kw_only=True)
class InitialConditions:
    """Set the generated cell count per type and optionally load a positions CSV."""

    cells_per_type: int | None = None
    positions: str | PathLike[str] | None = None
    load_positions: bool | None = None
