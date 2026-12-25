"""Typed settings for cell phenotypes and initial populations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields
from math import isfinite
from os import PathLike
from typing import Any, Literal

import physicell_api as api

from . import messages
from ._records import record
from .biology import ContactGuidance, GrowthControl, HypoxiaResponse, Metabolism
from .chemistry import IntracellularChemistry
from .plate import CellSpreading, PlateAttachment
from .plating import CellPlate
from .protein import ProteinSynthesis

_CYCLE_MODELS = {
    "advanced_ki67": (0, "ki67 (advanced)"),
    "basic_ki67": (1, "ki67 (basic)"),
    "flow_cytometry": (2, "flow cytometry model (basic)"),
    "live": (5, "live"),
    "separated_flow_cytometry": (6, "flow cytometry model (separated)"),
    "cycling_quiescent": (7, "cycling-quiescent model"),
}


_CYCLE_NAMES = {code: name for name, (code, _) in _CYCLE_MODELS.items()}
_DEATH_CODES = {"apoptosis": 100, "necrosis": 101}
_DEATH_NAMES = {code: name for name, code in _DEATH_CODES.items()}


def _validate_phases(transitions, durations):
    starts = {row.start_index for row in transitions or ()}
    overlap = starts & {row.index for row in durations or ()}
    if overlap:
        raise ValueError(f"Specify a rate or duration for each phase. Both were supplied for {sorted(overlap)}.")


def _division(values):
    return api.DivisionProbabilitiesT(enabled=bool(values), probabilities=[
        api.NamedRateT(name=name, value=value) for name, value in values.items()
    ])


def _probabilities(division):
    return {row.name: row.value for row in division.probabilities}


def _sensitivities(values):
    return [api.SensitivityT(substrate=name, value=value) for name, value in values.items()]


def _affinities(values):
    return [api.AdhesionAffinityT(name=name, value=value) for name, value in values.items()]


@record(api.PhaseTransitionT, frozen=False, rate="value")
class PhaseTransition:
    """Set a transition rate between two phase indices."""

    start_index: int
    end_index: int
    rate: float
    fixed_duration: bool = False


@record(api.PhaseDurationT, frozen=False, duration="value")
class PhaseDuration:
    """Set a phase duration, or its mean for a stochastic phase."""

    index: int
    duration: float
    fixed_duration: bool | None = None
    erlang_stages: int | None = None

    def __post_init__(self):
        if self.fixed_duration is None:
            self.fixed_duration = self.erlang_stages is None
        if self.erlang_stages is not None:
            if type(self.erlang_stages) is not int or not 1 <= self.erlang_stages <= 255 or self.fixed_duration:
                raise ValueError("erlang_stages requires 1 to 255 stages and a stochastic duration")
            if not isfinite(self.duration) or self.duration <= 0:
                raise ValueError("Erlang mean duration must be finite and positive")


@record(api.CycleT, frozen=False, model=("code", lambda name: _CYCLE_MODELS[name][0], lambda code: _CYCLE_NAMES[code]),
        transitions="phase_transition_rates", durations="phase_durations",
        asymmetric_division=("standard_asymmetric_division", _division, _probabilities))
class Cycle:
    """Select a cell cycle and optionally customize its transitions."""

    model: Literal["live", "advanced_ki67", "basic_ki67", "flow_cytometry",
                   "separated_flow_cytometry", "cycling_quiescent"]
    transitions: Sequence[PhaseTransition] | None = None
    durations: Sequence[PhaseDuration] | None = None
    asymmetric_division: Mapping[str, float] | None = None
    initial_phase: int | None = None
    initial_elapsed: float | None = None

    def __post_init__(self):
        _validate_phases(self.transitions, self.durations)


@record(api.DeathParametersT, frozen=False)
class DeathParameters:
    """Volume, calcification, and rupture settings during cell death."""

    unlysed_fluid_change_rate: float | None = None
    lysed_fluid_change_rate: float | None = None
    cytoplasmic_biomass_change_rate: float | None = None
    nuclear_biomass_change_rate: float | None = None
    calcification_rate: float | None = None
    relative_rupture_volume: float | None = None


@record(api.DeathT, frozen=False, model=("code", _DEATH_CODES.__getitem__, _DEATH_NAMES.__getitem__),
        rate="death_rate", transitions="phase_transition_rates", durations="phase_durations")
class DeathModel:
    """Configure apoptosis or necrosis for a cell type."""

    model: Literal["apoptosis", "necrosis"]
    rate: float
    transitions: Sequence[PhaseTransition] | None = None
    durations: Sequence[PhaseDuration] | None = None
    parameters: DeathParameters | None = None

    def __post_init__(self):
        _validate_phases(self.transitions, self.durations)


@record(api.ChemotaxisT, frozen=False)
class Chemotaxis:
    """Bias migration along or against a single substrate gradient."""

    substrate: str
    direction: Literal[1, -1] = 1
    enabled: bool = True


@record(api.AdvancedChemotaxisT, frozen=False,
        sensitivities=("chemotactic_sensitivities", _sensitivities, lambda rows: {r.substrate: r.value for r in rows}))
class AdvancedChemotaxis:
    """Bias migration using weighted gradients from multiple substrates."""

    sensitivities: Mapping[str, float]
    normalize_each_gradient: bool | None = None
    enabled: bool = True


@record(api.MotilityT, frozen=False, enabled="options.enabled", use_2d="options.use_2D",
        chemotaxis="options.chemotaxis", advanced_chemotaxis="options.advanced_chemotaxis")
class Motility:
    """Configure migration speed, persistence, and bias."""

    speed: float | None = None
    persistence_time: float | None = None
    migration_bias: float | None = None
    enabled: bool | None = None
    use_2d: bool | None = None
    chemotaxis: Chemotaxis | None = None
    advanced_chemotaxis: AdvancedChemotaxis | None = None

    def __post_init__(self):
        if self.chemotaxis is not None and self.advanced_chemotaxis is not None:
            raise ValueError("Select either chemotaxis or advanced_chemotaxis")


@record(api.CellVolumeT, frozen=False)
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


def _distance(name):
    """Equilibrium overrides share Mechanics.options with legacy YAML options."""
    parents = ("options", f"set_{name}")
    key = "value"

    def get(record):
        if "_object" not in vars(record):
            return vars(record)[name]
        value = messages.Settings(record._object)
        for part in parents:
            value = value.get(part, {})
        result = value.get(key)
        return float(result) if result is not None else None

    def set_value(record, value):
        if "_object" not in vars(record):
            vars(record)[name] = value
            return
        target = messages.Settings(record._object)
        for part in parents:
            if value is None and part not in target:
                return
            target = target.setdefault(part, {})
        if value is None:
            target.pop(key, None)
        else:
            target[key] = value
        target["enabled"] = value is not None

    return property(get, set_value)


@record(api.MechanicsT, frozen=False,
        cell_adhesion_affinities=("cell_adhesion_affinities", _affinities, lambda rows: {r.name: r.value for r in rows}),
        absolute_equilibrium_distance=_distance("absolute_equilibrium_distance"),
        relative_equilibrium_distance=_distance("relative_equilibrium_distance"))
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
    relative_equilibrium_distance: float | None = None
    absolute_equilibrium_distance: float | None = None

    def __post_init__(self):
        if sum(value is not None for value in (
            self.cell_cell_adhesion_strength, self.relative_equilibrium_distance, self.absolute_equilibrium_distance
        )) > 1:
            raise ValueError("Specify adhesion strength or one equilibrium distance")

    def _bound(self):
        if self._object.options or self.cell_cell_adhesion_strength is not None:
            options = messages.Settings(self._object).setdefault("options", {})
            for mode in ("absolute", "relative"):
                options.setdefault(f"set_{mode}_equilibrium_distance", {"enabled": False})


@record(api.SecretionT, frozen=False)
class Secretion:
    """Set secretion, uptake, and net export for a named substrate."""

    name: str
    secretion_rate: float | None = None
    secretion_target: float | None = None
    uptake_rate: float | None = None
    net_export_rate: float | None = None


@record(api.PhenotypeT, frozen=False)
class Phenotype:
    """Describe how a cell type divides, dies, moves, and interacts with fields."""

    cycle: Cycle | None = None
    death: Sequence[DeathModel] | None = None
    motility: Motility | None = None
    volume: Volume | None = None
    mechanics: Mechanics | None = None
    secretion: Sequence[Secretion] | None = None
    metabolism: Metabolism | None = None
    intracellular_chemistry: IntracellularChemistry | None = None
    protein_synthesis: ProteinSynthesis | None = None
    growth: GrowthControl | None = None
    adaptation: HypoxiaResponse | None = None
    matrix_response: ContactGuidance | None = None
    plate_attachment: PlateAttachment | None = None
    spreading: CellSpreading | None = None


@record(api.CellPositionsT, kw_only=False)
class InlinePositions:
    """Starting cell positions and per-cell state in native CSV column order."""

    csv_data: str

    def __post_init__(self):
        if not isinstance(self.csv_data, str) or not self.csv_data.strip() or "\0" in self.csv_data:
            raise ValueError("Inline positions require nonempty CSV text")


class InitialConditions:
    """A starting population spans Model.user_parameters and Model.initial_conditions."""

    def __init__(self, *, cells_per_type: int | None = None,
                 positions: str | PathLike[str] | InlinePositions | CellPlate | None = None,
                 load_positions: bool | None = None):
        self._object = api.ModelT()
        if cells_per_type is not None:
            self._object.userParameters = [api.UserParameterEntryT(
                key="number_of_cells", value=api.UserParameterT(type="int", value=str(cells_per_type))
            )]
        if positions is not None or load_positions is not None:
            source = api.CellPositionsT(enabled=load_positions)
            if isinstance(positions, CellPlate):
                plate = positions.to_object()
                source.cells, source.defaults = plate.cells, plate.defaults
            elif isinstance(positions, InlinePositions):
                source.type, source.csvData = "csv", positions.csv_data
            elif positions is not None:
                source.type, source.filename = "csv", str(positions)
            self._object.initialConditions = api.InitialConditionsT(cellPositions=source)

    def to_object(self):
        return self._object

    @property
    def cells_per_type(self):
        if self._object.userParameters:
            return int(self._object.userParameters[0].value.value)
        return None

    @property
    def load_positions(self):
        if self._object.initialConditions:
            return self._object.initialConditions.cellPositions.enabled
        return None

    @property
    def positions(self):
        if not self._object.initialConditions:
            return None
        source = self._object.initialConditions.cellPositions
        if source.cells is not None:
            return CellPlate._wrap(api.PlateT(cells=source.cells, defaults=source.defaults))
        if source.csvData is not None:
            return InlinePositions._wrap(source)
        return source.filename


def _number_fields(config_type, settings, *, omit=(), integers=()):
    return {
        item.name: (int if item.name in integers else float)(settings[item.name])
        for item in fields(config_type)
        if item.name not in omit and item.name in settings
    }


def _enabled(settings: Mapping[str, Any], key: str = "enabled") -> bool:
    return str(settings.get(key, False)).lower() == "true"


def _read_phases(settings, *, transition_key="phase_transition_rates"):
    durations = [
        PhaseDuration(index=int(row["index"]), duration=float(row["value"]),
                      fixed_duration=_enabled(row, "fixed_duration"),
                      erlang_stages=int(str(row["erlang_stages"])) if "erlang_stages" in row else None)
        for row in settings.get("phase_durations", ())
    ]
    timed = {duration.index for duration in durations}
    transitions = [
        PhaseTransition(start_index=int(row["start_index"]), end_index=int(row["end_index"]),
                        rate=float(row["value"]), fixed_duration=_enabled(row, "fixed_duration"))
        for row in settings.get(transition_key, ())
        if int(row["start_index"]) not in timed
    ]
    return {"transitions": transitions or None, "durations": durations or None}


def _read_cycle(settings: Mapping[str, Any]) -> Cycle | None:
    code = str(settings.get("code", ""))
    name = str(settings.get("name", "")).lower()
    if code in ("3", "4"):
        code = "5"
    cycle = next((model for model, (model_code, model_name) in _CYCLE_MODELS.items()
                  if code == str(model_code) or (not code and name == model_name)), None)
    if cycle is None:
        return None
    asymmetric = settings.get("standard_asymmetric_division", {})
    probabilities = {
        row["name"]: float(row["value"]) for row in asymmetric.get("probabilities", ())
    } if _enabled(asymmetric) else None
    return Cycle(
        model=cycle, asymmetric_division=probabilities,
        initial_phase=int(settings["initial_phase"]) if "initial_phase" in settings else None,
        initial_elapsed=float(settings["initial_elapsed"]) if "initial_elapsed" in settings else None,
        **_read_phases(settings),
    )


def _read_death(settings: Mapping[str, Any]) -> DeathModel | None:
    code = str(settings.get("code", ""))
    name = str(settings.get("name", "")).lower()
    if code == "100" or (not code and name == "apoptosis"):
        model = "apoptosis"
    elif code == "101" or (not code and name == "necrosis"):
        model = "necrosis"
    else:
        return None
    parameters = settings.get("parameters")
    transition_key = "transition_rates" if "transition_rates" in settings else "phase_transition_rates"
    return DeathModel(
        model=model,
        rate=float(settings.get("death_rate", 0)),
        parameters=DeathParameters(**_number_fields(DeathParameters, parameters)) if parameters is not None else None,
        **_read_phases(settings, transition_key=transition_key),
    )


def _read_motility(settings: Mapping[str, Any]) -> Motility:
    options = settings.get("options", {})
    values = _number_fields(Motility, settings, omit=("enabled", "use_2d", "chemotaxis", "advanced_chemotaxis"))
    for name, key in (("enabled", "enabled"), ("use_2d", "use_2D")):
        if key in options:
            values[name] = _enabled(options, key)
    advanced = options.get("advanced_chemotaxis", {})
    simple = options.get("chemotaxis", {})
    if _enabled(advanced):
        values["advanced_chemotaxis"] = AdvancedChemotaxis(
            sensitivities={row["substrate"]: float(row["value"]) for row in advanced.get("chemotactic_sensitivities", ())},
            normalize_each_gradient=_enabled(advanced, "normalize_each_gradient"),
        )
    elif "substrate" in simple:
        values["chemotaxis"] = Chemotaxis(
            substrate=simple["substrate"], direction=int(simple.get("direction", 1)), enabled=_enabled(simple)
        )
    return Motility(**values)


def _read_mechanics(settings: Mapping[str, Any]) -> Mechanics:
    values = _number_fields(
        Mechanics,
        settings,
        omit=("cell_adhesion_affinities", "relative_equilibrium_distance", "absolute_equilibrium_distance"),
        integers=("maximum_number_of_attachments",),
    )
    if "cell_adhesion_affinities" in settings:
        values["cell_adhesion_affinities"] = {
            row["name"]: float(row["value"]) for row in settings["cell_adhesion_affinities"]
        }
    options = settings.get("options", {})
    for key in ("absolute_equilibrium_distance", "relative_equilibrium_distance"):
        distance = options.get(f"set_{key}", {})
        if _enabled(distance):
            values.pop("cell_cell_adhesion_strength", None)
            values[key] = float(distance["value"])
            break
    return Mechanics(**values)


def _read_phenotype(settings: Mapping[str, Any]) -> Phenotype:
    return Phenotype(
        cycle=_read_cycle(settings["cycle"]) if "cycle" in settings else None,
        death=[
            model for row in settings["death"] if (model := _read_death(row)) is not None
        ] if "death" in settings else None,
        motility=_read_motility(settings["motility"]) if "motility" in settings else None,
        volume=Volume(**_number_fields(Volume, settings["volume"])) if "volume" in settings else None,
        mechanics=_read_mechanics(settings["mechanics"]) if "mechanics" in settings else None,
        secretion=[
            Secretion(name=row["name"], **_number_fields(Secretion, row, omit=("name",)))
            for row in settings["secretion"]
        ] if "secretion" in settings else None,
        metabolism=Metabolism._read(settings["metabolism"]) if "metabolism" in settings else None,
        intracellular_chemistry=IntracellularChemistry._read(settings["intracellular_chemistry"])
        if "intracellular_chemistry" in settings else None,
        protein_synthesis=ProteinSynthesis._read(settings["protein_synthesis"])
        if "protein_synthesis" in settings else None,
        growth=GrowthControl._read(settings["growth"]) if "growth" in settings else None,
        spreading=CellSpreading.read(settings["spreading"]) if settings.get("spreading") else None,
        plate_attachment=PlateAttachment.read(settings["plate_attachment"]) if settings.get("plate_attachment") else None,
        adaptation=HypoxiaResponse(
            oxygen=settings["adaptation"]["oxygen"],
            **_number_fields(HypoxiaResponse, settings["adaptation"], omit=("oxygen",)),
        ) if "adaptation" in settings else None,
        matrix_response=ContactGuidance(strength=float(settings["matrix_response"]["strength"]))
        if "matrix_response" in settings else None,
    )
