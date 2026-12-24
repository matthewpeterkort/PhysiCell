"""Author, import, and simulate a PhysiCell model."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from os import PathLike
from pathlib import Path, PurePath
from typing import Any, Literal

import yaml

from ._plate_fields import NATIVE_PLATE_FIELDS
from ._settings import native_settings
from ._xml import xml_to_yaml
from .biology import (
    BoundaryChange,
    BufferModel,
    ContactGuidance,
    FiberMatrix,
    GrowthControl,
    HypoxiaResponse,
    MediumChange,
    Metabolism,
    PerfusedVessels,
)
from .chemistry import IntracellularChemistry, _substeps
from .composition.sources import input_location
from .config import (
    Cycle,
    DeathModel,
    InitialConditions,
    InlinePositions,
    Mechanics,
    Motility,
    Phenotype,
    Secretion,
    Volume,
    _read_phenotype,
)
from .config_schema import validate_config
from .fluid import WellFluid, validate_fluid
from .plate import CellSpreading, FiniteVoronoi, PlateAttachment, PlateSurface, PlateWash, validate_plate
from .plating import CellPlate
from .protein import ProteinSynthesis, validate_model_settings
from .runner import RunResult, _simulate


def _valid_seed(seed: int) -> bool:
    return type(seed) is int and 0 <= seed < 2**32


class _ModelLoader(getattr(yaml, "CBaseLoader", yaml.BaseLoader)):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"{node.start_mark}: duplicate model setting")
        return mapping


class _ModelDumper(yaml.SafeDumper):
    def represent_scalar(self, tag, value, style=None):
        # The native reader consumes scalar text. Emit it consistently for both
        # imported settings and values authored with Python types.
        return super().represent_scalar("tag:yaml.org,2002:str", value, style)


_ModelDumper.add_multi_representer(
    PurePath, lambda dumper, value: dumper.represent_str(str(value))
)


@dataclass(kw_only=True)
class Domain:
    """Spatial bounds and voxel spacing in model length units."""

    x_min: float = -100
    x_max: float = 100
    y_min: float = -100
    y_max: float = 100
    z_min: float = -100
    z_max: float = 100
    dx: float = 20
    dy: float = 20
    dz: float = 20
    use_2d: bool = False

    def _settings(self) -> dict[str, Any]:
        settings = asdict(self)
        settings["use_2D"] = settings.pop("use_2d")
        return settings


@dataclass(kw_only=True)
class TimeSettings:
    """Duration, time steps, and unit labels."""

    duration: float
    time_units: str = "min"
    space_units: str = "micron"
    dt_diffusion: float = 0.01
    dt_mechanics: float = 0.1
    dt_phenotype: float = 6

    def _settings(self) -> dict[str, Any]:
        settings = asdict(self)
        settings["max_time"] = settings.pop("duration")
        return settings


@dataclass(kw_only=True)
class Substrate:
    """A named field with an initial concentration and transport coefficients."""

    name: str
    initial_concentration: float = 0
    diffusion_coefficient: float = 0
    decay_rate: float = 0
    units: str = "dimensionless"

    def _settings(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "units": self.units,
            "initial_condition": self.initial_concentration,
            "physical_parameter_set": {
                "diffusion_coefficient": self.diffusion_coefficient,
                "decay_rate": self.decay_rate,
            },
        }


def _merge_settings(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(target.get(key), dict) and isinstance(value, dict):
            _merge_settings(target[key], value)
        else:
            target[key] = value


class CellType:
    """A named cell type. Configure it before or after adding it to a model."""

    def __init__(
        self,
        *,
        name: str,
        id: int,
        phenotype: Phenotype | Mapping[str, Any] | None = None,
        custom_data: Mapping[str, Any] | None = None,
        parent_type: str | None = None,
        initial_parameter_distributions: Mapping[str, Any] | None = None,
    ):
        phenotype_settings = phenotype._settings() if isinstance(phenotype, Phenotype) else dict(phenotype or {})
        self._definition: dict[str, Any] = {
            "name": name,
            "ID": id,
            "phenotype": deepcopy(phenotype_settings),
            "custom_data": deepcopy(dict(custom_data or {})),
        }
        if parent_type is not None:
            self._definition["parent_type"] = parent_type
        if initial_parameter_distributions:
            self._definition["initial_parameter_distributions"] = deepcopy(dict(initial_parameter_distributions))

    @classmethod
    def _from_settings(cls, definition: dict[str, Any]) -> CellType:
        cell_type = cls.__new__(cls)
        cell_type._definition = definition
        return cell_type

    @property
    def name(self) -> str:
        return self._definition["name"]

    @property
    def id(self) -> int:
        return int(self._definition["ID"])

    @property
    def phenotype(self) -> Phenotype:
        """Read configured fields as a detached value. Use configure() to apply edits."""
        return _read_phenotype(self._definition.get("phenotype", {}))

    def configure(
        self,
        *,
        cycle: Cycle | None = None,
        death: Sequence[DeathModel] | None = None,
        motility: Motility | None = None,
        volume: Volume | None = None,
        mechanics: Mechanics | None = None,
        secretion: Sequence[Secretion] | None = None,
        metabolism: Metabolism | None = None,
        intracellular_chemistry: IntracellularChemistry | None = None,
        protein_synthesis: ProteinSynthesis | None = None,
        growth: GrowthControl | None = None,
        adaptation: HypoxiaResponse | None = None,
        matrix_response: ContactGuidance | None = None,
        plate_attachment: PlateAttachment | None = None,
        spreading: CellSpreading | None = None,
    ) -> None:
        """Update supplied settings. A cycle or sequence replaces its previous value."""
        updates = Phenotype(
            cycle=cycle, death=death, motility=motility, volume=volume, mechanics=mechanics,
            secretion=secretion, metabolism=metabolism, growth=growth,
            intracellular_chemistry=intracellular_chemistry,
            protein_synthesis=protein_synthesis,
            adaptation=adaptation, matrix_response=matrix_response, plate_attachment=plate_attachment,
            spreading=spreading,
        )._settings()
        existing = self._definition.setdefault("phenotype", {})
        for key in ("cycle", "metabolism", "intracellular_chemistry", "protein_synthesis",
                    "growth", "adaptation", "matrix_response", "plate_attachment", "spreading"):
            if key in updates:
                existing[key] = updates.pop(key)
        motility_options = updates.get("motility", {}).get("options", {})
        existing_options = existing.get("motility", {}).get("options", {})
        for selected, other in (("chemotaxis", "advanced_chemotaxis"), ("advanced_chemotaxis", "chemotaxis")):
            if motility_options.get(selected, {}).get("enabled"):
                existing_options.pop(other, None)
        _merge_settings(existing, updates)


def _resolve_filename(section: Any, root: Path, *, key: str = "filename", use_folder: bool = False) -> None:
    if isinstance(section, dict) and isinstance(section.get(key), (str, PurePath)) and section[key]:
        folder = section.get("folder", "") if use_folder else ""
        if isinstance(folder, (str, PurePath)):
            section[key] = str(root / folder / section[key])
            if use_folder:
                section.pop("folder", None)


def _validate_inline_csv(section, label):
    if not isinstance(section, dict) or "csv_data" not in section or str(section.get("enabled", False)).lower() != "true":
        return
    data = section["csv_data"]
    if not isinstance(data, str) or not data.strip() or "\0" in data or section.get("filename") or "folder" in section:
        raise ValueError(f"Provide nonempty {label}.csv_data without a filename or folder")


class Model:
    """An editable model that can be built in Python or loaded from a settings file.

    The typed constructor arguments populate common settings. The editable
    `settings` mapping provides access to the full standalone model schema.
    Typed arguments override their corresponding entries in `settings`.
    Imported scalar values retain their original text.
    """

    def __init__(
        self,
        *,
        domain: Domain | None = None,
        time: TimeSettings | None = None,
        substrates: Sequence[Substrate | Mapping[str, Any]] | None = None,
        cell_types: Sequence[CellType | Mapping[str, Any]] | None = None,
        seed: int | Literal["random", "system_clock"] | None = None,
        initial_conditions: InitialConditions | None = None,
        matrix: FiberMatrix | None = None,
        vascular_supply: PerfusedVessels | None = None,
        boundary_schedule: Sequence[BoundaryChange] | None = None,
        medium_schedule: Sequence[MediumChange] | None = None,
        well_fluid: WellFluid | None = None,
        buffer_model: BufferModel | None = None,
        track_lineage: bool | None = None,
        track_medium: bool | None = None,
        plate_washes: Sequence[PlateWash] | None = None,
        plate_surface: PlateSurface | None = None,
        finite_voronoi: FiniteVoronoi | None = None,
        settings: Mapping[str, Any] | None = None,
        input_root: str | PathLike[str] | None = None,
    ):
        self.input_root = Path(input_root).resolve() if input_root is not None else Path.cwd()
        self.settings: dict[str, Any] = deepcopy(dict(settings)) if settings is not None else {}
        if matrix is not None:
            self.settings["matrix"] = asdict(matrix)
        if vascular_supply is not None:
            self.settings["vascular_supply"] = {
                "geometry": vascular_supply.geometry,
                "exchange": [asdict(item) for item in vascular_supply.exchange],
            }
        if boundary_schedule is not None:
            self.settings["boundary_schedule"] = [asdict(change) for change in boundary_schedule]
        if well_fluid is not None:
            if not isinstance(well_fluid, WellFluid):
                raise TypeError("Expected WellFluid")
            self.settings["well_fluid"] = well_fluid._settings()
        if medium_schedule is not None:
            events = []
            for change in medium_schedule:
                event = asdict(change)
                if change.action != "replace":
                    del event["concentration"]
                events.append(event)
            self.settings["medium_schedule"] = events
        if buffer_model is not None:
            if not isinstance(buffer_model, BufferModel):
                raise TypeError("buffer_model must be a BufferModel")
            self.settings["buffer_model"] = buffer_model._settings()
        if plate_surface is not None:
            self.settings["plate_surface"] = plate_surface._settings()
        if finite_voronoi is not None:
            self.settings["finite_voronoi"] = native_settings(finite_voronoi)
        if plate_washes is not None:
            self.settings["plate_washes"] = [asdict(wash) for wash in plate_washes]
        if track_medium is not None:
            if type(track_medium) is not bool:
                raise TypeError("track_medium must be a boolean")
            self.settings["track_medium"] = track_medium
        if track_lineage is not None:
            self.settings["track_lineage"] = track_lineage
        if domain is not None:
            self.settings.setdefault("domain", {}).update(domain._settings())
        if time is not None:
            self.settings.setdefault("overall", {}).update(time._settings())
        if substrates is not None:
            self.settings.setdefault("microenvironment_setup", {})["substrates"] = [
                item._settings() if isinstance(item, Substrate) else deepcopy(dict(item))
                for item in substrates
            ]
        if cell_types is not None:
            self.settings["cell_definitions"] = [
                item._definition if isinstance(item, CellType) else deepcopy(dict(item))
                for item in cell_types
            ]
        if initial_conditions is not None:
            self.configure_initial_conditions(initial_conditions)
        if seed is not None:
            if not _valid_seed(seed) and seed not in ("random", "system_clock"):
                raise ValueError("Expected an unsigned 32-bit seed or a clock seed")
            parameters = self.settings.get("user_parameters", {})
            legacy_seed = parameters.get("random_seed", {})
            if legacy_seed.get("type") == "int":
                parameters.pop("random_seed")
            self.settings.setdefault("options", {})["random_seed"] = seed

    @property
    def cell_types(self) -> tuple[CellType, ...]:
        """Cell types in model order."""
        return tuple(CellType._from_settings(definition) for definition in self.settings.get("cell_definitions", ()))

    def get_cell_type(self, name: str) -> CellType:
        """Find a cell type by name."""
        cell_types = self.cell_types
        for cell_type in cell_types:
            if cell_type.name == name:
                return cell_type
        available = ", ".join(cell_type.name for cell_type in cell_types)
        raise KeyError(f"Unknown cell type {name!r}. Available cell types: {available or '(none)'}")

    def configure_initial_conditions(self, conditions: InitialConditions) -> None:
        """Change the starting population or positions file."""
        if conditions.cells_per_type is not None:
            self.settings.setdefault("user_parameters", {})["number_of_cells"] = {
                "type": "int",
                "value": conditions.cells_per_type,
            }
        elif conditions.positions is not None:
            self.settings.setdefault("user_parameters", {}).setdefault(
                "number_of_cells", {"type": "int", "value": 0}
            )
        if conditions.positions is not None or conditions.load_positions is not None:
            positions = self.settings.setdefault("initial_conditions", {}).setdefault("cell_positions", {})
            if conditions.positions is not None:
                for key in ("cells", "defaults", "csv_data", "filename", "folder", "type"):
                    positions.pop(key, None)
                source = conditions.positions
                if isinstance(source, CellPlate):
                    positions.update(asdict(source))
                elif isinstance(source, InlinePositions):
                    positions.update(type="csv", csv_data=source.csv_data)
                else:
                    positions.update(type="csv", filename=Path(source))
                positions["enabled"] = True
            if conditions.load_positions is not None:
                positions["enabled"] = conditions.load_positions

    @property
    def duration(self) -> float:
        """The requested simulation duration in the model's time units."""
        return float(self.settings["overall"]["max_time"])

    @duration.setter
    def duration(self, value: float) -> None:
        self.settings.setdefault("overall", {})["max_time"] = value

    @classmethod
    def from_profiles(cls, *profiles, input_root=None):
        """Assemble a single standalone model from ordered profiles or YAML paths."""
        from .composition.model import resolve_model

        root = Path(input_root or ".").resolve()
        settings, _ = resolve_model(profiles, root)
        model = cls(settings=settings, input_root=root)
        model.validate()
        return model

    def inspect_chemistry(self, *, capacity: int, precision: str):
        """Report the active allocation policy and estimates for internal pools and row scratch."""
        from .composition.inspection import inspect_model

        self.validate()
        return inspect_model(self.settings, capacity=capacity, precision=precision)

    @classmethod
    def from_yaml(
        cls, path: str | PathLike[str], *, input_root: str | PathLike[str] | None = None
    ) -> Model:
        """Load a native model or a named model in an experiment.yaml#record catalog."""
        filename, record = input_location(path)
        source = filename.absolute()
        return cls._from_text(source.read_text(encoding="utf-8"), source, input_root, record)

    @classmethod
    def from_xml(
        cls, path: str | PathLike[str], *, input_root: str | PathLike[str] | None = None
    ) -> Model:
        """Import legacy PhysiCell XML using the standalone converter."""
        source = Path(path).absolute()
        return cls._from_text(xml_to_yaml(ET.parse(source).getroot()), source, input_root)

    @classmethod
    def _from_text(cls, text: str, source: Path, input_root: str | PathLike[str] | None,
                   record: str | None = None) -> Model:
        settings = yaml.load(text, Loader=_ModelLoader)
        if record is not None:
            try:
                settings = settings["records"][record]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Unknown YAML record {record!r} in {source}") from exc
        if not isinstance(settings, dict):
            raise ValueError(f"{source}: expected a model settings mapping")
        model = cls(settings=settings, input_root=source.parent if input_root is None else input_root)
        model.validate()
        return model

    def to_yaml(self) -> str:
        """Serialize the model with absolute paths for standalone input files."""
        self.validate()
        settings = deepcopy(self.settings)
        initial = settings.get("initial_conditions", {})
        if isinstance(initial, dict):
            _resolve_filename(initial.get("cell_positions"), self.input_root, use_folder=True)
        microenvironment = settings.get("microenvironment_setup", {})
        if isinstance(microenvironment, dict):
            options = microenvironment.get("options", {})
            if isinstance(options, dict):
                _resolve_filename(options.get("initial_condition"), self.input_root)
        rules = settings.get("cell_rules")
        if isinstance(rules, (list, tuple)):
            for rule in rules:
                _resolve_filename(rule, self.input_root, use_folder=True)
        for key in ("matrix", "vascular_supply"):
            _resolve_filename(settings.get(key), self.input_root, key="geometry")
        insertions = settings.get("cell_insertions")
        if isinstance(insertions, (list, tuple)):
            for insertion in insertions:
                _resolve_filename(insertion, self.input_root, key="positions")
        return yaml.dump(settings, Dumper=_ModelDumper, sort_keys=False, allow_unicode=True)

    def validate(self) -> None:
        """Validate ATP coupling and protein references on effective cell definitions."""
        if "extensions" in self.settings:
            raise ValueError("Compiled model extensions have been removed. Remove extensions and use built-in model settings.")
        for definition in self.settings.get("cell_definitions", ()):
            chemistry = definition.get("phenotype", {}).get("intracellular_chemistry", {})
            if chemistry and "substeps" in chemistry:
                _substeps(chemistry["substeps"])
        initial = self.settings.get("initial_conditions")
        if isinstance(initial, dict):
            positions = initial.get("cell_positions")
            _validate_inline_csv(positions, "cell_positions")
            if isinstance(positions, dict) and str(positions.get("enabled", False)).lower() == "true":
                if "cells" in positions:
                    if unexpected := positions.keys() - NATIVE_PLATE_FIELDS:
                        raise ValueError(f"Unexpected fields in named cell_positions: {', '.join(sorted(unexpected))}")
                    CellPlate(cells=positions["cells"], defaults=positions.get("defaults", {}))
                elif "defaults" in positions or "plate" in positions:
                    raise ValueError("Native cell positions require cells alongside plate defaults")
        rules = self.settings.get("cell_rules")
        if isinstance(rules, (list, tuple)):
            for rule in rules:
                _validate_inline_csv(rule, "cell_rules")
        validate_fluid(self.settings)
        validate_plate(self.settings)
        validate_model_settings(self.settings)
        validate_config(self.settings, "model", "modelShape", source="native model")
        if "flux_columns" in self.settings.get("save", {}).get("full_data", {}):
            from .composition.inspection import validate_flux_columns
            validate_flux_columns(self.settings)

    def simulate(
        self,
        *,
        output_dir: str | PathLike[str],
        snapshots: bool | None = None,
        snapshot_format: Literal["legacy", "compact"] | None = None,
        cell_capacity: int | None = None,
        gpus: int | None = None,
        host_volume_slots: int = 0,
        host_columns: bool = False,
        checkpoint_interval: float | None = None,
        resume_from: str | PathLike[str] | None = None,
    ) -> RunResult:
        """Simulate the model and save the settings and results in a new directory."""
        return _simulate(
            self.to_yaml(),
            output_dir=output_dir,
            snapshots=snapshots,
            snapshot_format=snapshot_format,
            cell_capacity=cell_capacity,
            gpus=gpus,
            host_volume_slots=host_volume_slots,
            host_columns=host_columns,
            checkpoint_interval=checkpoint_interval,
            resume_from=resume_from,
        )
