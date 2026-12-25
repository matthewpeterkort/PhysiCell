"""Author, import, and simulate a PhysiCell model."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from os import PathLike
from pathlib import Path, PurePath
from typing import Any, Literal

import flatbuffers
import physicell_api as api
import yaml
from physicell_api._contract import NATIVE_KEYS as NATIVE_PLATE_FIELDS

from . import messages
from ._records import record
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
from .config import (
    Cycle,
    DeathModel,
    InitialConditions,
    Mechanics,
    Motility,
    Phenotype,
    Secretion,
    Volume,
    _read_phenotype,
)
from .fluid import WellFluid, validate_fluid
from .plate import CellSpreading, FiniteVoronoi, PlateAttachment, PlateSurface, PlateWash, validate_plate
from .plating import CellPlate
from .protein import ProteinSynthesis, validate_model_settings
from .runner import RunResult, _simulate


def _valid_seed(seed: int) -> bool:
    return type(seed) is int and 0 <= seed < 2**32


class _ModelDumper(yaml.SafeDumper):
    def represent_scalar(self, tag, value, style=None):
        # The native reader consumes scalar text. Emit it consistently for both
        # imported settings and values authored with Python types.
        return super().represent_scalar("tag:yaml.org,2002:str", value, style)


_ModelDumper.add_multi_representer(
    PurePath, lambda dumper, value: dumper.represent_str(str(value))
)


@record(api.DomainT, frozen=False, use_2d="use_2D")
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


@record(api.OverallT, frozen=False, duration="max_time")
class TimeSettings:
    """Duration, time steps, and unit labels."""

    duration: float
    time_units: str = "min"
    space_units: str = "micron"
    dt_diffusion: float = 0.01
    dt_mechanics: float = 0.1
    dt_phenotype: float = 6


@record(api.SubstrateT, frozen=False, initial_concentration="initial_condition",
        diffusion_coefficient="physical_parameter_set.diffusion_coefficient",
        decay_rate="physical_parameter_set.decay_rate")
class Substrate:
    """A named field with an initial concentration and transport coefficients."""

    name: str
    initial_concentration: float = 0
    diffusion_coefficient: float = 0
    decay_rate: float = 0
    units: str = "dimensionless"


def _merge_settings(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(target.get(key), Mapping) and isinstance(value, dict):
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
        self._object = api.CellDefinitionT(
            name=name, id=id, parentType=parent_type,
            phenotype=messages.to_object(phenotype or {}, "Phenotype"),
            customData=messages.to_object(custom_data or {}, "[CustomDatumEntry]"),
            initialParameterDistributions=messages.to_object(
                initial_parameter_distributions, "ParameterDistributions"
            ),
        )

    def to_object(self) -> api.CellDefinitionT:
        return self._object

    @property
    def _definition(self):
        return messages.Settings(self._object)

    @classmethod
    def _from_object(cls, definition: api.CellDefinitionT) -> CellType:
        cell_type = cls.__new__(cls)
        cell_type._object = definition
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
        return _read_phenotype(messages.plain(self._definition.get("phenotype", {})))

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
        ).to_object()
        existing = self._definition.setdefault("phenotype", {})
        for key, (attr, kind) in messages.members("Phenotype").items():
            value = getattr(updates, attr)
            if value is None:
                continue
            if key in ("volume", "mechanics", "motility") and key in existing:
                patch = messages.from_object(value, kind)
                options = patch.get("options", {})
                current = existing[key].get("options", {})
                for selected, other in (("chemotaxis", "advanced_chemotaxis"), ("advanced_chemotaxis", "chemotaxis")):
                    if options.get(selected, {}).get("enabled"):
                        current.pop(other, None)
                _merge_settings(existing[key], patch)
            else:
                setattr(self._object.phenotype, attr, value)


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
        self._object = messages.to_object(settings if settings is not None else {})
        if well_fluid is not None and not isinstance(well_fluid, WellFluid):
            raise TypeError("Expected WellFluid")
        if buffer_model is not None and not isinstance(buffer_model, BufferModel):
            raise TypeError("buffer_model must be a BufferModel")
        for key, value in (
            ("matrix", matrix), ("vascular_supply", vascular_supply), ("boundary_schedule", boundary_schedule),
            ("well_fluid", well_fluid), ("medium_schedule", medium_schedule), ("buffer_model", buffer_model),
            ("plate_surface", plate_surface), ("finite_voronoi", finite_voronoi), ("plate_washes", plate_washes),
            ("domain", domain), ("overall", time), ("cell_definitions", cell_types),
        ):
            if value is not None:
                self.settings[key] = value
        if track_medium is not None:
            if type(track_medium) is not bool:
                raise TypeError("track_medium must be a boolean")
            self.settings["track_medium"] = track_medium
        if track_lineage is not None:
            self.settings["track_lineage"] = track_lineage
        if substrates is not None:
            self.settings.setdefault("microenvironment_setup", {})["substrates"] = substrates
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
    def settings(self):
        """Editable YAML names over the live model."""
        return messages.Settings(self._object)

    @property
    def cell_types(self) -> tuple[CellType, ...]:
        """Cell types in model order."""
        return tuple(CellType._from_object(definition) for definition in self._object.cellDefinitions or ())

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
        patch = conditions.to_object()
        if patch.userParameters:
            self.settings.setdefault("user_parameters", {})["number_of_cells"] = patch.userParameters[0].value
        if patch.initialConditions:
            source = patch.initialConditions.cellPositions
            if source.cells is not None or source.filename is not None or source.csvData is not None:
                self.settings.setdefault("user_parameters", {}).setdefault(
                    "number_of_cells", {"type": "int", "value": 0}
                )
                self._object.initialConditions = deepcopy(patch.initialConditions)
                if source.enabled is None:
                    self._object.initialConditions.cellPositions.enabled = True
            elif source.enabled is not None:
                initial = self.settings.setdefault("initial_conditions", {})
                initial.setdefault("cell_positions", {})["enabled"] = source.enabled

    @property
    def duration(self) -> float:
        """The requested simulation duration in the model's time units."""
        return float(self.settings["overall"]["max_time"])

    @duration.setter
    def duration(self, value: float) -> None:
        self.settings.setdefault("overall", {})["max_time"] = value

    def inspect_chemistry(self, *, capacity: int, precision: str):
        """Report the active allocation policy and estimates for internal pools and row scratch."""
        from .composition.inspection import inspect_model

        return inspect_model(self._validated_settings(), capacity=capacity, precision=precision)

    @classmethod
    def from_yaml(
        cls, path: str | PathLike[str], *, input_root: str | PathLike[str] | None = None
    ) -> Model:
        """Load a YAML model. Relative inputs default to the file's directory."""
        source = Path(path).absolute()
        return cls._from_text(source.read_text(encoding="utf-8"), source, input_root)

    @classmethod
    def from_xml(
        cls, path: str | PathLike[str], *, input_root: str | PathLike[str] | None = None
    ) -> Model:
        """Import legacy PhysiCell XML using the standalone converter."""
        source = Path(path).absolute()
        return cls._from_text(xml_to_yaml(ET.parse(source).getroot()), source, input_root)

    @classmethod
    def _from_text(cls, text: str, source: Path, input_root: str | PathLike[str] | None) -> Model:
        settings = yaml.load(text, Loader=messages.SettingsLoader)
        if not isinstance(settings, dict):
            raise ValueError(f"{source}: expected a model settings mapping")
        model = cls(settings=settings, input_root=source.parent if input_root is None else input_root)
        model.validate()
        return model

    def to_object(self) -> api.ModelT:
        """Return the live FlatBuffers model after validation."""
        self.validate()
        return self._object

    @classmethod
    def from_object(cls, obj: api.ModelT, *, input_root: str | PathLike[str] | None = None) -> Model:
        """Import a generated object, including objects unpacked from a binary buffer."""
        if not isinstance(obj, api.ModelT):
            raise TypeError("Expected ModelT")
        model = cls(input_root=input_root)
        model._object = obj
        model.validate()
        return model

    def to_yaml(self) -> str:
        """Serialize the model with absolute paths for standalone input files."""
        settings = self._validated_settings()
        self._resolve_paths(settings)
        return yaml.dump(settings, Dumper=_ModelDumper, sort_keys=False, allow_unicode=True)

    def to_bytes(self) -> bytes:
        """Pack validated engine input with absolute paths, leaving authored paths intact."""
        settings = self._validated_settings()
        obj = self._object
        # Only replace sections whose filenames need resolution. Pack all other
        # fields directly from the live object, including explicitly empty vectors.
        self._resolve_paths(settings)
        for key in ("initial_conditions", "microenvironment_setup", "cell_rules", "matrix",
                    "vascular_supply", "cell_insertions"):
            if key in settings and settings[key] != self.settings[key]:
                if obj is self._object:
                    obj = copy(obj)
                messages.Settings(obj)[key] = settings[key]
        builder = flatbuffers.Builder(1024)
        builder.Finish(obj.Pack(builder))
        return bytes(builder.Output())

    def _resolve_paths(self, settings):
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

    def validate(self) -> None:
        """Validate ATP coupling and protein references on effective cell definitions."""
        self._validated_settings()

    def _validated_settings(self):
        messages.validate(self._object)
        settings = messages.from_object(self._object)
        for definition in settings.get("cell_definitions", ()):
            chemistry = definition.get("phenotype", {}).get("intracellular_chemistry", {})
            if chemistry and "substeps" in chemistry:
                _substeps(chemistry["substeps"])
        initial = settings.get("initial_conditions")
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
        for index, insertion in enumerate(settings.get("cell_insertions", ())):
            if "positions" in insertion:
                if "cells" in insertion or "defaults" in insertion:
                    raise ValueError(f"cell_insertions[{index}]: positions conflicts with cells or defaults")
            elif not insertion.get("cells"):
                raise ValueError(f"cell_insertions[{index}]: supply positions or nonempty cells")
            else:
                CellPlate(cells=insertion["cells"], defaults=insertion.get("defaults", {}))
        rules = settings.get("cell_rules")
        if isinstance(rules, (list, tuple)):
            for rule in rules:
                _validate_inline_csv(rule, "cell_rules")
        validate_fluid(settings)
        validate_plate(settings)
        validate_model_settings(settings)
        if "flux_columns" in settings.get("save", {}).get("full_data", {}):
            from .composition.inspection import validate_flux_columns
            validate_flux_columns(settings)
        return settings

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
            self.to_bytes(),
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
