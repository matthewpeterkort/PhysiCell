"""Author, import, and simulate a PhysiCell model."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from os import PathLike
from pathlib import Path, PurePath
from typing import Any, Literal

import yaml

from ._xml import xml_to_yaml
from .runner import RunResult, _ModelInput, run


class _ModelLoader(yaml.BaseLoader):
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


@dataclass(kw_only=True)
class CellType:
    """A named cell type and its phenotype and custom settings."""

    name: str
    id: int
    phenotype: Mapping[str, Any] = field(default_factory=dict)
    custom_data: Mapping[str, Any] = field(default_factory=dict)
    parent_type: str | None = None
    initial_parameter_distributions: Mapping[str, Any] = field(default_factory=dict)

    def _settings(self) -> dict[str, Any]:
        settings = {
            "name": self.name,
            "ID": self.id,
            "phenotype": dict(self.phenotype),
            "custom_data": dict(self.custom_data),
        }
        if self.parent_type is not None:
            settings["parent_type"] = self.parent_type
        if self.initial_parameter_distributions:
            settings["initial_parameter_distributions"] = dict(self.initial_parameter_distributions)
        return settings


def _resolve_filename(section: Any, root: Path, *, key: str = "filename", use_folder: bool = False) -> None:
    if isinstance(section, dict) and isinstance(section.get(key), (str, PurePath)) and section[key]:
        folder = section.get("folder", "") if use_folder else ""
        if isinstance(folder, (str, PurePath)):
            section[key] = str(root / folder / section[key])
            if use_folder:
                section.pop("folder", None)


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
        cells_per_type: int | None = None,
        settings: Mapping[str, Any] | None = None,
        input_root: str | PathLike[str] | None = None,
    ):
        self.input_root = Path(input_root).resolve() if input_root is not None else Path.cwd()
        self.settings: dict[str, Any] = deepcopy(dict(settings)) if settings is not None else {}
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
                deepcopy(item._settings() if isinstance(item, CellType) else dict(item))
                for item in cell_types
            ]
        if cells_per_type is not None:
            self.settings.setdefault("user_parameters", {})["number_of_cells"] = {
                "type": "int",
                "value": cells_per_type,
            }
        if seed is not None:
            self.settings.setdefault("options", {})["random_seed"] = seed

    @property
    def duration(self) -> float:
        """The requested simulation duration in the model's time units."""
        return float(self.settings["overall"]["max_time"])

    @duration.setter
    def duration(self, value: float) -> None:
        self.settings.setdefault("overall", {})["max_time"] = value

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
        settings = yaml.load(text, Loader=_ModelLoader)
        if not isinstance(settings, dict):
            raise ValueError(f"{source}: expected a model settings mapping")
        return cls(settings=settings, input_root=source.parent if input_root is None else input_root)

    def to_yaml(self) -> str:
        """Serialize the model with absolute paths for standalone input files."""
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
        insertions = settings.get("cell_insertions")
        if isinstance(insertions, (list, tuple)):
            for insertion in insertions:
                _resolve_filename(insertion, self.input_root, key="positions")
        return yaml.dump(settings, Dumper=_ModelDumper, sort_keys=False, allow_unicode=True)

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
        return run(
            _ModelInput(self.to_yaml()),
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
