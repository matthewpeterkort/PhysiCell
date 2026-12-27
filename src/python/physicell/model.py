"""Edit one generated model and submit it to the native engine."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from os import PathLike, fsdecode
from pathlib import Path
from typing import Any, Literal

import flatbuffers
import physicell_api as api
import yaml

from . import messages
from .runner import RunResult, _select_backend, _simulate


class _ModelDumper(yaml.SafeDumper):
    def represent_scalar(self, tag, value, style=None):
        # The native reader consumes scalar text. Emit it consistently for both
        # imported settings and values authored with Python types.
        return super().represent_scalar("tag:yaml.org,2002:str", value, style)


class Model:
    """An editable FlatBuffers model with a live YAML mapping view."""

    def __init__(
        self,
        *,
        settings: Mapping[str, Any] | api.Model | None = None,
        input_root: str | PathLike[str] | None = None,
        seed: int | Literal["random", "system_clock"] | None = None,
    ):
        self.input_root = Path(input_root).resolve() if input_root is not None else Path.cwd()
        self._object = messages.to_object(settings if settings is not None else {})
        if seed is not None:
            if (type(seed) is not int or not 0 <= seed < 2**32) and seed not in ("random", "system_clock"):
                raise ValueError("Expected an unsigned 32-bit seed or a clock seed")
            parameters = self.settings.get("user_parameters", {})
            legacy_seed = parameters.get("random_seed", {})
            if legacy_seed.get("type") == "int":
                parameters.pop("random_seed")
            self.settings.setdefault("options", {})["random_seed"] = seed

    @property
    def settings(self):
        """Editable YAML view retaining scalar spellings. Use to_object() for typed values."""
        return messages.Settings(self._object)

    @property
    def duration(self) -> float:
        """The requested simulation duration in the model's time units."""
        return float(self.settings["overall"]["max_time"])

    @duration.setter
    def duration(self, value: float) -> None:
        self.settings.setdefault("overall", {})["max_time"] = value

    @classmethod
    def from_yaml(
        cls,
        path: str | PathLike[str],
        *,
        input_root: str | PathLike[str] | None = None,
        seed: int | Literal["random", "system_clock"] | None = None,
    ) -> Model:
        """Load a YAML model. Relative inputs default to the file's directory."""
        source = Path(path).absolute()
        settings = yaml.load(source.read_text(encoding="utf-8"), Loader=messages.SettingsLoader)
        if not isinstance(settings, dict):
            raise ValueError(f"{source}: expected a model settings mapping")
        model = cls(settings=settings, input_root=source.parent if input_root is None else input_root, seed=seed)
        model.validate()
        return model

    def to_object(self) -> api.Model:
        """Return the live FlatBuffers model after validation."""
        self.validate()
        return self._object

    @classmethod
    def from_object(cls, obj: api.Model, *, input_root: str | PathLike[str] | None = None) -> Model:
        """Import a generated object, including objects unpacked from a binary buffer."""
        if not isinstance(obj, api.Model):
            raise TypeError("Expected physicell_api.Model")
        model = cls(settings=obj, input_root=input_root)
        model.validate()
        return model

    def validate(self) -> None:
        """Check schema structure and scalar types. Partial models are allowed."""
        messages.validate(self._object)

    def validate_native(self) -> None:
        """Run C++ model preparation using an installed backend without probing a GPU."""
        buffer = self.to_bytes()
        _select_backend(require_device=False).validate_flatbuffer(buffer)

    def _resolved(self) -> api.Model:
        """Copy only the path-bearing nodes. Large inline plates stay shared."""
        obj = copy(self.to_object())

        def resolve(section, key="filename", *, use_folder=False):
            if section is None or not (filename := getattr(section, key)):
                return section
            section = copy(section)
            root = self.input_root
            if use_folder and section.folder is not None:
                root /= fsdecode(section.folder)
                section.folder = None
            setattr(section, key, str(root / fsdecode(filename)))
            return section

        if obj.initialConditions:
            obj.initialConditions = copy(obj.initialConditions)
            initial = obj.initialConditions
            initial.cellPositions = resolve(initial.cellPositions, use_folder=True)
        if obj.microenvironmentSetup and obj.microenvironmentSetup.options:
            obj.microenvironmentSetup = copy(obj.microenvironmentSetup)
            options = copy(obj.microenvironmentSetup.options)
            options.initialCondition = resolve(options.initialCondition)
            obj.microenvironmentSetup.options = options
        if obj.cellRules:
            obj.cellRules = [resolve(rule, use_folder=True) for rule in obj.cellRules]
        obj.matrix = resolve(obj.matrix, "geometry")
        obj.vascularSupply = resolve(obj.vascularSupply, "geometry")
        if obj.cellInsertions:
            obj.cellInsertions = [resolve(row, "positions") for row in obj.cellInsertions]
        return obj

    def to_yaml(self) -> str:
        """Export YAML with absolute paths, leaving authored paths intact."""
        settings = messages.plain(messages.Settings(self._resolved()))
        return yaml.dump(settings, Dumper=_ModelDumper, sort_keys=False, allow_unicode=True)

    def to_bytes(self) -> bytes:
        """Pack the exact engine input with absolute paths."""
        builder = flatbuffers.Builder(1024)
        builder.Finish(self._resolved().Pack(builder), file_identifier=messages.FILE_IDENTIFIER)
        return bytes(builder.Output())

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
