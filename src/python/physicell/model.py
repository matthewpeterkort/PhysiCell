"""Edit one generated model and submit it to the native engine."""

from __future__ import annotations

from copy import copy, deepcopy
from os import PathLike, fsdecode
from pathlib import Path
from typing import Literal

import flatbuffers
import yaml

from . import messages
from ._generated import Model as _ModelRecord
from .runner import RunResult, _select_backend, _simulate


class _ModelDumper(yaml.SafeDumper):
    def represent_scalar(self, tag, value, style=None):
        # The native reader consumes scalar text. Emit it consistently for both
        # imported settings and values authored with Python types.
        return super().represent_scalar("tag:yaml.org,2002:str", value, style)


class Model:
    """An editable FlatBuffers model with a live YAML mapping view."""

    def __init__(self, *, input_root=None, seed=None, **fields):
        self._object = _ModelRecord(**fields)
        self._set_input_context(input_root, seed)

    def _set_input_context(self, input_root, seed):
        self.input_root = Path(input_root).resolve() if input_root is not None else Path.cwd()
        if seed is not None:
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("Expected an unsigned 32-bit seed")
            self._object = copy(self._object)
            self._object.options = deepcopy(self._object.options)
            options = self.settings.setdefault("options", {})
            options.pop("clock_seed", None)
            options["seed"] = seed

    @classmethod
    def _from_record(cls, record: _ModelRecord, *, input_root=None, seed=None) -> Model:
        model = cls.__new__(cls)
        model._object = record
        model._set_input_context(input_root, seed)
        model.validate()
        return model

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
        seed: int | None = None,
    ) -> Model:
        """Load a YAML model. Relative inputs default to the file's directory."""
        path = fsdecode(path)
        filename, marker, record = path.rpartition("#")
        source = Path(path).absolute()
        if marker and filename.endswith((".yaml", ".yml")) and not source.is_file():
            if not record:
                raise ValueError(f"Missing YAML record in {path}")
            source = Path(filename).absolute()
        else:
            record = ""
        settings = yaml.load(source.read_text(encoding="utf-8"), Loader=messages.SettingsLoader)
        if record:
            records = settings.get("records") if isinstance(settings, dict) else None
            if not isinstance(records, dict) or record not in records:
                raise ValueError(f"{source}: missing YAML record {record!r}")
            settings = records[record]
        if not isinstance(settings, dict):
            raise ValueError(f"{source}: expected a model settings mapping")
        return cls._from_record(
            messages.to_object(settings),
            input_root=source.parent if input_root is None else input_root,
            seed=seed,
        )

    @classmethod
    def from_bytes(cls, data: bytes, *, input_root: str | PathLike[str] | None = None) -> Model:
        """Load a packed PCM2 model."""
        return cls._from_record(_ModelRecord.InitFromPackedBuf(data), input_root=input_root)

    def to_object(self) -> _ModelRecord:
        """Return the live FlatBuffers model after validation."""
        self.validate()
        return self._object

    def validate(self) -> None:
        """Check schema structure and scalar types. Partial models are allowed."""
        messages.validate(self._object)

    def validate_native(self) -> None:
        """Run C++ model preparation using an installed backend without probing a GPU."""
        buffer = self.to_bytes()
        _select_backend(require_device=False).validate_flatbuffer(buffer)

    def _resolved(self) -> _ModelRecord:
        """Copy only the path-bearing nodes. Large inline plates stay shared."""
        obj = copy(self.to_object())

        def resolve(section, key="filename"):
            if section is None or not (filename := getattr(section, key)):
                return section
            section = copy(section)
            root = self.input_root
            setattr(section, key, str(root / fsdecode(filename)))
            return section

        obj.initial = resolve(obj.initial)
        if obj.fieldOptions:
            obj.fieldOptions = copy(obj.fieldOptions)
            obj.fieldOptions.initialCondition = resolve(obj.fieldOptions.initialCondition)
        if obj.ruleFiles:
            obj.ruleFiles = [resolve(rule_file) for rule_file in obj.ruleFiles]
        obj.matrix = resolve(obj.matrix, "geometry")
        obj.vascularSupply = resolve(obj.vascularSupply, "geometry")
        if obj.insertions:
            obj.insertions = [resolve(row, "positions") for row in obj.insertions]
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
