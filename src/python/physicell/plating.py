"""Named starting cells and overrides for native models."""

import csv
import io
import math
import re
from collections.abc import Mapping
from dataclasses import field
from pathlib import Path

import physicell_api as api
import yaml
from physicell_api._contract import CELL_TYPE_FIELD, COORDINATE_COUNT, POSITION_FIELD
from physicell_api._contract import GROUPS as GROUP_FIELDS
from physicell_api._contract import SCALARS as SCALAR_FIELDS

from . import messages
from ._records import record

_POSITION_NUMBER = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_RESERVED_LABELS = SCALAR_FIELDS.keys() | SCALAR_FIELDS.values()
_MEASUREMENT_PREFIXES = tuple(prefix for prefix in GROUP_FIELDS.values() if prefix)


def _mapping(value, context):
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping")
    return value


def _number(value, context):
    try:
        valid = (type(value) in (int, float) or
                 isinstance(value, str) and _POSITION_NUMBER.fullmatch(value)) and math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError(f"{context} must be a finite number")


def _name(value, context):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in ",\r\n\0"):
        raise ValueError(f"Invalid {context}")


def _overrides(cell):
    overrides = {}
    for key_name, value in cell.items():
        if key_name in (POSITION_FIELD, CELL_TYPE_FIELD):
            continue
        if key_name in GROUP_FIELDS:
            prefix = GROUP_FIELDS[key_name]
            for key, amount in _mapping(value, key_name).items():
                _name(key, f"{key_name} name")
                label = prefix + key
                if not prefix and (key in _RESERVED_LABELS or key.startswith(_MEASUREMENT_PREFIXES)):
                    raise ValueError(f"Use the dedicated cell field for {key}")
                _number(amount, f"{key_name}.{key}")
                overrides[label] = amount
        elif key_name in SCALAR_FIELDS:
            _number(value, key_name)
            if key_name == "plate_traction_pN" and float(value) < 0:
                raise ValueError("plate_traction_pN must be nonnegative")
            if key_name == "motility_angle_rad" and not 0 <= float(value) < math.tau:
                raise ValueError("motility_angle_rad must be in [0, 2π)")
            overrides[SCALAR_FIELDS[key_name]] = value
        else:
            raise ValueError(f"Unknown cell field {key_name!r}")

    return overrides


@record(api.PlateT)
class CellPlate:
    """Ordered cells with explicit overrides. Missing fields use the cell definition."""

    cells: tuple[Mapping, ...] | list[Mapping]
    defaults: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.cells, (list, tuple)):
            raise ValueError("Plate cells must be a list")
        defaults = _mapping(self.defaults, "Plate defaults")
        if set(defaults) - {CELL_TYPE_FIELD}:
            raise ValueError(f"Plate defaults accept only {CELL_TYPE_FIELD}")
        if CELL_TYPE_FIELD in defaults:
            _name(defaults[CELL_TYPE_FIELD], f"default {CELL_TYPE_FIELD}")
        for row, cell in enumerate(self.cells, start=1):
            try:
                cell = _mapping(cell, "Cell record")
                _overrides(cell)
                _name(cell.get(CELL_TYPE_FIELD, defaults.get(CELL_TYPE_FIELD)), CELL_TYPE_FIELD)
                if POSITION_FIELD not in cell:
                    raise ValueError(f"Missing required cell field {POSITION_FIELD!r}")
                position = cell[POSITION_FIELD]
                if not isinstance(position, (list, tuple)) or len(position) != COORDINATE_COUNT:
                    raise ValueError(f"{POSITION_FIELD} requires exactly {COORDINATE_COUNT} coordinates")
                for value in position:
                    _number(value, POSITION_FIELD)
            except ValueError as error:
                raise ValueError(f"cells[{row}] (1-based): {error}") from error
        object.__setattr__(self, "cells", tuple(self.cells))

    @classmethod
    def from_yaml(cls, path):
        """Read a standalone plate, keeping cell names such as 'on' as text."""
        data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=messages.SettingsLoader)
        if not isinstance(data, Mapping) or "cells" not in data or data.keys() - messages.members("Plate").keys():
            raise ValueError("Expected plate cells and optional defaults")
        return cls(**data)

    def to_yaml(self):
        """Serialize the current generated plate with native YAML identifiers."""
        return yaml.safe_dump(self._settings(), sort_keys=False, allow_unicode=True)

    def csv_text(self):
        """Pass the same rows through the existing founder table interface."""
        rows = [{"x": cell[POSITION_FIELD][0], "y": cell[POSITION_FIELD][1], "z": cell[POSITION_FIELD][2],
                 "type": cell.get(CELL_TYPE_FIELD, self.defaults.get(CELL_TYPE_FIELD)), **_overrides(cell)}
                for cell in self.cells]
        columns = list(dict.fromkeys(("x", "y", "z", "type", *(key for row in rows for key in row))))
        with io.StringIO() as stream:
            writer = csv.DictWriter(stream, columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            return stream.getvalue()
