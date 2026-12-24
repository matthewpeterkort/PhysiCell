"""Named starting cells shared by studies, native models, and founder sampling."""

import csv
import io
import math
import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field

from ._plate_fields import (
    CELL_TYPE_FIELD,
    COORDINATE_COUNT,
    GROUP_FIELDS,
    NUMBER_PATTERN,
    POSITION_FIELD,
    SCALAR_FIELDS,
)

_POSITION_NUMBER = re.compile(NUMBER_PATTERN)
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


@dataclass(frozen=True, kw_only=True)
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
        object.__setattr__(self, "cells", tuple(deepcopy(self.cells)))
        object.__setattr__(self, "defaults", dict(defaults))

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


def plate_input(value, plates=None):
    """Resolve a whole-plate reference inside its experiment document."""
    if isinstance(value, Mapping) and "plate" in value:
        if set(value) != {"plate"}:
            raise ValueError("A plate reference accepts only its name")
        name = value["plate"]
        if not isinstance(name, str) or not isinstance(plates, Mapping) or name not in plates:
            choices = ", ".join(map(str, plates)) if isinstance(plates, Mapping) and plates else "none"
            raise ValueError(f"Unknown plate {name!r}. Available plates: {choices}")
        try:
            return CellPlate(**plates[name])
        except (ValueError, TypeError) as error:
            raise ValueError(f"plates.{name}: {error}") from error
    if isinstance(value, Mapping) and "cells" in value:
        return CellPlate(**value)
    return value
