"""Native labels and plate keys from the plate message descriptors."""

import json
from importlib.resources import files

from physicell_api import options_pb2, plate_pb2

_fields = plate_pb2.PlateCell.DESCRIPTOR.fields


def _kind(field):
    return field.GetOptions().Extensions[options_pb2.plate_kind]


def _labels(kind):
    return {field.name: field.GetOptions().Extensions[options_pb2.native_label]
            for field in _fields if _kind(field) == kind}


POSITION_FIELD, = (field.name for field in _fields if _kind(field) == "coordinates")
CELL_TYPE_FIELD, = (field.name for field in _fields if _kind(field) == "cell_type")
SCALAR_FIELDS = _labels("scalar")
GROUP_FIELDS = _labels("group")
_schema = json.loads(files("physicell").joinpath("schemas/plates-v1.schema.json").read_text())["definitions"]
COORDINATE_COUNT = _schema["cell"]["properties"][POSITION_FIELD]["minItems"]
NUMBER_PATTERN = _schema["number"]["anyOf"][1]["pattern"]
NATIVE_PLATE_FIELDS = ("enabled", "defaults", "cells")
