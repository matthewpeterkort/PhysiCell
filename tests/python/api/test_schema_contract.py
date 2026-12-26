"""Exercise representation independently of biological preparation."""

import os
import subprocess
from itertools import count

import flatbuffers
import physicell_api as api
import pytest
import yaml
from mechanism_cases import schema_witnesses
from physicell import Model, messages
from physicell_api._contract import CHOICES, FIELDS, REQUIRED

from scripts.check_schema import ROOT, check, check_witnesses, fail, reachable
from scripts.generate_flatbuffers import SCALARS, read_contract

LOCATIONS = {}
_, _, _, _, _, PRESENCE, _ = read_contract(locations=LOCATIONS)

MODES = ["full", "zero", "omitted", "empty", "nested-empty", "nested-omitted"]


def authored(root, mode):
    """Build independent raw YAML and generated records in parallel, without the YAML adapter."""
    serial = count(1)

    def value(kind, nested=False):
        n = next(serial)
        if kind == "YamlValue":
            if mode == "empty":
                return ["", [], {}], api.YamlValue(
                    sequence=[api.YamlValue(scalar=""), api.YamlValue(sequence=[]), api.YamlValue(mapping=[])]
                )
            return {"entry": ["text"]}, api.YamlValue(
                mapping=[
                    api.YamlEntry(key="entry", value=api.YamlValue(sequence=[api.YamlValue(scalar="text")]))
                ]
            )
        if kind == "NumberMap":
            raw, entries = value("[NumberEntry]")
            return raw, api.NumberMap(entries=entries)
        if kind.startswith("["):
            child = kind[1:-1]
            if list(FIELDS.get(child, {})) == ["key", "value"]:
                raw, item = value(FIELDS[child]["value"], nested)
                if mode == "empty" and "value" in PRESENCE.get(child, ()):
                    raw, item = {}, []
                return {"key": raw}, [getattr(api, child)(key="key", value=item)]
            raw, item = value(child, nested)
            return [raw], [item]
        if kind not in FIELDS:
            if kind == "string":
                return f"text{n}", f"text{n}"
            scalar = 0 if mode == "zero" else n
            if kind == "bool":
                scalar = bool(scalar)
            if kind == "double":
                scalar = float(scalar)
            return scalar, scalar
        raw, obj = {}, getattr(api, kind)()
        for key, (attr, child) in messages.members(kind).items():
            preserve = key in PRESENCE.get(kind, ())
            # Keep outer vectors populated in the nested pass so their
            # children's omitted or explicit empty values reach both readers.
            variation = mode.removeprefix("nested-") if nested == mode.startswith("nested-") else "full"
            if variation == "omitted" and (preserve or child in SCALARS) and (kind, key) not in REQUIRED:
                continue
            if variation == "empty" and preserve:
                item = "" if child == "string" else []
                text = {} if child in messages._MAPPING_TYPES else item
            elif (kind, key) in CHOICES:
                text = item = CHOICES[kind, key][0]
            else:
                text, item = value(child, nested or preserve)
            raw[key] = text
            setattr(obj, attr, item)
        return raw, obj

    return value(root)


def packed(obj):
    builder = flatbuffers.Builder(1024)
    builder.Finish(obj.Pack(builder))
    return bytes(builder.Output())


def compare(expected, actual, kind, reader, field=None):
    if expected is not None and actual is not None:
        if kind in FIELDS:
            for key, (attr, child) in messages.members(kind).items():
                compare(getattr(expected, attr), getattr(actual, attr), child, reader, (kind, key))
            return
        if kind.startswith("[") and len(expected) == len(actual):
            for left, right in zip(expected, actual, strict=True):
                compare(left, right, kind[1:-1], reader, field)
            return
        if kind == "string":
            actual = messages._text(actual)
    if expected is None and actual is None:
        return
    if expected is None or actual is None or kind.startswith("[") or expected != actual:
        fail(
            LOCATIONS[field],
            f"{reader} changed {'.'.join(field)} from {expected!r} to {actual!r}",
            "Restore the field value and presence in the adapter and regenerate with make flatbuffers.",
        )


@pytest.fixture(scope="module")
def reader():
    path = os.getenv("PHYSICELL_SCHEMA_READER")
    if not path and (ROOT / "build/fp32/schema_reader").exists():
        path = ROOT / "build/fp32/schema_reader"
    if not path:
        pytest.skip("make check-schema builds and runs the native reader probe")
    return path


def run_reader(reader, tmp_path, text, data):
    source, binary, left, right = [
        tmp_path / name for name in ("model.yaml", "model.bin", "yaml.bin", "fb.bin")
    ]
    source.write_text(text)
    binary.write_bytes(data)
    result = subprocess.run([reader, source, binary, left, right], capture_output=True, text=True)
    return result, left, right


@pytest.mark.parametrize("mode", MODES)
def test_native_readers(reader, tmp_path, mode):
    raw, obj = authored("Model", mode)
    result, left, right = run_reader(reader, tmp_path, yaml.safe_dump(raw, sort_keys=False), packed(obj))
    assert result.returncode == 0, result.stderr
    for label, path in [("native YAML", left), ("native FlatBuffers", right)]:
        compare(obj, api.Model.InitFromPackedBuf(path.read_bytes()), "Model", label)


@pytest.mark.parametrize(
    "text,data,error",
    [
        ("unknown: 1", None, "unknown"),
        ("track_medium: true\ntrack_medium: false", None, "duplicate"),
        ("overall: {max_time: invalid}", None, "finite"),
        ("{}", b"bad", "FlatBuffer"),
    ],
)
def test_native_rejection(reader, tmp_path, text, data, error):
    result, _, _ = run_reader(reader, tmp_path, text, data or packed(api.Model()))
    assert result.returncode == 1 and error.lower() in result.stderr.lower(), result.stderr


@pytest.mark.parametrize("root", ["Model", "Study"])
@pytest.mark.parametrize("mode", MODES)
def test_python_parity(root, mode):
    raw, obj = authored(root, mode)
    converted = messages.to_object(yaml.safe_load(yaml.safe_dump(raw, sort_keys=False)), root)
    compare(obj, converted, root, "Python YAML")
    compare(obj, getattr(api, root).InitFromPackedBuf(packed(obj)), root, "Python FlatBuffers")
    if mode == "full":
        messages.validate(converted)
        covered = set(witnessed(obj, root))
        for name in reachable(FIELDS, root):
            for key in FIELDS[name]:
                if (name, key) not in covered:
                    fail(
                        LOCATIONS[name, key],
                        f"{root} parity case missed {name}.{key}",
                        "Extend authored() with a structural case for this field.",
                    )


@pytest.mark.parametrize(
    "table,key,invalid,reason",
    [
        *((table, key, None, "required") for table, key in REQUIRED),
        *((table, key, "invalid", "expected one of") for table, key in CHOICES),
    ],
)
def test_constraints(table, key, invalid, reason):
    raw, obj = authored(table, "full")
    attr, _ = messages.members(table)[key]
    setattr(obj, attr, invalid)
    if invalid is None:
        del raw[key]
    else:
        raw[key] = invalid
    for candidate in (obj, messages.to_object(raw, table)):
        try:
            messages.validate(candidate)
        except ValueError as error:
            if f".{key}" in str(error) and reason in str(error):
                continue
        fail(
            LOCATIONS[table, key],
            f"{table}.{key} failed to report {reason}",
            "Enforce REQUIRED and CHOICES in physicell.messages.validate.",
        )


def witnessed(obj, table="Model", *, empty=False):
    for key, (attr, kind) in messages.members(table).items():
        value = getattr(obj, attr)
        if value is None:
            continue
        if not empty or value in ("", []):
            yield table, key
        child = kind.strip("[]")
        if child in FIELDS:
            for row in value if kind.startswith("[") else [value]:
                yield from witnessed(row, child, empty=empty)


def test_schema_coverage():
    contract, locations, baseline = check()
    tables = contract[0]
    model = reachable(FIELDS, "Model")
    for name in tables.keys() - model - reachable(FIELDS, "Study"):
        fail(locations[name], f"{name} has no reader", "Connect the table to Model or Study.")
    empty = {
        field
        for mode in ("empty", "nested-empty")
        for field in witnessed(authored("Model", mode)[1], empty=True)
    }
    for table, keys in PRESENCE.items():
        for key in keys:
            if table in model and (table, key) not in empty:
                fail(
                    locations[table, key],
                    f"{table}.{key} has no explicit empty case",
                    "Extend authored() in test_schema_contract.py to reach this field.",
                )
    covered = {field for path in schema_witnesses() for field in witnessed(Model.from_yaml(path).to_object())}
    check_witnesses(tables, baseline, locations, covered)
