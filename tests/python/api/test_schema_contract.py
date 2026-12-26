"""Exercise representation independently of biological preparation."""

import ast
import os
import subprocess
from itertools import count

import flatbuffers
import numpy as np
import physicell_api as api
import pytest
import yaml
from mechanism_cases import schema_witnesses
from physicell import Model, messages
from physicell_api._contract import (
    CHOICES,
    FIELDS,
    IDENTIFIERS,
    INLINE_FIELDS,
    MAP_KEYS,
    MAP_VALUES,
    REFERENCES,
    REQUIRED,
    SELECTOR_TARGETS,
    TEXT_ROLES,
    VECTOR_LENGTHS,
)

from tools.codegen.generate_flatbuffers import PYTHON, ROOT, SCALARS, read_contract

LOCATIONS = {}
METADATA = {}
CONTRACT = read_contract(locations=LOCATIONS, metadata=METADATA)
PRESENCE = CONTRACT[5]

MODES = ["full", "zero", "omitted", "empty", "nested-empty", "nested-omitted"]


def fail(location, reason, fix):
    raise ValueError(f"{location}: PC002 {reason}\nFix: {fix}")


def reachable(tables, root):
    pending = [root]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in tables:
            continue
        seen.add(name)
        pending.extend(kind.strip("[]") for kind in tables[name].values())
    return seen


def check_witnesses(tables, baseline, locations, covered):
    for name in sorted(reachable(tables, "Model")):
        for key in tables[name].keys() - {entry.split(":", 1)[0] for entry in baseline.get(name, ())}:
            if (name, key) not in covered:
                fail(
                    locations[name, key],
                    f"{name}.{key} has no native preparation case",
                    "Add a valid model using this field in tests/fixtures/schema/*.yaml.",
                )


def check_metadata(contract, metadata):
    fields, _, choices, required, _, _ = contract
    if metadata != dict(FIELDS=fields, CHOICES=choices, REQUIRED=required):
        fail(f"{PYTHON}/_contract.py:1", "unexpected Python contract entries", "Run make flatbuffers.")


@pytest.mark.parametrize("values", [np.array([1, 2], dtype=np.int32), np.array([[1]]), np.array(1)])
def test_generated_vectors_require_wire_shape_and_dtype(values):
    positions = api.Positions(mesh_multipliers=values)
    with pytest.raises(ValueError, match="mesh_multipliers"):
        messages.validate(positions)
    positions.meshMultipliers = np.array([1, 2], dtype=np.int64)
    messages.validate(positions)


def test_generated_double_vector_rejects_integer_bytes():
    cell = api.PlateCell(position_um=np.array([1, 2, 3], dtype=np.int64))
    with pytest.raises(ValueError, match="position_um"):
        messages.validate(cell)
    cell.positionUm = cell.positionUm.astype(np.float64)
    messages.validate(cell)


def test_constructors_require_typed_numbers_but_yaml_decodes_scalar_text():
    with pytest.raises(ValueError, match="expected a Python"):
        api.Options(seed="7")
    with pytest.raises(ValueError, match=r"custom_data.marker.value: expected an api.CustomDatum"):
        api.Cell(custom_data={"marker": {"value": 0.5}})
    with pytest.raises(ValueError, match="expected Python"):
        api.Domain(x=["0", "2"])
    assert messages.to_object({"seed": "7"}, "Options").seed == 7


def test_python_metadata():
    tree = ast.parse((ROOT / PYTHON / "_contract.py").read_text())
    metadata = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body}
    for key, value in METADATA.items():
        assert metadata.pop(key) == value
    check_metadata(CONTRACT, metadata)


def test_schema_mutations():
    source = "table Model {\n  enabled:bool = null;\n  values:[double] (preserve_empty);\n}"
    locations = {}
    contract = read_contract({"model.fbs": source}, locations=locations)
    for fields, required in [({"Model": {}}, []), (contract[0], [("Model", "enabled")])]:
        with pytest.raises(ValueError, match="PC002"):
            check_metadata(contract, dict(FIELDS=fields, CHOICES={}, REQUIRED=required))
    with pytest.raises(ValueError, match="PC002 .*loses presence"):
        read_contract({"model.fbs": source.replace(" = null", "")})
    extra = read_contract({"model.fbs": source.replace("}", "  extra:string;\n}")}, locations=locations)
    with pytest.raises(ValueError, match=r"model.fbs:4: PC002 Model.extra"):
        check_witnesses(extra[0], contract[0], locations, set())
    check_witnesses(extra[0], contract[0], locations, {("Model", "extra")})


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
        if kind == "Signal":
            return {"substrate": "oxygen"}, api.Signal(kind="substrate", substrate="oxygen")
        if kind == "Behavior":
            return {"cycle_exit": 0}, api.Behavior(kind="cycle_exit", phase=0)
        if kind == "NumberMap":
            raw, entries = value("[NumberEntry]")
            row = api.NumberMap()
            row.entries = entries
            return raw, row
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
            if kind == "Ruleset" and key in {"filename", "csv_data"} and mode not in {"empty", "nested-empty"}:
                continue
            preserve = key in PRESENCE.get(kind, ())
            identifier = (kind, key) in IDENTIFIERS or (kind, key) in REFERENCES
            # Keep outer vectors populated in the nested pass so their
            # children's omitted or explicit empty values reach both readers.
            variation = mode.removeprefix("nested-") if nested == mode.startswith("nested-") else "full"
            if variation == "omitted" and (preserve or child in SCALARS) and (kind, key) not in REQUIRED:
                continue
            width = VECTOR_LENGTHS.get((kind, key))
            if variation == "empty" and preserve and width is None and child == "string" and (
                identifier or TEXT_ROLES.get((kind, key)) == "label"
            ):
                continue
            if variation == "empty" and preserve and width is None:
                item = "" if child == "string" else []
                text = {} if child in messages._MAPPING_TYPES or (kind, key) in MAP_KEYS else item
            elif (kind, key) in CHOICES:
                text = item = CHOICES[kind, key][0]
            elif (kind, key) in MAP_KEYS:
                entry = child[1:-1]
                identity = MAP_KEYS[kind, key]
                text, row = value(entry, nested or (preserve and variation != "empty"))
                fields = messages.members(entry)
                name = CHOICES.get((entry, identity), ("key",))[0]
                setattr(row, fields[identity][0], name)
                if projected := MAP_VALUES.get((kind, key)):
                    attribute, projected_type = fields[projected]
                    text, member = value(projected_type, nested)
                    setattr(row, attribute, member)
                else:
                    text.pop(identity, None)
                text, item = {name: text}, [row]
            else:
                text, item = value(child, nested or (preserve and variation != "empty"))
                if width is not None:
                    text, item = text * width, item * width
            if (kind, key) in INLINE_FIELDS:
                raw.update(text)
                if not text:
                    continue
            else:
                raw[key] = text
            setattr(obj, attr, item)
        return raw, obj

    return value(root)


def packed(obj):
    builder = flatbuffers.Builder(1024)
    builder.Finish(obj.Pack(builder), file_identifier=messages.FILE_IDENTIFIER if isinstance(obj, api.Model) else None)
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
        ("overall: {max_time: 0x1p1}", None, "finite"),
        ("custom_metadata: &cycle {here: *cycle}", None, "cyclic"),
        ("domain: {x: [0, 1], y: [0, 1], z: [], spacing: 1}", None, "expected length 2"),
        ("domain: {x_min: 0}", None, "unknown"),
        ("options: {gpu_mechanics_work: spatial}", None, "gpu_mechanics_work"),
        ("save: {svg: {enabled: false}}", None, "svg"),
        ("cell_definitions: [{name: founder}]", None, "unknown model setting cell_definitions"),
        ("cells: {founder: {phenotype: {}}}", None, "unknown founder setting phenotype"),
        ("cells: {founder: {label: ''}}", None, "nonempty label"),
        ("{}", b"bad", "FlatBuffer"),
    ],
)
def test_native_rejection(reader, tmp_path, text, data, error):
    result, _, _ = run_reader(reader, tmp_path, text, data or packed(api.Model()))
    assert result.returncode == 1 and error.lower() in result.stderr.lower(), result.stderr


@pytest.mark.parametrize("text", [
    "custom_metadata: &cycle {here: *cycle}",
    "custom_metadata: {'': value}",
    "overall: {max_time: 1_000}",
    "overall: {max_time: ' 1'}",
    "cell_definitions: [{name: founder}]",
    "options: {gpu_mechanics_work: spatial}",
    "save: {svg: {enabled: false}}",
    "cells: {founder: {phenotype: {}}}",
])
def test_python_yaml_protections(tmp_path, text):
    path = tmp_path / "model.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        Model.from_yaml(path)


@pytest.mark.parametrize("root", ["Model", "Study"])
@pytest.mark.parametrize("mode", MODES)
def test_python_parity(root, mode):
    raw, obj = authored(root, mode)
    converted = messages.to_object(yaml.safe_load(yaml.safe_dump(raw, sort_keys=False)), root)
    compare(obj, converted, root, "Python YAML")
    compare(obj, getattr(api, root).InitFromPackedBuf(packed(obj)), root, "Python FlatBuffers")
    if mode == "full":
        messages.validate(converted)
        covered = set(witnessed(obj, root)) | set(SELECTOR_TARGETS)
        covered.update({("Ruleset", "filename"), ("Ruleset", "csv_data")})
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
    if table in {"Signal", "Behavior"}:
        with pytest.raises(ValueError, match=reason):
            messages.validate(obj)
        with pytest.raises(ValueError, match="expected a rule selector|invalid .* selector"):
            messages.to_object({} if invalid is None else invalid, table)
        return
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


def test_schema_coverage(tmp_path):
    inventory = (ROOT / "src/schema/wire-baseline-v2.txt").read_text()
    baseline = {name: slots for name, *slots in map(str.split, inventory.splitlines())}
    tables, locations = CONTRACT[0], LOCATIONS
    model = reachable(FIELDS, "Model")
    for name in tables.keys() - model - reachable(FIELDS, "Study"):
        fail(locations[name], f"{name} has no reader", "Connect the table to Model or Study.")
    empty = {
        field for table in model
        for field in witnessed(authored(table, "empty")[1], table, empty=True)
    }
    for table, keys in PRESENCE.items():
        for key in keys:
            if ((table, key) in REFERENCES and FIELDS[table][key] == "string"
                    or TEXT_ROLES.get((table, key)) == "label"):
                continue
            if table in model and (table, key) not in empty and (table, key) not in VECTOR_LENGTHS:
                fail(
                    locations[table, key],
                    f"{table}.{key} has no explicit empty case",
                    "Extend authored() in test_schema_contract.py to reach this field.",
                )
    covered = {field for path in schema_witnesses() for field in witnessed(Model.from_yaml(path).to_object())}
    from schema_golden import RESIDENT, SHORT, inputs

    for case in SHORT + RESIDENT:
        directory = tmp_path / case
        directory.mkdir()
        model, _ = inputs(case, directory)
        covered.update(witnessed(model.to_object()))
    check_witnesses(tables, baseline, locations, covered)


@pytest.mark.parametrize(("table", "key", "token"), [
    (table, field, tokens.split(",")[0]) for (table, field), tokens in SELECTOR_TARGETS.items()
])
def test_selector_targets(table, key, token):
    target = 0 if key == "phase" else "target"
    raw = {token: target}
    obj = getattr(api, table)(kind=token, **{key: target})
    compare(obj, messages.to_object(raw, table), table, "Python YAML")
    compare(obj, getattr(api, table).InitFromPackedBuf(packed(obj)), table, "Python FlatBuffers")


@pytest.mark.parametrize("tag", [None, b"PCM1", b"PCM3"])
def test_reject_unsupported_model_identifiers(tag):
    builder = flatbuffers.Builder(1024)
    builder.Finish(api.Model().Pack(builder), file_identifier=tag)
    with pytest.raises(ValueError, match="requires PCM2"):
        api.Model.InitFromPackedBuf(builder.Output())
