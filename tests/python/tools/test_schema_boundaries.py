"""Small mutations must fail independently, including without flatc or Git history."""

from copy import deepcopy

import pytest

from scripts import check_schema as schema
from scripts.generate_flatbuffers import read_contract

SOURCE = """table Model {
  enabled:bool = null;
  values:[double] (preserve_empty);
}
"""
HEADER = """struct Model::Traits {
  static constexpr auto field_names = {"enabled", "values"};
};"""
VISITOR = """void visit(ModelT& object, Reader& read)
{
    constexpr auto& keys = Model::Traits::field_names;
    read(keys[0], object.enabled);
    object.values_present = read(keys[1], object.values);
}"""


def parse(source=SOURCE):
    locations, wire = {}, {}
    contract = read_contract({"model.fbs": source}, locations=locations, wire=wire)
    return contract, locations, wire


def test_complete_contract_and_append():
    contract, locations, previous = parse()
    metadata = dict(FIELDS=contract[0], CHOICES={}, REQUIRED=[])
    schema.check_adapters(contract, locations, metadata, HEADER, VISITOR)
    _, locations, current = parse(SOURCE.replace("}", "  new_field:string;\n}"))
    schema.check_wire(previous, current, locations)


@pytest.mark.parametrize("change", ["metadata", "required", "reflection", "visitor", "presence", "index"])
def test_adapter_drift(change):
    contract, locations, _ = parse()
    metadata = dict(FIELDS=deepcopy(contract[0]), CHOICES={}, REQUIRED=[])
    header, visitor = HEADER, VISITOR
    if change == "metadata":
        del metadata["FIELDS"]["Model"]["enabled"]
    elif change == "required":
        metadata["REQUIRED"].append(("Model", "enabled"))
    elif change == "reflection":
        header = header.replace("enabled", "old")
    elif change == "visitor":
        visitor = visitor.replace("read(keys[0], object.enabled);", "")
    elif change == "presence":
        visitor = visitor.replace("object.values_present = ", "")
    else:
        visitor = visitor.replace("keys[1]", "keys[0]")
    with pytest.raises(ValueError, match=r"model.fbs:\d+: PC002 .*\nFix: Run make flatbuffers"):
        schema.check_adapters(contract, locations, metadata, header, visitor)


@pytest.mark.parametrize(
    "source",
    [
        "table Model {\n  values:[double] (preserve_empty);\n  enabled:bool = null;\n}",
        SOURCE.replace("bool", "uint"),
        SOURCE.replace("enabled", "renamed"),
        SOURCE.replace(" (preserve_empty)", ""),
        SOURCE.replace("  values:[double] (preserve_empty);", ""),
        SOURCE.replace("}", "  late:string (required);\n}"),
        SOURCE.replace("}", "  late:string (mandatory);\n}"),
        SOURCE.replace("Model", "Renamed"),
    ],
)
def test_wire_break(source):
    _, _, previous = parse()
    _, locations, current = parse(source)
    with pytest.raises(ValueError, match=r":\d+: PC002 .*\nFix: "):
        schema.check_wire(previous, current, locations)


def test_lost_scalar_presence():
    with pytest.raises(ValueError, match=r"model.fbs:2: PC002 .*Fix: Use enabled:bool = null;"):
        parse(SOURCE.replace(" = null", ""))


def test_missing_base_uses_tracked_floor(monkeypatch):
    monkeypatch.setenv("PHYSICELL_SCHEMA_BASE", "missing-ref")
    monkeypatch.setattr(schema, "git", lambda *args: "")
    _, _, floor = schema.check()
    assert "track_medium:bool" in floor["Model"]


def test_available_base_without_merge_history(monkeypatch):
    replies = {"merge-base": "", "rev-parse": "abc", "ls-tree": "src/schema/model.fbs", "show": SOURCE}
    monkeypatch.setattr(schema, "git", lambda command, *args: replies[command])
    assert schema.base_wire("origin/topic") == parse()[2]


def test_appended_field_requires_preparation_case():
    _, _, previous = parse()
    contract, locations, _ = parse(SOURCE.replace("}", "  extra:string;\n}"))
    with pytest.raises(ValueError, match=r"model.fbs:4: PC002 Model.extra .*\nFix: Add a valid model"):
        schema.check_witnesses(contract[0], previous, locations, set())
    schema.check_witnesses(contract[0], previous, locations, {("Model", "extra")})


def test_inventory_cannot_expand_to_hide_a_new_field(monkeypatch):
    monkeypatch.setattr(schema, "git", lambda cmd, *args: "Model" if cmd == "show" else "")
    with pytest.raises(ValueError, match=r"wire-baseline.txt:1: PC002 .*\nFix: Restore"):
        schema.check()
