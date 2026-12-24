"""Generate native configuration field tables from the editor schemas."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = Path("python/physicell/schemas/plates-v1.schema.json")
PYTHON = Path("python/physicell/_plate_fields.py")
CPP = Path("src/simulation/population/input/plate_fields.h")
MODEL_SCHEMA = SCHEMA.with_name("model-v1.schema.json")
MODEL_CPP = Path("src/io/input/model_fields.h")


def field_tables():
    definitions = json.loads((ROOT / SCHEMA).read_text())["definitions"]
    cell = definitions["cell"]
    fields = cell["properties"]
    position, = (key for key, value in fields.items() if value["x-native-kind"] == "coordinates")
    cell_type, = (key for key, value in fields.items() if value["x-native-kind"] == "cell_type")
    count = fields[position]["minItems"]
    if cell["required"] != [position] or fields[position]["maxItems"] != count:
        raise ValueError("The plate decoder requires one fixed-length coordinate field")
    groups = {}
    scalars = {}
    for key, value in fields.items():
        kind = value["x-native-kind"]
        if kind == "group":
            groups[key] = value["x-native-label"]
        elif kind == "scalar":
            scalars[key] = value["x-native-label"]
        elif key not in (position, cell_type):
            raise ValueError(f"Unsupported plate field kind {kind!r} for {key}")
    if len(set(scalars.values())) != len(scalars) or len(set(groups.values())) != len(groups):
        raise ValueError("Plate field labels and group prefixes must each be unique")
    number = definitions["number"]
    native = definitions["initialConditions"]["properties"]["cell_positions"]["then"]["properties"]
    return position, cell_type, count, number, scalars, groups, tuple(native)


def model_header():
    groups = {
        MODEL_SCHEMA: ("settings", "domain", "overall", "save", "fullData", "options", "microenvironment",
                       "fieldOptions", "substrate", "physical", "fixedBoundary", "finiteVoronoi", "basalFibers",
                       "sheetAnchorage"),
        MODEL_SCHEMA.with_name("chemistry-v1.schema.json"): (
            "IntracellularChemistry", "IntracellularSpecies", "DivisionPartition", "GeneExpression",
            "IntracellularReaction", "ChromatinLocus",
        ),
        MODEL_SCHEMA.with_name("expression-v1.schema.json"): (
            "ProteinSynthesis", "ProteinProduction", "TranslationActivity",
        ),
        MODEL_SCHEMA.with_name("metabolism-v1.schema.json"): ("Metabolism",),
    }
    lines = [
        "// Generated from the native configuration schemas. Run scripts/generate_config_fields.py to update.",
        "#pragma once", "", "#include <array>", "#include <string_view>", "",
        "namespace PhysiCell::model_fields", "{",
    ]
    for schema, names in groups.items():
        definitions = json.loads((ROOT / schema).read_text())["definitions"]
        for name in names:
            keys = definitions[name]["properties"]
            lines.append(f"inline constexpr std::array<std::string_view, {len(keys)}> {name}{{")
            lines.extend(f"    {json.dumps(key)}," for key in keys)
            lines.append("};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def render():
    position, cell_type, count, number, scalars, groups, native = field_tables()
    notice = f"Generated from {SCHEMA}. Run scripts/generate_config_fields.py to update."
    python = [
        f'"""{notice}"""', "",
        f"POSITION_FIELD = {json.dumps(position)}",
        f"CELL_TYPE_FIELD = {json.dumps(cell_type)}",
        f"COORDINATE_COUNT = {count}",
        f'NUMBER_PATTERN = {json.dumps(number["anyOf"][1]["pattern"])}',
        "SCALAR_FIELDS = " + json.dumps(scalars, indent=4),
        "GROUP_FIELDS = " + json.dumps(groups, indent=4),
        "NATIVE_PLATE_FIELDS = (" + ", ".join(map(json.dumps, native)) + ")",
    ]
    cpp = [
        f"// {notice}", "#pragma once", "", "#include <array>", "#include <cstddef>", "#include <string_view>",
        "", "namespace PhysiCell::plate_fields", "{",
        "struct Field", "{", "    std::string_view name;", "    std::string_view native_label;", "};", "",
        f"inline constexpr std::string_view position = {json.dumps(position)};",
        f"inline constexpr std::string_view cell_type = {json.dumps(cell_type)};",
        f"inline constexpr std::size_t coordinate_count = {count};",
        "inline constexpr std::string_view number_characters = "
        + json.dumps(number["x-native-token-characters"]) + ";",
        "inline constexpr std::array native_plate_fields{" +
        ", ".join("std::string_view{" + json.dumps(key) + "}" for key in native) + "};",
    ]
    for name, entries in (("scalars", scalars), ("groups", groups)):
        cpp += ["", f"inline constexpr std::array<Field, {len(entries)}> {name}{{{{"]
        cpp.extend("    {" + json.dumps(key) + ", " + json.dumps(value) + "}," for key, value in entries.items())
        cpp.append("}};")
    cpp.append("}")
    return {PYTHON: "\n".join(python) + "\n", CPP: "\n".join(cpp) + "\n", MODEL_CPP: model_header()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail when checked-in tables differ from the schema")
    options = parser.parse_args()
    files = render()
    if options.check:
        stale = [str(path) for path, text in files.items()
                 if not (ROOT / path).is_file() or (ROOT / path).read_text() != text]
        if stale:
            parser.exit(1, f"Regenerate plate fields with python scripts/generate_config_fields.py. Stale: {', '.join(stale)}\n")
    else:
        for path, text in files.items():
            (ROOT / path).write_text(text)


if __name__ == "__main__":
    main()
