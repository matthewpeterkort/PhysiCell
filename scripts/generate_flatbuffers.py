"""Compile host configuration bindings and project the YAML editor contracts."""

import argparse
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CPP = Path("src/generated/cpp/physicell_api")
PYTHON = Path("src/python/physicell_api")
EDITORS = Path("src/python/physicell/schemas")
SCHEMAS = sorted((ROOT / "src/schema").glob("*.fbs"))
INPUTS = {"bool": "booleanInput", "double": "numberInput", "string": "stringInput",
          "long": "integerInput", "uint": "integerInput", "ulong": "integerInput"}


@dataclass
class Table:
    options: dict
    fields: dict[str, tuple[str, dict]] = field(default_factory=dict)


def read_contract():
    """Read the annotated table subset documented in src/schema/README.md."""
    tables, documents, definitions = {}, {}, {}
    for path in SCHEMAS:
        current = None
        for line in path.read_text().replace("\n// | ", "").splitlines():
            line = line.strip()
            if line.startswith("// @document "):
                _, group, spec = line[3:].split(maxsplit=2)
                documents[group] = json.loads(spec)
            elif line.startswith("// @definition "):
                _, group, key, spec = line[3:].split(maxsplit=3)
                definitions[group, key] = json.loads(spec)
            elif line == "}":
                current = None
            elif not line or line.startswith(("//", "namespace ", "include ", "root_type ")):
                continue
            else:
                code, _, annotation = line.partition("//")
                options = json.loads(annotation or "{}")
                if match := re.fullmatch(r"table (\w+) \{", code.strip()):
                    current = tables[match[1]] = Table(options)
                elif current and (match := re.fullmatch(
                    r"(\w+):([\w\[\]]+)( = null| \(required\))?;", code.strip()
                )):
                    key, kind, default = match.groups()
                    if kind in INPUTS and kind != "string" and default != " = null":
                        raise ValueError(f"{path}: expected optional scalar for {key}")
                    current.fields[key] = kind, options
                else:
                    raise ValueError(f"{path}: unsupported declaration {line}")
    return tables, documents, definitions


def editor_schemas(tables, documents, definitions):
    targets = {name: t.options["editor"].split(".") for name, t in tables.items() if "editor" in t.options}

    def reference(group, target, key):
        prefix = "" if group == target else f"{target}-v1.schema.json"
        return {"$ref": f"{prefix}#/definitions/{key}"}

    def record(group, kind, keys=None):
        table = tables[kind]
        properties = {key: shape(group, *table.fields[key]) for key in keys or table.fields
                      if not table.fields[key][1].get("wire_only")}
        result = {"type": "object", "properties": properties}
        if not table.options.get("open"):
            result["additionalProperties"] = False
        result.update({k: v for k, v in table.options.items() if k not in ("editor", "open")})
        return result

    def shape(group, kind, options):
        if "schema" in options:
            return options["schema"]
        if "reference" in options:
            return reference(group, *options["reference"].split("."))
        if "inline" in options:
            # Named cells and CSV files share the cell_positions key. Only
            # named cells have the plate's per-row/default type requirement.
            named = record(group, kind, options["inline"])
            named.update({k: v for k, v in tables["Plate"].options.items() if k != "editor"})
            return {"type": "object", "if": {"required": ["cells"]}, "then": named}
        if "x-native-kind" in options:
            name = reference(group, "plates", "name")
            number = reference(group, "plates", "number")
            native = {"double": {"allOf": [number]}, "string": {"allOf": [name]},
                      "[double]": {"type": "array", "items": number},
                      "[NumberEntry]": {"type": "object", "propertyNames": name,
                                        "additionalProperties": number}}
            return native[kind] | options
        if options.get("flag"):
            variants = shape(group, "string", {"choices": ["true", "TRUE", "True", "false", "FALSE", "False"]})
            return {"anyOf": [{"type": "boolean"}, variants]}
        if "choices" in options:
            result = {"anyOf": [{"enum": options["choices"]}, reference(group, "model", "parameter"),
                                {"type": "null"}]}
        elif kind in INPUTS:
            result = reference(group, "model", INPUTS[kind])
        elif kind == "YamlValue":
            result = {"type": "object"}
        elif kind == "NumberMap":
            result = shape(group, "[NumberEntry]", {})
        elif kind.startswith("["):
            item = kind[1:-1]
            if item in tables and list(tables[item].fields) == ["key", "value"]:
                result = {"type": "object", "additionalProperties": shape(group, *tables[item].fields["value"])}
            else:
                result = {"type": "array", "items": shape(group, item, {})}
            result.update({k: v for k, v in options.items() if k != "nullable"})
        elif kind in targets:
            result = reference(group, *targets[kind])
        else:
            result = record(group, kind)
        if options.get("nullable"):
            return {"anyOf": [result, {"type": "null"}]}
        return result

    for name, (group, key) in targets.items():
        definitions[group, key] = record(group, name)
    for (group, key), spec in definitions.items():
        documents[group].setdefault("definitions", {})[key] = spec
    return documents


def write_adapters(dest, tables, plates):
    # flatc supplies the names through Table::Traits and the member types through
    # TableT. Pair the two in declaration order for the native YAML reader.
    cpp = ["// Generated by scripts/generate_flatbuffers.py", "#pragma once",
           '#include "model_generated.h"', "", "namespace physicell_api {"]
    fields = {}
    for name, table in tables.items():
        fields[name] = {key: kind for key, (kind, _) in table.fields.items()}
        cpp.extend(["", "template<class Reader>", f"void visit({name}T& object, Reader& read)", "{",
                    f"    constexpr auto& keys = {name}::Traits::field_names;"])
        for index, key in enumerate(table.fields):
            cpp.append(f"    read(keys[{index}], object.{key});")
        cpp.append("}")
    cpp.append("}")
    (dest / CPP / "yaml_generated.h").write_text("\n".join(cpp) + "\n")
    (dest / PYTHON / "_contract.py").write_text(
        "# Generated by scripts/generate_flatbuffers.py\nFIELDS = " + json.dumps(fields, indent=4) + "\n"
    )
    write_plate_labels(dest, plates)


def write_plate_labels(dest, plates):
    cpp = ["// Generated by scripts/generate_flatbuffers.py", "#pragma once",
           '#include "plate_generated.h"', "#include <string_view>"]
    definitions = plates["definitions"]
    cell = definitions["cell"]["properties"]
    native = definitions["initialConditions"]["properties"]["cell_positions"]["then"]["properties"]
    plate = {"position": next(k for k, v in cell.items() if v["x-native-kind"] == "coordinates"),
             "cell_type": next(k for k, v in cell.items() if v["x-native-kind"] == "cell_type")}
    cpp.extend(["", "namespace PhysiCell::plate", "{",
                "inline constexpr auto& names = physicell_api::PlateCell::Traits::field_names;",
                "struct Field { std::string_view name, native_label; };"])
    for key, value in plate.items():
        cpp.append(f"inline constexpr std::string_view {key} = names[{list(cell).index(value)}];")
    count = cell[plate["position"]]["minItems"]
    if count != cell[plate["position"]]["maxItems"]:
        raise ValueError("Expected fixed-length coordinates")
    tokens = definitions["number"]["x-native-token-characters"]
    cpp.extend([f"inline constexpr std::size_t coordinate_count = {count};",
                f'inline constexpr std::string_view number_characters = "{tokens}";',
                "inline constexpr std::array native_keys{" +
                ", ".join(f'std::string_view{{"{k}"}}' for k in native) + "};"])
    for kind in ("scalar", "group"):
        labels = {k: v["x-native-label"] for k, v in cell.items() if v["x-native-kind"] == kind}
        if len(set(labels.values())) != len(labels):
            raise ValueError(f"Duplicate native plate {kind} label")
        cpp.append(f"inline constexpr std::array<Field, {len(labels)}> {kind}s{{{{")
        cpp.extend(f'    {{names[{list(cell).index(key)}], "{label}"}},' for key, label in labels.items())
        cpp.append("}};")
    cpp.append("}")
    (dest / CPP / "plate_labels_generated.h").write_text("\n".join(cpp) + "\n")


def generate(flatc: str, dest: Path) -> None:
    version = (ROOT / "third_party/flatbuffers/VERSION").read_text().strip()
    actual = subprocess.check_output([flatc, "--version"], text=True).strip()
    if actual != f"flatc version {version}":
        raise SystemExit(f"Expected flatc {version}, got {actual}")
    cpp = ["--cpp", "--scoped-enums", "--cpp-std", "c++17", "--cpp-static-reflection"]
    for flags, directory in [(cpp, CPP), (["--python"], PYTHON.parent)]:
        # Public YAML identifiers contain case-sensitive units such as mM and pN.
        subprocess.run([flatc, *flags, "--gen-object-api", "--no-warnings", "-o", dest / directory,
                        *SCHEMAS], check=True)
    tables, documents, definitions = read_contract()
    documents = editor_schemas(tables, documents, definitions)
    (dest / EDITORS).mkdir(parents=True, exist_ok=True)
    for group, document in documents.items():
        (dest / EDITORS / f"{group}-v1.schema.json").write_text(json.dumps(document, indent=2) + "\n")
    write_adapters(dest, tables, documents["plates"])
    package = dest / PYTHON
    exports = ['"""Generated host configuration objects."""', ""]
    exports.extend(f"from .{name} import {name}T" for name in sorted(tables))
    # Preserve the pilot imports. Nested flatc unpackers expect a module-like
    # attribute on these two package symbols.
    for name in ("CountedProtein", "TranslationActivity"):
        exports.extend([f"from .{name} import {name}", f"{name}.{name}T = {name}T"])
    (package / "__init__.py").write_text("\n".join(exports) + "\n")
    (package / "py.typed").touch()


def outputs(base: Path) -> set[Path]:
    return {path.relative_to(base) for directory in (CPP, PYTHON, EDITORS)
            for path in (base / directory).glob("*") if path.suffix in {".h", ".py", ".typed", ".json"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    flatc = os.environ.get("FLATC") or shutil.which("flatc")
    if not flatc:
        parser.error("Set FLATC or put flatc on PATH")
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        generate(flatc, dest)
        expected = outputs(dest)
        stale = outputs(ROOT) - expected
        for path in expected:
            target = ROOT / path
            if target.exists() and target.read_bytes() == (dest / path).read_bytes():
                continue
            if args.check:
                stale.add(path)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dest / path, target)
        if stale:
            raise SystemExit("Stale FlatBuffers outputs: " + ", ".join(map(str, sorted(stale))))


if __name__ == "__main__":
    main()
