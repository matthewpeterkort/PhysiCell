"""Compile host configuration bindings."""

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path
from pprint import pformat
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
CPP = Path("src/generated/cpp/physicell_api")
PYTHON = Path("src/python/physicell_api")
SCHEMAS = sorted((ROOT / "src/schema").glob("*.fbs"))
SCALARS = {"bool", "long", "double", "uint", "ulong"}


def read_contract(sources=None, *, locations=None):
    """Read field types and native input attributes in declaration order."""
    tables, labels, choices, required, plate = {}, {}, {}, [], {}
    presence = {}
    legacy = set()
    if sources is None:
        sources = {path.relative_to(ROOT): path.read_text() for path in SCHEMAS}
    for path, source in sources.items():
        name = None
        for number, line in enumerate(source.splitlines(), 1):
            location = f"{path}:{number}"
            line = line.partition("//")[0].strip()
            if line == "}":
                name = None
                continue
            if not line or line in ("namespace physicell_api;", "root_type Model;") or line.startswith(("include ", "attribute ")):
                continue
            if match := re.fullmatch(r"table (\w+) \{", line):
                name = match[1]
                if name in tables:
                    raise ValueError(f"{location}: PC002 duplicate {name}. Fix: Keep one table declaration.")
                tables[name] = {}
                if locations is not None:
                    locations[name] = location
                continue
            match = re.fullmatch(r"(\w+):([\w\[\]]+)( = null)?(?: \((.*)\))?;", line)
            if not match or not name:
                raise ValueError(f"{location}: PC002 unsupported declaration {line}. Fix: Use one declaration per line in namespace physicell_api.")
            key, kind, default, attrs = match.groups()
            if key in tables[name]:
                raise ValueError(f"{location}: PC002 duplicate {name}.{key}. Fix: Keep one field declaration.")
            attributes = re.sub(r'"[^"]*"', '""', attrs or "")
            flags = [flag.strip() for flag in attributes.split(",") if ":" not in flag and flag.strip()]
            if re.search(r"\bid\s*:", attributes):
                raise ValueError(f"{location}: PC002 explicit slot ID for {name}.{key}. Fix: Use declaration order.")
            if kind in SCALARS and not default:
                raise ValueError(f"{location}: PC002 {name}.{key} loses presence. Fix: Use {key}:{kind} = null;")
            if locations is not None:
                locations[name, key] = location
            tables[name][key] = kind
            if attrs:
                if "preserve_empty" in flags:
                    presence.setdefault(name, []).append(key)
                if "deprecated" in flags:
                    legacy.add((name, key))
                if coordinates := re.search(r"coordinates: (\d+)", attrs):
                    plate["position"] = key
                    plate["count"] = int(coordinates[1])
                if "type_column" in attrs:
                    plate["cell_type"] = key
                if label := re.search(r'column: "([^"]*)"', attrs):
                    labels[key] = label[1]
                if allowed := re.search(r'allowed: "([^"]*)"', attrs):
                    choices[name, key] = tuple(allowed[1].split(","))
                if "mandatory" in flags or "required" in flags:
                    required.append((name, key))
    return tables, labels, choices, required, plate, presence, legacy


def model_tables(tables):
    # Only Model is loaded by the CLI. Maps and free-form metadata have their
    # own readers, so their entry and wrapper tables never call visit().
    pending = ["Model"]
    seen = {"YamlValue", "NumberMap"}
    while pending:
        name = pending.pop()
        if name in seen or name not in tables:
            continue
        seen.add(name)
        fields = tables[name]
        if list(fields) == ["key", "value"]:
            pending.append(fields["value"])
        else:
            yield name
            pending.extend(kind.strip("[]") for kind in fields.values())


# The object API otherwise loses the distinction between an omitted field and
# an explicit empty value. Preserve it on the native object without adding
# bookkeeping fields to the public wire format.
def preserve_presence(dest, presence):
    for schema in SCHEMAS:
        path = dest / CPP / f"{schema.stem}_generated.h"
        text = path.read_text()
        for table, fields in presence.items():
            start = text.find(f"struct {table}T : ")
            if start < 0:
                continue
            # flatc is version-pinned. Limit edits to this object's declaration
            # and its copy, unpack and pack implementations.
            end = text.index("\n};", start)
            impl = text.index(f"inline {table}T *{table}::UnPack(")
            copy = text.find(f"inline {table}T::{table}T(")
            begin = copy if copy >= 0 else impl
            finish = text.index("\n}", text.index(f"inline ::flatbuffers::Offset<{table}> {table}::Pack(", impl))
            body = text[begin:finish]
            decl = text[start:end]
            for key in fields:
                flag = f"{key}_present"
                decl += f"\n  bool {flag} = false;"
                decl += f"\n  bool has_{key}() const {{ return {flag} || !{key}.empty(); }}"
                if copy >= 0:
                    body = body.replace(" {\n", f" {{\n  {flag} = o.{flag};\n", 1)
                    swap = f"std::swap({key}, o.{key});"
                    body = body.replace(swap, f"std::swap({flag}, o.{flag});\n  {swap}")
                token = f"{{ auto _e = {key}();"
                body = body.replace(token, f"_o->{flag} = {key}() != nullptr;\n  {token}")
                body = body.replace(f"_o->{key}.size() ?", f"_o->has_{key}() ?")
                body = body.replace(f"_o->{key}.empty() ?", f"!_o->has_{key}() ?")
                if f"_o->has_{key}()" not in body or f"_o->{flag}" not in body:
                    raise ValueError(f"Unexpected flatc output for {table}.{key}")
                if copy >= 0 and body.count(f"o.{flag}") != 2:
                    raise ValueError(f"Unexpected flatc output for {table}.{key}")
            text = text[:start] + decl + text[end:begin] + body + text[finish:]
        path.write_text(text)


def write_adapters(dest, tables, labels, choices, required, plate, presence, legacy):
    # flatc supplies the names through Table::Traits and the member types through
    # TableT. Pair the two in declaration order for the native YAML reader.
    cpp = ["// Generated by tools/codegen/generate_flatbuffers.py", "#pragma once",
           '#include "model_generated.h"', "", "namespace physicell_api {"]
    visitors = set(model_tables(tables))
    for name, table in tables.items():
        if name not in visitors:
            continue
        cpp.extend(["", "template<class Reader>", f"void visit({name}T& object, Reader& read)", "{",
                    f"    constexpr auto& keys = {name}::Traits::field_names;"])
        for index, key in enumerate(table):
            if (name, key) in legacy:
                continue
            prefix = f"object.{key}_present = " if key in presence.get(name, ()) else ""
            cpp.append(f"    {prefix}read(keys[{index}], object.{key});")
        cpp.append("}")
    cpp.append("}")
    (dest / CPP / "yaml_generated.h").write_text("\n".join(cpp) + "\n")
    cell = tables["PlateCell"]
    scalars = {k: v for k, v in labels.items() if cell[k] == "double"}
    groups = {k: v for k, v in labels.items() if cell[k] == "[NumberEntry]"}
    for table, key in legacy:
        del tables[table][key]
    bindings = dict(FIELDS=tables, CHOICES=choices, REQUIRED=required)
    (dest / PYTHON / "_contract.py").write_text(
        "# Generated by tools/codegen/generate_flatbuffers.py\n" +
        "".join(f"{key} = {pformat(value, sort_dicts=False)}\n" for key, value in bindings.items())
    )
    write_plate_labels(dest, cell, scalars, groups, plate)


def write_plate_labels(dest, cell, scalars, groups, plate):
    cpp = ["// Generated by tools/codegen/generate_flatbuffers.py", "#pragma once",
           '#include "plate_generated.h"', "#include <string_view>"]
    cpp.extend(["", "namespace PhysiCell::plate", "{",
                "inline constexpr auto& names = physicell_api::PlateCell::Traits::field_names;",
                "template<class T> struct Field { std::string_view name, native_label; T member; };"])
    for key in ("position", "cell_type"):
        value = plate[key]
        cpp.append(f"inline constexpr std::string_view {key} = names[{list(cell).index(value)}];")
    count = plate["count"]
    cpp.append(f"inline constexpr std::size_t coordinate_count = {count};")
    for kind, labels in (("scalar", scalars), ("group", groups)):
        if len(set(labels.values())) != len(labels):
            raise ValueError(f"Duplicate native plate {kind} label")
        member = f"decltype(&physicell_api::PlateCellT::{next(iter(labels))})"
        cpp.append(f"inline constexpr std::array<Field<{member}>, {len(labels)}> {kind}s{{{{")
        cpp.extend(f'    {{names[{list(cell).index(key)}], "{label}", &physicell_api::PlateCellT::{key}}},' for key, label in labels.items())
        cpp.append("}};")
    cpp.append("}")
    (dest / CPP / "plate_labels_generated.h").write_text("\n".join(cpp) + "\n")


def generate(flatc: str, dest: Path) -> None:
    tables, labels, choices, required, plate, presence, legacy = read_contract()
    version = (ROOT / "third_party/flatbuffers/VERSION").read_text().strip()
    actual = subprocess.check_output([flatc, "--version"], text=True).strip()
    if actual != f"flatc version {version}":
        raise SystemExit(f"Expected flatc {version}, got {actual}")
    cpp = ["--cpp", "--scoped-enums", "--cpp-std", "c++17", "--cpp-static-reflection"]
    # The host loader still needs accessors for two retired wire slots.
    # Keep these fields out of the Python and YAML configuration APIs.
    native = dest / "native"
    native.mkdir()
    for path in SCHEMAS:
        (native / path.name).write_text(path.read_text().replace(" (deprecated);", ";"))
    for flags, directory, schemas in [(cpp, CPP, sorted(native.glob("*.fbs"))), (["--python"], PYTHON.parent, SCHEMAS)]:
        subprocess.run([flatc, *flags, "--gen-object-api", "--no-warnings", "-o", dest / directory,
                        *schemas], check=True)
    preserve_presence(dest, presence)
    # flatc omits deprecated accessors. Detect the original vtable entries
    # before unpacking so an edit and repack cannot silently erase them.
    for table, key in sorted(legacy):
        path = dest / PYTHON / f"{table}.py"
        source = path.read_text()
        arg = table[0].lower() + table[1:]
        marker = f"    def _UnPack(self, {arg}):\n        if {arg} is None:\n            return\n"
        if source.count(marker) != 1:
            raise ValueError(f"Cannot guard legacy slots in {table}")
        offset = 4 + 2 * list(tables[table]).index(key)
        field = key.removeprefix("legacy_")
        guard = (f"        if {arg}._tab.Offset({offset}):\n"
                 f'            raise ValueError("Legacy FlatBuffer {table}.{field}. '
                 'Export YAML with the original Python version and reload with Model.from_yaml().")\n')
        path.write_text(source.replace(marker, marker + guard))
    write_adapters(dest, tables, labels, choices, required, plate, presence, legacy)
    package = dest / PYTHON
    exports = ['"""Generated host configuration objects."""', ""]
    exports.extend(f"from .{name} import {name}T as {name}" for name in sorted(tables))
    exports.extend([
        "",
        "# The public classes shadow flatc's same-named modules. Its nested unpackers",
        "# still resolve physicell_api.Child.ChildT through the package attribute.",
        "from ._contract import FIELDS as _FIELDS",
        "",
        "for _name in _FIELDS:",
        "    _cls = globals()[_name]",
        "    setattr(_cls, _cls.__name__, _cls)",
    ])
    (package / "__init__.py").write_text("\n".join(exports) + "\n")
    (package / "py.typed").touch()


def outputs(base: Path) -> set[Path]:
    return {path.relative_to(base) for directory in (CPP, PYTHON)
            for path in (base / directory).glob("*") if path.suffix in {".h", ".py", ".typed"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    local = ROOT / "build/flatbuffers/bin/flatc"
    flatc = os.environ.get("FLATC") or (str(local) if os.access(local, os.X_OK) else shutil.which("flatc"))
    if not flatc:
        parser.error("Run make install-flatc or set FLATC")
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        try:
            generate(flatc, dest)
        except subprocess.CalledProcessError as error:
            raise SystemExit("src/schema/model.fbs:1: PC002 flatc rejected the schema. "
                             "Fix: Correct the declaration reported above and run make flatbuffers.") from error
        except ValueError as error:
            if "PC002" in str(error):
                raise SystemExit(str(error)) from error
            raise SystemExit(f"src/schema/model.fbs:1: PC002 {error}. "
                             "Fix: Check the generator against the pinned flatc output.") from error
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
            raise SystemExit("\n".join(
                f"{path}:1: PC002 stale FlatBuffers output. Fix: Run make flatbuffers and remove obsolete outputs."
                for path in sorted(stale)
            ))


if __name__ == "__main__":
    main()
