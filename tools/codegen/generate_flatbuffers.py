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
REFERENCE = Path("docs/configuration-fields.md")
SCHEMAS = sorted((ROOT / "src/schema").glob("*.fbs"))
SCALARS = {"bool", "long", "double", "uint", "ulong"}


DESCRIPTORS = {
    "map_key": "MAP_KEYS", "map_value": "MAP_VALUES", "inline_fields": "INLINE_FIELDS",
    "preserve_empty": "PRESERVE_EMPTY", "identifier": "IDENTIFIERS", "reference": "REFERENCES",
    "units": "UNITS", "length": "VECTOR_LENGTHS", "profile_block": "PROFILE_BLOCKS",
    "sequence_role": "SEQUENCE_ROLES", "choice_group": "CHOICE_GROUPS",
    "scalar_or_vector": "SCALAR_OR_VECTOR", "text_role": "TEXT_ROLES",
    "authoring_default": "AUTHORING_DEFAULTS", "selector_targets": "SELECTOR_TARGETS",
    "inheritance": "INHERITANCE", "empty_clears": "EMPTY_CLEARS",
}
FLAGS = {"inline_fields", "profile_block", "scalar_or_vector", "mandatory", "required",
         "preserve_empty", "type_column", "deprecated"}
ROLES = {"ordered_program", "ordered_events", "repeated_updates", "ordered_groups", "measurements", "multi_target"}
IDENTIFIER = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")


def attributes(text, location):
    result = {}
    while text:
        match = re.match(r'(\w+)(?:\s*:\s*(?:"([^"]*)"|(\d+)))?\s*(?:,\s*(?=\w)|$)', text)
        if not match:
            raise ValueError(f"{location}: PC002 malformed attributes {text}")
        key, value, number = match.groups()
        if key == "id":
            raise ValueError(f"{location}: PC002 explicit slot ID. Fix: Use declaration order.")
        if key in {"length", "coordinates"}:
            valid = number and int(number) > 0
        elif key in FLAGS:
            valid = value is None and number is None
        else:
            valid = (key in DESCRIPTORS or key in {"allowed", "column"}) and (value or key == "column")
        if not valid or key in result:
            raise ValueError(f"{location}: PC002 invalid or duplicate attribute {key}")
        result[key] = int(number) if number else True if value is None else value
        text = text[match.end():]
    return result


def validate_contract(tables, metadata, locations):
    families = set(metadata["IDENTIFIERS"].values())
    for name, table in tables.items():
        for key, kind in table.items():
            field = name, key
            child = kind.strip("[]")
            vector = kind.startswith("[")
            attrs = {a: metadata[d][field] for a, d in DESCRIPTORS.items() if field in metadata[d]}

            def require(condition, reason):
                if not condition:
                    raise ValueError(f"{locations[field]}: PC002 {name}.{key} {reason}")

            mapping = attrs.get("map_key")
            if mapping:
                entry = tables.get(child, {})
                require(vector and entry.get(mapping) == "string", "map_key must select a string member")
                require(attrs.get("sequence_role", "repeated_updates") == "repeated_updates", "conflicting sequence_role")
            if value := attrs.get("map_value"):
                require(mapping and value != mapping and set(tables[child]) == {mapping, value},
                        "map_value needs map_key and exactly one value member")
            if role := attrs.get("sequence_role"):
                require(vector and role in ROLES, "invalid sequence_role")
            if "inline_fields" in attrs:
                require(kind in tables, "inline_fields requires a record")
            if "scalar_or_vector" in attrs:
                require(vector and child in SCALARS - {"bool"} and not mapping, "expected a numeric vector")
            if "length" in attrs:
                require(vector, "length requires a vector")
            if "preserve_empty" in attrs:
                require(vector or kind == "string", "cannot preserve_empty")
            if "profile_block" in attrs and (vector or kind == "string"):
                require("preserve_empty" in attrs, "profile_block needs preserve_empty")
            if "reference" in attrs or "identifier" in attrs:
                family = attrs.get("reference", attrs.get("identifier"))
                require(IDENTIFIER.fullmatch(family) and family in families, "unknown identifier or reference family")
                require((mapping or child == "string") and not {"identifier", "reference"} <= attrs.keys(),
                        "invalid identifier/reference attributes")

    def public(name, parents):
        if name in parents:
            raise ValueError(f"{locations[name]}: PC002 recursive inline_fields in {name}")
        result = {}
        for key, kind in tables[name].items():
            if (name, key) in metadata["INLINE_FIELDS"]:
                fields = public(kind, parents | {name})
            else:
                fields = {key: kind}
            if result.keys() & fields.keys():
                raise ValueError(f"{locations[name, key]}: PC002 inline field collision in {name}")
            result.update(fields)
        return result

    for name in tables:
        public(name, set())


def read_contract(sources=None, *, locations=None, metadata=None):
    """Read field types and native input attributes in declaration order."""
    tables, labels, choices, required, plate = {}, {}, {}, [], {}
    if locations is None:
        locations = {}
    if metadata is None:
        metadata = {}
    metadata.update({key: {} for key in DESCRIPTORS.values()})
    metadata["FILE_IDENTIFIER"] = None
    presence = {}
    if sources is None:
        sources = {(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): path.read_text() for path in SCHEMAS}
    for path, source in sources.items():
        name = None
        for number, line in enumerate(source.splitlines(), 1):
            location = f"{path}:{number}"
            line = line.partition("//")[0].strip()
            if match := re.fullmatch(r'file_identifier "([ -~]{4})";', line):
                if metadata["FILE_IDENTIFIER"] is not None:
                    raise ValueError(f"{location}: PC002 duplicate file_identifier")
                metadata["FILE_IDENTIFIER"] = match[1].encode()
                continue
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
            flags = attributes(attrs, location)
            if "deprecated" in flags:
                continue
            for attr, value in flags.items():
                if attr in DESCRIPTORS:
                    metadata[DESCRIPTORS[attr]][name, key] = value
            if kind in SCALARS and not default:
                raise ValueError(f"{location}: PC002 {name}.{key} loses presence. Fix: Use {key}:{kind} = null;")
            if locations is not None:
                locations[name, key] = location
            tables[name][key] = kind
            if attrs:
                if "preserve_empty" in flags:
                    presence.setdefault(name, []).append(key)
                if "coordinates" in flags:
                    plate["position"] = key
                    plate["count"] = flags["coordinates"]
                if "type_column" in flags:
                    plate["cell_type"] = key
                if "column" in flags:
                    labels[key] = flags["column"]
                if "allowed" in flags:
                    choices[name, key] = tuple(flags["allowed"].split(","))
                if "mandatory" in flags or "required" in flags:
                    required.append((name, key))
    validate_contract(tables, metadata, locations)
    return tables, labels, choices, required, plate, presence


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


def read_expression(name, key, kind, index, metadata):
    field = name, key
    args = f"keys[{index}], object.{key}"
    if field in metadata["INLINE_FIELDS"]:
        return f"read.inline_record({args})"
    if field in metadata["SCALAR_OR_VECTOR"]:
        return f"read.numbers({args})"
    if member := metadata["MAP_KEYS"].get(field):
        child = kind[1:-1]
        repeated = str(metadata["SEQUENCE_ROLES"].get(field) == "repeated_updates").lower()
        empty = str(field in metadata["PRESERVE_EMPTY"]).lower()
        args += f', "{member}", &{child}T::{member}, {repeated}, {empty}'
        if value := metadata["MAP_VALUES"].get(field):
            args += f", &{child}T::{value}"
            if (child, value) in metadata["PRESERVE_EMPTY"]:
                args += f", &{child}T::{value}_present"
        return f"read.entries({args})"
    return f"read({args})"


def authoring_checks(tables, meta):
    """Generate a shared post-read walk for native YAML and verified buffers."""
    cpp = []
    for name, table in tables.items():
        blocks = [key for key in table if (name, key) in meta["PROFILE_BLOCKS"]]
        if not blocks:
            continue
        cpp.extend(["", f"inline void substitute_profile({name}T& local, const {name}T& source)", "{",
                    f"    {name}T copy(source);"])
        for key in blocks:
            present = (name, key) in meta["PRESERVE_EMPTY"]
            test = f"local.has_{key}()" if present else f"local.{key}"
            cpp.append(f"    if (!{test}) {{")
            cpp.append(f"        local.{key} = std::move(copy.{key});")
            if present:
                cpp.append(f"        local.{key}_present = copy.{key}_present;")
            cpp.append("    }")
        cpp.append("}")

    names = {name for group in ("MAP_KEYS", "IDENTIFIERS", "REFERENCES", "VECTOR_LENGTHS")
             for name, key in meta[group]}
    while True:
        parents = {name for name, table in tables.items() if any(t.strip("[]") in names for t in table.values())}
        if parents <= names:
            break
        names |= parents
    if "Model" not in names:
        return cpp + ["", "template<class Check> void validate_authoring(const ModelT&, Check) {}"]
    for name in sorted(names):
        cpp.append(f"template<class Check> void inspect(const {name}T&, Check&, const std::string&);")
    for name in sorted(names):
        cpp += ["", "template<class Check>",
                f"void inspect(const {name}T& row, Check& check, const std::string& path)", "{"]
        for key, kind in tables[name].items():
            field = name, key
            child = kind.strip("[]")
            path = f'path + ".{key}"'
            value = f"row.{key}"
            if length := meta["VECTOR_LENGTHS"].get(field):
                present = f"row.has_{key}()" if field in meta["PRESERVE_EMPTY"] else f"!{value}.empty()"
                cpp.append(f"    if ({present}) check.length({path}, {value}.size(), {length});")
            family = meta["IDENTIFIERS"].get(field) or meta["REFERENCES"].get(field)
            if meta["TEXT_ROLES"].get(field) == "label":
                cpp.append(f"    if (row.has_{key}()) check.nonempty({path}, {value});")
            member = meta["MAP_KEYS"].get(field)
            if member:
                unique = str(meta["SEQUENCE_ROLES"].get(field) != "repeated_updates").lower()
                cpp.append(f"    check.keys({path}, {value}, &{child}T::{member}, {unique});")
            if child not in names and not family:
                continue
            if kind.startswith("["):
                cpp.append(f"    for (const auto& item : {value}) {{")
                suffix = f"item->{member}" if member else "item"
                if family:
                    cpp.append(f'        check.identifier({path}, {suffix});')
                if child in names:
                    nested = f'{path} + "." + item->{member}' if member else path
                    cpp.append(f"        inspect(*item, check, {nested});")
                cpp.append("    }")
            elif family:
                present = f"row.has_{key}()" if field in meta["PRESERVE_EMPTY"] else f"!{value}.empty()"
                cpp.append(f"    if ({present}) check.identifier({path}, {value});")
            else:
                cpp.append(f"    if ({value}) inspect(*{value}, check, {path});")
        cpp.append("}")
    return cpp + ["", "template<class Check> void validate_authoring(const ModelT& model, Check check)",
                  '{ inspect(model, check, "model"); }']


def native_names(tables, metadata):
    """Generate one native lowering walk for annotated public names."""
    families = set(tables.get("NativeNames", ())) - {"by_cell"}
    fields = {
        (table, key): family for category in ("IDENTIFIERS", "REFERENCES")
        for (table, key), family in metadata[category].items()
        if family in families
    }
    names = {for_table for for_table, _ in fields}
    if "ReactionRegulator" in tables:
        names.add("ReactionRegulator")
    while True:
        parents = {table for table, row in tables.items() if any(t.strip("[]") in names for t in row.values())}
        if parents <= names:
            break
        names |= parents
    cpp = [f"template<class Translate> void lower_names({table}T&, Translate&, std::string_view = {{}});"
           for table in sorted(names)]
    for table in sorted(names):
        cpp.extend(["", "template<class Translate>",
                    f"void lower_names({table}T& row, Translate& translate, std::string_view scope)", "{"])
        if table == "Cell":
            cpp.append("    const auto cell_scope = row.name;")
            cpp.append("    scope = cell_scope;")
        if table == "PlateCell":
            cpp.append("    const auto cell_scope = row.cell_type;")
            cpp.append("    if (!cell_scope.empty()) scope = cell_scope;")
        if table in {"InitialPopulation", "Insertion"}:
            cpp.append("    const auto cell_scope = row.defaults ? row.defaults->cell_type : std::string{};")
            cpp.append("    if (!cell_scope.empty()) scope = cell_scope;")
        if table == "ReactionRegulator":
            for source, family in (("species", "species"), ("substrate", "substrates"), ("lesion", "lesion_classes")):
                cpp.append(f'    if (row.source == "{source}") translate("{family}", row.name, false, scope);')
        for key, kind in tables[table].items():
            if family := fields.get((table, key)):
                declares = str((table, key) in metadata["IDENTIFIERS"]).lower()
                if kind == "string":
                    cpp.append(f'    translate("{family}", row.{key}, {declares}, scope);')
                elif kind == "[string]":
                    cpp.append(f'    for (auto& value : row.{key}) translate("{family}", value, {declares}, scope);')
                elif map_key := metadata["MAP_KEYS"].get((table, key)):
                    cpp.append(f'    for (auto& item : row.{key}) translate("{family}", item->{map_key}, {declares}, scope);')
                    if table == "ForkRemodeling" and key == "products":
                        cpp.append(f'    for (auto& item : row.{key}) translate("{family}", item->value, false, scope);')
            base = kind.strip("[]")
            if base in names:
                if kind.startswith("["):
                    cpp.append(f"    for (auto& item : row.{key}) lower_names(*item, translate, scope);")
                else:
                    cpp.append(f"    if (row.{key}) lower_names(*row.{key}, translate, scope);")
        cpp.append("}")
    return cpp


def write_adapters(dest, tables, labels, choices, required, plate, presence, metadata):
    # flatc supplies the names through Table::Traits and the member types through
    # TableT. Pair the two in declaration order for the native YAML reader.
    cpp = ["// Generated by tools/codegen/generate_flatbuffers.py", "#pragma once",
           '#include "model_generated.h"', '#include <string_view>', "", "namespace physicell_api {"]
    visitors = set(model_tables(tables))
    visitors.update(tables[t][k][1:-1] for t, k in metadata["MAP_KEYS"] if t in visitors)
    for name, table in tables.items():
        if name not in visitors:
            continue
        cpp.extend(["", "template<class Reader>", f"void visit({name}T& object, Reader& read)", "{",
                    f"    constexpr auto& keys = {name}::Traits::field_names;"])
        for index, key in enumerate(table):
            prefix = f"object.{key}_present = " if key in presence.get(name, ()) else ""
            cpp.append(f"    {prefix}{read_expression(name, key, table[key], index, metadata)};")
        cpp.append("}")
    selectors = metadata["SELECTOR_TARGETS"]
    for table in sorted({table for table, _ in selectors}):
        cpp.extend(["", f'inline std::string_view selector_target(const {table}T& row)', "{"])
        for (owner, field), tokens in selectors.items():
            if owner == table:
                match = " || ".join(f'row.kind == "{token}"' for token in tokens.split(","))
                cpp.append(f'    if ({match}) return "{field}";')
        cpp.extend(["    return {};", "}"])
    cpp.extend(authoring_checks(tables, metadata))
    cpp.extend(native_names(tables, metadata))
    cpp.append("}")
    (dest / CPP / "yaml_generated.h").write_text("\n".join(cpp) + "\n")
    cell = tables["PlateCell"]
    scalars = {k: v for k, v in labels.items() if cell[k] == "double"}
    groups = {k: v for k, v in labels.items() if cell[k] == "[NumberEntry]"}
    bindings = dict(FIELDS=tables, CHOICES=choices, REQUIRED=required, **metadata)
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


def constructors():
    return '''
from inspect import Parameter as _Parameter, Signature as _Signature
from ._contract import INLINE_FIELDS as _inline


def _public(table):
    for key, child in _FIELDS[table].items():
        if (table, key) in _inline:
            yield from _public(child)
        else:
            yield key


def _install(cls, table):
    original = cls.__init__
    public = tuple(_public(table))

    def initialize(self, **kwargs):
        original(self)
        if not kwargs:
            return
        from physicell.messages import bind_constructor
        for name, value in kwargs.items():
            if name not in public:
                raise TypeError(f"{table}: unknown keyword {name!r}")
            bind_constructor(self, table, name, value)

    initialize.__signature__ = _Signature([
        _Parameter("self", _Parameter.POSITIONAL_ONLY),
        *(_Parameter(key, _Parameter.KEYWORD_ONLY, default=None) for key in public),
    ])
    cls.__init__ = initialize


for _name in _FIELDS:
    _install(globals()[_name], _name)
'''


def write_reference(dest, tables, required, choices, metadata):
    """Render the public shape, projecting named entries and flattening traits."""
    scalar_types = {"bool": "bool", "double": "float", "long": "int",
                    "ulong": "int", "uint": "int", "string": "str"}
    sections = {}
    pending = [("Model", "", None, ""), ("Study", "Study.", None, "")]

    def annotation(kind):
        if kind == "YamlValue":
            return "YAML value"
        if kind == "NumberMap":
            return "dict[str, float]"
        if kind.startswith("["):
            child = kind[1:-1]
            return "dict[str, float]" if child == "NumberEntry" else f"list[{annotation(child)}]"
        if kind in scalar_types:
            return scalar_types[kind]
        return kind

    def publish(table, prefix, hidden, inherited, rows):
        for key, kind in tables[table].items():
            if key == hidden:
                continue
            field = table, key
            location = f"{prefix}{key}"
            category = metadata["INHERITANCE"].get(field, inherited)
            if field in metadata["INLINE_FIELDS"]:
                publish(kind, prefix, None, category, rows)
                continue

            element = kind.strip("[]")
            map_key = metadata["MAP_KEYS"].get(field)
            map_value = metadata["MAP_VALUES"].get(field)
            value_field = (element, map_value) if map_value else field
            key_field = (element, map_key) if map_key else field
            payload = tables[element][map_value] if map_value else element
            python = annotation(payload)
            shape = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}.get(python, "mapping")
            child_prefix = location + "."
            if map_key:
                python = f"dict[str, {python}]"
                shape = "ordered mapping"
                child_prefix = location + ".<id>."
            elif field in metadata["SCALAR_OR_VECTOR"]:
                python = f"{python} or list[{python}]"
                shape = "number or sequence"
            elif kind.startswith("["):
                python = f"list[{python}]"
                shape = "sequence in supplied order"
                child_prefix = location + "[]."
            elif element == "YamlValue":
                shape = "scalar, sequence or mapping"
            if length := metadata["VECTOR_LENGTHS"].get(field):
                shape += f" of {length}"
            selector = (element, "kind") in choices and any(
                owner == element for owner, _ in metadata["SELECTOR_TARGETS"])
            if selector:
                shape = "selector string or mapping"

            needed = "Required" if field in required else "Optional"
            if group := metadata["CHOICE_GROUPS"].get(field):
                needed = f"One of '{group}'"
            roles = [
                f"{label} {family}"
                for collection, label in (("IDENTIFIERS", "declares"), ("REFERENCES", "references"))
                if (family := metadata[collection].get(field) or metadata[collection].get(key_field))
            ]
            default = metadata["AUTHORING_DEFAULTS"].get(field, "Unset" if field not in required else "")
            clear = metadata["EMPTY_CLEARS"].get(field)
            if clear is None and field in metadata["PRESERVE_EMPTY"]:
                clear = "Empty value preserved"
            values = choices.get(field) or choices.get(key_field)
            if selector:
                values = choices[element, "kind"]
            block_category = category
            if field in metadata["PROFILE_BLOCKS"]:
                block_category += ", whole profile block" if block_category else "Whole profile block"
            rows.append([
                f"`{location}`", f"`{python}`", shape, needed,
                metadata["UNITS"].get(value_field, ""), ", ".join(values or ()),
                ", ".join(roles), default, block_category, clear or "",
            ])
            if payload in tables and payload not in ("YamlValue", "NumberMap"):
                pending.append((payload, child_prefix, map_key if not map_value else None, category))

    for table, prefix, hidden, inherited in pending:
        if (table, hidden) not in sections:
            rows = []
            sections[table, hidden] = rows
            publish(table, prefix, hidden, inherited, rows)

    lines = [
        "# Configuration field inventory", "",
        "<!-- Generated by tools/codegen/generate_flatbuffers.py. Edit src/schema/*.fbs. -->", "",
        "These paths show where each generated record is used. Shared records use the same fields at their other",
        "locations. `<id>` denotes a mapping key and `[]` an ordered sequence item. Python constructors accept",
        "the same keys as YAML. Types shown here describe authored inputs.", "",
        "Unset fields are resolved by native preparation. See the [settings reference](settings-reference.md)",
        "for conditional requirements, scientific units, engine defaults and examples.", "",
    ]
    for (table, hidden), rows in sorted(sections.items(), key=lambda item: (item[0][0], item[0][1] or "")):
        if not rows:
            continue
        header = table if not hidden else f"{table} mapping records"
        lines.extend([
            f"## {header}", "",
            "| Public path | Python | YAML | Required | Units | Allowed values | Identifier family | On omission | Inheritance | Empty value |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            *("| " + " | ".join(value.replace("|", r"\|") if value else "—" for value in row) + " |" for row in rows),
            "",
        ])
    target = dest / REFERENCE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines))


def generate(flatc: str, dest: Path) -> None:
    metadata = {}
    tables, labels, choices, required, plate, presence = read_contract(metadata=metadata)
    tag = metadata["FILE_IDENTIFIER"]
    if tag != b"PCM2":
        raise ValueError("PC002: Configuration binding generation requires PCM2")
    version = (ROOT / "third_party/flatbuffers/VERSION").read_text().strip()
    actual = subprocess.check_output([flatc, "--version"], text=True).strip()
    if actual != f"flatc version {version}":
        raise SystemExit(f"Expected flatc {version}, got {actual}")
    cpp = ["--cpp", "--scoped-enums", "--cpp-std", "c++17", "--cpp-static-reflection"]
    for flags, directory in [(cpp, CPP), (["--python"], PYTHON.parent)]:
        subprocess.run([flatc, *flags, "--gen-object-api", "--no-warnings", "-o", dest / directory,
                        *SCHEMAS], check=True)
    preserve_presence(dest, presence)
    write_adapters(dest, tables, labels, choices, required, plate, presence, metadata)
    write_reference(dest, tables, required, choices, metadata)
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
    exports.append(constructors().rstrip())
    path = package / "Model.py"
    marker = "    def GetRootAs(cls, buf, offset=0):\n"
    source = path.read_text()
    if marker not in source:
        raise RuntimeError("flatc Model root accessor signature changed")
    diagnostic = f"Unsupported FlatBuffer configuration. This runtime requires {tag.decode()}."
    check = (
        f"        if offset < 0 or bytes(buf[offset + 4:offset + 8]) != {tag!r}:\n"
        f"            raise ValueError({diagnostic!r})\n"
    )
    object_marker = "    def InitFromPackedBuf(cls, buf, pos=0):\n"
    if object_marker not in source:
        raise RuntimeError("flatc Model object accessor signature changed")
    path.write_text(source.replace(marker, marker + check, 1).replace(
        object_marker, object_marker + check.replace("offset", "pos"), 1,
    ))
    (package / "__init__.py").write_text("\n".join(exports) + "\n")
    (package / "py.typed").touch()


def outputs(base: Path) -> set[Path]:
    bindings = {path.relative_to(base) for directory in (CPP, PYTHON)
                for path in (base / directory).glob("*") if path.suffix in {".h", ".py", ".typed"}}
    return bindings | ({REFERENCE} if (base / REFERENCE).is_file() else set())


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
