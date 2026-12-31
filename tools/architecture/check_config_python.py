"""Check Python example authoring with the stdlib AST and generated schema metadata."""

import ast
import re
import runpy
import sys
from pathlib import Path

from tools.validation.check_python_api import imports, qualified

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = runpy.run_path(str(ROOT / "src/python/physicell/_generated/_contract.py"))
FIELDS = CONTRACT["FIELDS"]
ENTRY_RECORDS = {
    FIELDS[table][key][1:-1]
    for table, key in CONTRACT["MAP_VALUES"]
    if CONTRACT["SEQUENCE_ROLES"].get((table, key)) != "repeated_updates"
}
COORDINATES = {
    ("CellLattice", "counts"), ("CellLattice", "origin_um"), ("CellLattice", "spacing_um"),
    ("PlateCell", "position_um"), ("WellGeometry", "center_um"), ("Positions", "mesh_multipliers"),
}
NUMBERS = {"bool", "double", "long", "uint", "ulong"}
IDENTIFIER = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
MODEL_LOADERS = {
    "from_yaml", "from_xml", "from_file", "load", "load_config", "from_settings",
    "from_bytes", "_from_record", "InitFromPackedBuf", "GetRootAs",
}
YAML_LOADERS = {"load", "safe_load", "full_load", "unsafe_load"}


def public_fields(table):
    for key, kind in FIELDS[table].items():
        if (table, key) in CONTRACT["INLINE_FIELDS"]:
            yield from public_fields(kind)
        else:
            yield key, (table, key)


class PythonConfig(ast.NodeVisitor):
    def __init__(self, path):
        self.path = path
        self.errors = []
        self.aliases = {}
        self.values = {}

    def report(self, node, code, message, fix):
        self.errors.append(f"{self.path}:{node.lineno}: {code} {message} Fix: {fix}")

    def check(self, tree):
        for node, local, target in imports(tree):
            self.aliases[local] = local if isinstance(node, ast.Import) and target.startswith(local + ".") else target
            if (
                target.split(".")[0] == "examples"
                or (isinstance(node, ast.ImportFrom) and node.level)
                or (ROOT / "examples" / target.split(".")[0] / "model.py").is_file()
            ):
                self.report(node, "PC711", "The model imports construction code from another example.",
                            "Keep experiment-specific fragments inside model.py.")
            if (target == "physicell" and local != "pc") or target.startswith("physicell."):
                self.report(node, "PC711", "Use the public Python authoring API.",
                            "Import physicell as pc and use pc.Model and its typed records.")
        self.visit(tree)
        return self.errors

    def visit_Attribute(self, node):
        if qualified(node, self.aliases) == "physicell._generated":
            self.report(node, "PC711", "Low-level generated FlatBuffers access.",
                        "Use the public constructors on pc.")
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        outer = self.values
        arguments = {arg.arg for arg in ast.iter_child_nodes(node.args) if isinstance(arg, ast.arg)}
        self.values = {name: value for name, value in outer.items() if name not in arguments}
        self.generic_visit(node)
        self.values = outer

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node):
        self.generic_visit(node)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.values[target.id] = self.resolve(node.value)

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        if node.value is not None and isinstance(node.target, ast.Name):
            self.values[node.target.id] = self.resolve(node.value)

    def resolve(self, node):
        return self.values.get(node.id, node) if isinstance(node, ast.Name) else node

    def literal(self, node):
        try:
            return ast.literal_eval(self.resolve(node))
        except (TypeError, ValueError):
            return None

    def identifier(self, field, node):
        name = self.literal(node)
        if (
            (field in CONTRACT["IDENTIFIERS"] or field in CONTRACT["REFERENCES"])
            and isinstance(name, str) and not IDENTIFIER.fullmatch(name)
        ):
            self.report(self.resolve(node), "PC709", f"Invalid model identifier {name!r}.",
                        "Use lowercase snake_case and update references. Use label for presentation.")

    def field(self, field, node):
        node = self.resolve(node)
        kind = FIELDS[field[0]][field[1]]
        element = kind.strip("[]")
        items = node.elts if isinstance(node, (ast.List, ast.Tuple)) else [node]
        name = ".".join(field)
        if element in NUMBERS:
            for item in items:
                if isinstance(self.literal(item), str):
                    self.report(self.resolve(item), "PC713", f"{name} uses text for a number or boolean.",
                                "Pass a Python number or boolean.")
            if (field in COORDINATES or CONTRACT["VECTOR_LENGTHS"].get(field) in (2, 3)) and (
                isinstance(node, (ast.List, ast.Tuple)) and node.end_lineno != node.lineno
            ):
                self.report(node, "PC713", f"{name} spans multiple lines.", "Write the vector on one line.")
        if (default := CONTRACT["AUTHORING_DEFAULTS"].get(field)) is not None:
            value = self.literal(node)
            if kind == "bool":
                matches = type(value) is bool and value == (default == "true")
            elif kind in NUMBERS:
                try:
                    default_value = ast.literal_eval(default)
                except (SyntaxError, ValueError):
                    # Descriptive defaults (e.g. "General boundary value")
                    # have no numeric value to repeat; skip the PC713 check.
                    default_value = None
                matches = type(value) in {int, float} and value == default_value
            else:
                matches = value == default
            if matches:
                self.report(node, "PC713", f"{name} repeats its declared default.",
                            "Omit the keyword to use its default.")
        if element == "string":
            for item in items:
                self.identifier(field, item)
        elif member := CONTRACT["MAP_KEYS"].get(field):
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    if key is None:
                        continue
                    self.identifier(field, key)
                    self.identifier((element, member), key)
                    if field == ("Model", "parameters") and self.literal(key) in ("number_of_cells", "random_seed"):
                        self.report(key, "PC710", f"Obsolete {self.literal(key)} parameter.",
                                    "Use initial.random_per_type or options.seed.")
                    if projected := CONTRACT["MAP_VALUES"].get(field):
                        self.field((element, projected), value)
                    else:
                        self.record(element, value)
            elif kind.startswith("[") and CONTRACT["SEQUENCE_ROLES"].get(field) != "repeated_updates":
                if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
                    self.report(node, "PC711", f"Manual named entry record for {name}.",
                                "Use an ordered mapping keyed by each record's identifier.")
        elif element in FIELDS:
            for item in items:
                self.record(element, item)

    def record(self, table, node):
        node = self.resolve(node)
        if table == "NumberMap" and isinstance(node, ast.Dict):
            for value in node.values:
                self.field(("NumberEntry", "value"), value)
            return
        if table != "YamlValue" and (
            isinstance(node, ast.Dict) or (table in {"Signal", "Behavior"} and isinstance(self.literal(node), str))
        ):
            self.report(node, "PC711", f"Structured {table} input requires a typed constructor.",
                        f"Use pc.{table}(...) for this record.")

    def visit_Dict(self, node):
        seen = set()
        for key in node.keys:
            if isinstance(name := self.literal(key), str):
                if name in seen:
                    self.report(key, "PC709", f"Duplicate mapping key {name!r}.", "Supply one value for this key.")
                seen.add(name)
        self.generic_visit(node)

    def visit_Call(self, node):
        func = qualified(self.resolve(node.func), self.aliases)
        owner, _, symbol = func.rpartition(".")
        if (
            (owner == "physicell.Model" and symbol in MODEL_LOADERS)
            or (owner == "yaml" and symbol in YAML_LOADERS)
            or ((func == "open" or symbol in {"open", "read_text", "read_bytes"}) and any(
                isinstance(child, (ast.Constant, ast.Name))
                and isinstance(value := self.literal(child), str)
                and Path(value).suffix in {".yaml", ".yml"}
                for child in ast.walk(node)
            ))
        ):
            self.report(node, "PC711", "The model loads configuration data from a file.",
                        "Construct the model independently with pc.Model and typed records.")
        if owner == "physicell":
            if symbol in ENTRY_RECORDS or symbol == "NamedValue":
                self.report(node, "PC711", f"Manual named entry record {symbol}.",
                            "Use an ordered mapping keyed by each record's identifier.")
            elif symbol not in FIELDS:
                self.report(node, "PC710", f"Unknown configuration constructor {symbol}.",
                            "Use a public record from the current schema.")
            else:
                fields = dict(public_fields(symbol))
                if symbol == "Model":
                    fields.update(input_root=None, seed=None)
                self.constructor(node, fields)
        self.generic_visit(node)

    def constructor(self, node, fields):
        for keyword in node.keywords:
            key = keyword.arg
            if key is None:
                continue
            if not IDENTIFIER.fullmatch(key):
                self.report(keyword, "PC711", f"Generated constructor keyword {key} is not lowercase snake_case.",
                            "Use the public snake_case keyword from the configuration reference.")
            elif key not in fields:
                self.report(keyword, "PC710", f"Unknown configuration keyword {key}.",
                            "Use a field from the current schema.")
            elif fields[key] is not None:
                self.field(fields[key], keyword.value)


def violations(path, source):
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as error:
        return [f"{path}:{error.lineno}: PC710 {error.msg}. Fix: Correct the Python syntax."]
    return PythonConfig(path).check(tree)


def main():
    errors = [
        issue for path in sorted(Path("examples").glob("*/model.py"))
        for issue in violations(path, path.read_bytes())
    ]
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main()
