"""PC301 uses generated records. PC302 reads, writes and runs models through Model."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "src/python/physicell/_generated/_contract.py"
TABLES = next(
    ast.literal_eval(node.value)
    for node in ast.parse(CONTRACT.read_text()).body
    if isinstance(node, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "FIELDS" for t in node.targets)
)
FIELDS = {field for fields in TABLES.values() for field in fields}
EXCEPTIONS = {
    "model.Model",
    "model._ModelDumper",
    "runner.RunResult",
    "snapshot.SnapshotMesh",
    "snapshot.SnapshotSubstrate",
    "snapshot.Snapshot",
    "messages.SettingsLoader",
    "messages._View",
    "messages._MappingView",
    "messages.Settings",
    "messages.Entries",
    "messages.Vector",
}
FACTORIES = {
    "dataclasses.make_dataclass",
    "typing.NamedTuple",
    "typing.TypedDict",
    "typing_extensions.TypedDict",
    "typing_extensions.NamedTuple",
    "collections.namedtuple",
}
RECORDS = FACTORIES | {
    "dataclasses.dataclass",
    "pydantic.BaseModel",
    "pydantic.dataclasses.dataclass",
    "attrs.define",
    "attrs.frozen",
    "attrs.mutable",
    "attr.s",
    "attr.define",
}
RECORD_FIX = "Define configuration in src/schema/*.fbs, run make flatbuffers and compose physicell records with functions in physicell/composition.py."
MODEL_FIX = "Use Model.to_bytes(), Model.to_yaml(), Model.from_bytes() or Model.from_yaml() in src/python/physicell/model.py."
VIEW_FIX = (
    "Use Model.settings or Model.to_object() and keep field traversal in src/python/physicell/messages.py."
)


def qualified(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return qualified(node.value, aliases) + "." + node.attr
    if isinstance(node, ast.Call):
        return qualified(node.func, aliases)
    if isinstance(node, ast.Subscript):
        return qualified(node.value, aliases)
    return ""


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                first = alias.name.split(".")[0]
                yield node, alias.asname or first, alias.name
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                yield node, alias.asname or alias.name, f"{node.module or ''}.{alias.name}"


def is_record(name):
    module, _, record = name.rpartition(".")
    return name.startswith("physicell._generated.") or (module == "physicell" and record in TABLES)


def field_map(node):
    """Recognize literal schema-to-attribute maps, leaving settings dictionaries alone."""
    renamed = set()
    for key, value in zip(node.keys, node.values):
        if not isinstance(key, ast.Constant) or not isinstance(value, ast.Constant):
            continue
        if key.value in FIELDS and "_" in key.value and isinstance(value.value, str):
            first, *rest = key.value.split("_")
            if value.value == first + "".join(part.capitalize() for part in rest):
                renamed.add(key.value)
    return len(renamed) >= 2


def violations(path, source):
    tree = ast.parse(source, filename=str(path))
    parts = Path(path).with_suffix("").parts
    runtime = "physicell" in parts or parts[:2] == ("src", "python")
    module = ".".join(parts[parts.index("physicell") + 1 :]) if "physicell" in parts else ""
    composition = module.split(".")[0] == "composition"
    aliases = {}

    def error(node, rule, reason, fix):
        return f"{path}:{node.lineno}: {rule} {reason}\nFix: {fix}"

    for node, local, target in imports(tree):
        if runtime and isinstance(node, ast.ImportFrom) and node.level == 1:
            target = "physicell" + ("" if target.startswith(".") else ".") + target
        aliases[local] = local if isinstance(node, ast.Import) and target.startswith(local + ".") else target
        if runtime and target.startswith("physicell._generated._contract") and module != "messages":
            yield error(node, "PC302", f"{target} exposes private fields outside messages.py", VIEW_FIX)
        if (
            runtime
            and target.startswith(("physicell_cuda._native", "physicell_xpu._native"))
            and module != "runner"
        ):
            yield error(
                node,
                "PC302",
                f"only runner.py may import {target}",
                "Call Model.simulate() or Model.validate_native() from physicell/model.py.",
            )

    run_dirs = {
        kw.value.id
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "simulate"
        for kw in call.keywords
        if kw.arg == "output_dir" and isinstance(kw.value, ast.Name)
    }
    for node in ast.walk(tree):
        if runtime and module != "messages" and isinstance(node, ast.Dict) and field_map(node):
            yield error(node, "PC302", "field names are translated outside messages.py", VIEW_FIX)
        if runtime and isinstance(node, ast.ClassDef):
            bases = [qualified(base, aliases) for base in node.bases + node.decorator_list]
            if f"{module}.{node.name}" not in EXCEPTIONS and (
                composition
                or node.name.endswith(("Config", "Settings", "Parameters"))
                or node.name in TABLES
                or any(isinstance(child, ast.AnnAssign) for child in node.body)
                or any(isinstance(child, ast.Call) and is_record(qualified(child.func, aliases))
                       for child in ast.walk(node))
                or any(b in RECORDS or is_record(b) for b in bases)
            ):
                yield error(node, "PC301", f"{node.name} defines a second record class", RECORD_FIX)
        if runtime and isinstance(node, ast.Attribute) and node.attr == "_contract" and module != "messages":
            if qualified(node, aliases) == "physicell._generated._contract":
                yield error(node, "PC302", "private schema fields are read outside messages.py", VIEW_FIX)
        if not isinstance(node, ast.Call):
            continue
        name = qualified(node.func, aliases)
        method = name.split(".")[-1]
        if name in {"flatbuffers.Builder", "flatbuffers.builder.Builder"} and module != "model":
            yield error(node, "PC302", f"{name} builds model bytes outside model.py", MODEL_FIX)
        if name in {"physicell.Model.from_xml", "physicell.model.Model.from_xml"}:
            yield error(
                node,
                "PC703",
                "Model.from_xml does not exist",
                "Convert XML using tools/models/convert_model_xml.py then call Model.from_yaml().",
            )
        if method == "from_yaml" and name.endswith("Model.from_yaml") and node.args:
            if any(
                isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and Path(arg.value).name == "model.bin"
                for arg in ast.walk(node.args[0])
            ):
                yield error(
                    node,
                    "PC703",
                    "model.bin is a binary run artifact",
                    "Pass the source model.yaml to Model.from_yaml().",
                )
        if isinstance(node.func, ast.Attribute) and method in {
            "read_bytes",
            "read_text",
            "write_text",
            "write_bytes",
        }:
            receiver = node.func.value
            if isinstance(receiver, ast.BinOp) and isinstance(receiver.op, ast.Div):
                filename = receiver.right
                if isinstance(filename, ast.Constant) and (
                    (filename.value == "model.bin" and method.endswith("_text"))
                    or (filename.value == "model.yaml" and module == "runner" and method.startswith("write"))
                    or (
                        filename.value == "model.yaml"
                        and method.startswith("read")
                        and isinstance(receiver.left, ast.Name)
                        and receiver.left.id in run_dirs
                    )
                ):
                    yield error(
                        node,
                        "PC703",
                        f"{method} uses the wrong format for {filename.value}",
                        "Use (directory / 'model.bin').read_bytes() or write_bytes(model.to_bytes()) as in physicell/runner.py.",
                    )
        if not runtime:
            continue
        if name in FACTORIES:
            yield error(node, "PC301", f"{name} creates a handwritten record", RECORD_FIX)
        if name == "vars" and module != "messages" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Call) and is_record(qualified(arg, aliases)):
                yield error(node, "PC302", "vars() reads generated fields outside messages.py", VIEW_FIX)
        if module != "model" and (method == "Pack" or (
            is_record(name.rpartition(".")[0]) and method in {"InitFromPackedBuf", "GetRootAs"}
        )):
            yield error(node, "PC302", f"{method}() handles model bytes outside model.py", MODEL_FIX)
        if module not in {"model", "messages"} and name in {
            "yaml.load",
            "yaml.safe_load",
            "yaml.full_load",
            "yaml.dump",
            "yaml.safe_dump",
            "yaml.load_all",
            "yaml.safe_load_all",
            "yaml.dump_all",
            "yaml.safe_dump_all",
        }:
            yield error(node, "PC302", f"{name} handles YAML outside model.py and messages.py", MODEL_FIX)
        if composition and method in {"from_yaml", "from_bytes", "to_yaml", "to_bytes"}:
            yield error(node, "PC302", f"composition must work on records directly, without {method}()", VIEW_FIX)
        if module not in {"model", "runner"} and method in {
            "_select_backend",
            "_simulate",
            "validate_flatbuffer",
            "simulate_flatbuffer",
        }:
            yield error(
                node,
                "PC302",
                f"{name} bypasses Model and runner.py",
                "Use Model.validate_native() or Model.simulate() in physicell/model.py.",
            )


def main():
    issues = []
    for directory in ("src/python", "tools"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            relative = path.relative_to(ROOT)
            if not relative.is_relative_to("src/python/physicell/_generated"):
                issues.extend(violations(relative, path.read_text()))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
