"""Regenerate the public PhysiCell messages, or verify the committed copies."""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPP = Path("src/generated/cpp")
PYTHON = Path("src/python")
PACKAGE = "physicell_api"
SCHEMAS = PYTHON / "physicell/schemas"


def editor_schemas(output, sources):
    # Use only the freshly compiled descriptors, even when checking a stale checkout.
    sys.path.insert(0, str(output / PYTHON))
    from physicell_api import options_pb2 as options

    documents = json.loads((ROOT / "src/proto/editor.json").read_text())
    constraints = {key: doc.pop("constraints", {}) for key, doc in documents.items()}
    overrides = {key: doc.pop("fields", {}) for key, doc in documents.items()}

    def shape(doc, field):
        def ref(target, name):
            filename = "" if target == doc else f"{target}-v1.schema.json"
            return {"$ref": f"{filename}#/definitions/{name}"}

        def scalar():
            message = field.message_type
            if message is not None:
                meta = message.GetOptions().Extensions
                if meta[options.sequence] or meta[options.dictionary]:
                    return shape(doc, message.fields_by_name["values"])
                if message.name == "YamlObject":
                    return {"type": "object"}
                if not meta[options.definition]:
                    if message.name == "YamlValue":
                        raise ValueError(f"Missing editor union for {field.full_name}")
                    return record_shape(doc, message.name, message)
                return ref(meta[options.schema], meta[options.definition])
            if field.enum_type:
                prefix = field.name.upper() + "_"
                names = [value.name.removeprefix(prefix).lower() for value in field.enum_type.values[1:]]
                return {"anyOf": [{"enum": names}, ref("model", "parameter"), {"type": "null"}]}
            types = {field.TYPE_STRING: "string", field.TYPE_DOUBLE: "number", field.TYPE_BOOL: "boolean",
                     field.TYPE_INT64: "integer", field.TYPE_UINT32: "integer"}
            return ref("model", types[field.type] + "Input")

        if field.message_type and field.message_type.GetOptions().map_entry:
            result = {"type": "object", "additionalProperties": shape(doc, field.message_type.fields[1])}
        elif field.is_repeated:
            result = {"type": "array", "items": scalar()}
        else:
            result = scalar()
        if field.GetOptions().Extensions[options.nullable]:
            return {"anyOf": [result, {"type": "null"}]}
        return result

    def record_shape(doc, name, message):
        properties, required = {}, []
        special = overrides[doc].pop(name, {})
        for field in message.fields:
            if field.name == "yaml_fields":
                continue
            attrs = field.GetOptions().Extensions
            entry = special.pop(field.name, {})
            if kind := attrs[options.plate_kind]:
                number = {"$ref": "#/definitions/number"}
                label = {"$ref": "#/definitions/name"}
                if kind == "coordinates":
                    entry.update(type="array", items=number)
                elif kind == "group":
                    entry.update(type="object", propertyNames=label, additionalProperties=number)
                else:
                    entry["allOf"] = [label if kind == "cell_type" else number]
                entry["x-native-kind"] = kind
                if kind in ("scalar", "group"):
                    entry["x-native-label"] = attrs[options.native_label]
            properties[field.name] = entry or shape(doc, field)
            if attrs[options.required_input]:
                required.append(field.name)
        if special:
            raise ValueError(f"Unused editor fields for {name}: {special}")
        record = {"type": "object", "properties": properties, "additionalProperties": False}
        if required:
            record["required"] = required
        record.update(constraints[doc].pop(name, {}))
        return record

    for source in sources:
        module = importlib.import_module(f"{PACKAGE}.{source.stem}_pb2")
        for message in module.DESCRIPTOR.message_types_by_name.values():
            meta = message.GetOptions().Extensions
            doc, name = meta[options.schema], meta[options.definition]
            if not name:
                continue
            documents[doc]["definitions"][name] = record_shape(doc, name, message)

    (output / SCHEMAS).mkdir(parents=True)
    for name, document in documents.items():
        if overrides[name] or constraints[name]:
            raise ValueError(f"Unused editor rules for {name}")
        (output / SCHEMAS / f"{name}-v1.schema.json").write_text(json.dumps(document, indent=2) + "\n")


def generate(output: Path) -> None:
    prefix = os.environ.get("PROTOBUF_PREFIX")
    protoc = Path(prefix).resolve() / "bin/protoc" if prefix else shutil.which("protoc")
    if not protoc or not Path(protoc).is_file():
        sys.exit("Set PROTOBUF_PREFIX or install protoc 37.1 on PATH")
    version = subprocess.check_output([protoc, "--version"], text=True).strip()
    if version != "libprotoc 37.1":
        sys.exit(f"Expected libprotoc 37.1, found {version}")
    include = Path(protoc).parent.parent / "include"
    schemas = sorted((ROOT / "src/proto").glob("*.proto"))
    if not schemas:
        sys.exit("No schemas in src/proto")
    for base in (CPP, PYTHON):
        (output / base / PACKAGE).mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            protoc,
            f"--proto_path={PACKAGE}=src/proto",
            f"--proto_path={include}",
            f"--cpp_out={output / CPP}",
            f"--python_out={output / PYTHON}",
            f"--pyi_out={output / PYTHON}",
            *(f"{PACKAGE}/{schema.name}" for schema in schemas),
        ],
        cwd=ROOT,
        check=True,
    )
    editor_schemas(output, schemas)
    for marker in ("__init__.py", "py.typed"):
        (output / PYTHON / PACKAGE / marker).touch()


def files(root: Path) -> set[Path]:
    return {p.relative_to(root) for p in (root / SCHEMAS).glob("*.schema.json")} | {
        path.relative_to(root)
        for base, patterns in (
            (CPP, ("*.pb.cc", "*.pb.h")),
            (PYTHON, ("*_pb2.py", "*_pb2.pyi", "__init__.py", "py.typed")),
        )
        for pattern in patterns
        for path in (root / base / PACKAGE).glob(pattern)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report drift without writing to the checkout")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        generate(temp)
        expected = files(temp)
        stale = False
        for path in sorted(expected | files(ROOT)):
            source, target = temp / path, ROOT / path
            if source.exists() and target.exists() and source.read_bytes() == target.read_bytes():
                continue
            if args.check:
                print(f"Outdated, missing or obsolete: {path}", file=sys.stderr)
                stale = True
            elif path in expected:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            else:
                target.unlink()
        if stale:
            sys.exit("Run make generate-protobuf with protoc 37.1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
