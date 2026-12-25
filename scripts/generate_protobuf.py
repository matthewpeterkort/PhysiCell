"""Regenerate the public PhysiCell messages, or verify the committed copies."""

import argparse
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
    for marker in ("__init__.py", "py.typed"):
        (output / PYTHON / PACKAGE / marker).touch()


def files(root: Path) -> set[Path]:
    return {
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
