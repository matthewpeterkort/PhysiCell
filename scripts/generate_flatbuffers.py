"""Generate the committed host and Python expression bindings."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CPP = Path("src/generated/cpp/physicell_api")
PYTHON = Path("src/python/physicell_api")
SCHEMA = ROOT / "src/schema/expression.fbs"


def generate(flatc: str, dest: Path) -> None:
    version = (ROOT / "third_party/flatbuffers/VERSION").read_text().strip()
    actual = subprocess.check_output([flatc, "--version"], text=True).strip()
    if actual != f"flatc version {version}":
        raise SystemExit(f"Expected flatc {version}, got {actual}")
    for flags, directory in [(["--cpp", "--scoped-enums"], CPP), (["--python"], PYTHON.parent)]:
        subprocess.run(
            [flatc, *flags, "--gen-object-api", "-o", dest / directory, SCHEMA], check=True
        )
    package = dest / PYTHON
    (package / "__init__.py").write_text(
        '"""Generated FlatBuffers expression bindings."""\n\n'
        "from .CountedProtein import CountedProtein, CountedProteinT\n"
        "from .TranslationActivity import TranslationActivity, TranslationActivityT\n\n"
        '__all__ = ["CountedProtein", "CountedProteinT", "TranslationActivity", "TranslationActivityT"]\n'
    )
    (package / "py.typed").touch()


def outputs(base: Path) -> set[Path]:
    return {
        path.relative_to(base)
        for directory in (CPP, PYTHON)
        for path in (base / directory).glob("*")
        if path.suffix in {".h", ".py", ".typed"}
    }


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
            if args.check:
                if not target.exists() or target.read_bytes() != (dest / path).read_bytes():
                    stale.add(path)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dest / path, target)
        if stale:
            raise SystemExit("Stale FlatBuffers bindings: " + ", ".join(map(str, sorted(stale))))


if __name__ == "__main__":
    main()
