"""Check kinetic defaults and device math without compiling C++."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MATH = r"(?:sqrt|pow|exp|expm1|log|log1p|sin|cos|tan|fabs|fmin|fmax)"

# Consume comments and literals before looking for code, including scope delimiters.
TOKEN = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/|R"(?P<delimiter>\w*)\([\s\S]*?\)(?P=delimiter)"'
    r'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'|[{};]'''
    r'|\b(?P<device>PC_HOST_DEVICE|KOKKOS_(?:LAMBDA|(?:INLINE_|FORCEINLINE_)?FUNCTION))\b'
    rf'|\b(?P<math>std\s*::\s*{MATH}f?|{MATH}f)\s*\('
    r'|\b(?P<parameter>\w+(?:_per_min|_per_mM_min|_km_mM))\b'
)
# Only complete literal initializers. A numeric factor in a calculation is not a default.
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
DEFAULT = re.compile(
    rf"\s*(?:=\s*(?:(?:BioFVM::)?real\s*)?)?\{{\s*({NUMBER})[fF]?\s*\}}\s*(?=[,;)])"
    rf"|\s*=\s*(?:(?:BioFVM::)?real\s*\(\s*({NUMBER})[fF]?\s*\)|({NUMBER})[fF]?)"
    r"\s*(?=[,;)])"
)


def violations(path: Path, source):
    depth = 0
    pending_device = False
    device_depth = None
    for match in TOKEN.finditer(source):
        token = match[0]
        reason = None
        if token == "{":
            depth += 1
            if pending_device and device_depth is None:
                device_depth = depth
            pending_device = False
        elif token == "}":
            if depth == device_depth:
                device_depth = None
            depth -= 1
        elif token == ";":
            pending_device = False
        elif match["device"]:
            pending_device = True
        elif match["math"] and device_depth:
            reason = f"use precision-generic device math instead of {match['math']}"
        elif parameter := match["parameter"]:
            value = DEFAULT.match(source, match.end())
            if value and float(value[value.lastindex]) != 0:
                reason = f"move the nonzero {parameter} default into the experiment config"
        if reason:
            line = source.count("\n", 0, match.start()) + 1
            yield f"{path}:{line}: {reason}"


def main():
    issues = []
    for path in sorted((ROOT / "src/core/simulation").rglob("*")):
        if path.suffix in {".cpp", ".h", ".hpp", ".cuh", ".inl"}:
            issues.extend(violations(path.relative_to(ROOT), path.read_text()))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
