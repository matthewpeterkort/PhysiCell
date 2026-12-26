"""Check kinetic defaults and device math without compiling C++."""

import re
import sys
from pathlib import Path

if __package__:
    from .cpp_lint import LITERAL, SUFFIXES
else:
    from cpp_lint import LITERAL, SUFFIXES

ROOT = Path(__file__).resolve().parents[1]

MATH = r"(?:sqrt|pow|exp|expm1|log|log1p|sin|cos|tan|fabs|fmin|fmax)"

# Consume comments and literals before looking for code, including scope delimiters.
TOKEN = re.compile(
    LITERAL
    + r'|[{};]'
    r'|\b(?P<output>std\s*::\s*(?:cout|cerr|clog|cin|filesystem|[io]?fstream|print(?:ln)?)\b|(?:f?printf|fopen|fread|fwrite|puts|perror)\s*\()'
    r'|\b(?P<device>PC_HOST_DEVICE|KOKKOS_(?:(?:CLASS_)?LAMBDA|(?:INLINE_|FORCEINLINE_)?FUNCTION))\b'
    rf'|\b(?P<math>std\s*::\s*{MATH}f?|{MATH}f)\s*\('
    r'|\b(?P<slot>(?:(?:unsigned|signed)(?:\s+int)?|int|(?:std\s*::\s*)?u?int32_t)\s+(?:slot|daughter_slot|parent_slot|cell_slot_index))\b'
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
    device_file = "device" in path.parts or path.suffix in {".cu", ".cuh"}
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
        elif match["output"] and (device_depth or device_file):
            reason = (f"PC502 device code performs console or file I/O with {token}\n"
                      "Fix: Return a status to the host and report it in src/core/simulation/run/run.cpp.")
        elif match["slot"] and (device_depth or pending_device or device_file):
            # Snapshot projection uses bounded 32-bit row numbers after snapshot_count().
            if not path.as_posix().endswith("population/output/capture/snapshot.cpp"):
                reason = (f"PC503 {token} truncates 64-bit cell slots\n"
                          "Fix: Declare cell indices with BioFVM::cell_slot from simulation/cell/types.h.")
        elif match["math"] and device_depth:
            reason = (f"PC503 {token} does not select portable device math for both precisions\n"
                      "Fix: Use the Kokkos math overload with BioFVM::real arguments.")
        elif parameter := match["parameter"]:
            value = DEFAULT.match(source, match.end())
            if value and float(value[value.lastindex]) != 0:
                reason = (f"PC003 {parameter} has a hard-coded nonzero default\n"
                          "Fix: Set the value in the experiment config and leave the engine default zero.")
        if reason:
            line = source.count("\n", 0, match.start()) + 1
            yield f"{path}:{line}: {reason}"


def main():
    issues = []
    for path in sorted((ROOT / "src/core/simulation").rglob("*")):
        if path.suffix in SUFFIXES:
            issues.extend(violations(path.relative_to(ROOT), path.read_text()))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
