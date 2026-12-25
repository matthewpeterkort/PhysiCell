"""Check native input reads, kinetic defaults and device math without compiling C++."""

import re
import sys
from pathlib import Path

from scripts.generate_flatbuffers import ROOT, read_contract


def model_records():
    tables, _, _ = read_contract()
    return ((name, table.fields) for name, table in tables.items())


MATH = r"(?:sqrt|pow|exp|expm1|log|log1p|sin|cos|tan|fabs|fmin|fmax)"

# Consume comments and literals before looking for code, including scope delimiters.
TOKEN = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/|R"(?P<delimiter>\w*)\([\s\S]*?\)(?P=delimiter)"'
    r'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'|[{};]'''
    r'|\b(?P<node>\w+)\s*\.\s*(?:check_keys\s*\(\s*physicell_api::(?P<record>\w+)::Traits::field_names'
    r'|(?:get|require)\s*\(\s*"(?P<key>\w+)")'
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


def violations(path: Path, source, records):
    scopes = [{}]
    pending_device = False
    device_depth = None
    for match in TOKEN.finditer(source):
        token = match[0]
        reason = None
        if token == "{":
            scopes.append({})
            if pending_device and device_depth is None:
                device_depth = len(scopes)
            pending_device = False
        elif token == "}":
            if len(scopes) == device_depth:
                device_depth = None
            if len(scopes) > 1:
                scopes.pop()
        elif token == ";":
            pending_device = False
        elif match["device"]:
            pending_device = True
        elif match["math"] and device_depth:
            reason = f"use precision-generic device math instead of {match['math']}"
        elif record := match["record"]:
            scopes[-1][match["node"]] = record
            if record not in records:
                reason = f"unknown physicell_api::{record}"
        elif key := match["key"]:
            # Only associate reads on the same receiver in the same lexical block.
            record = scopes[-1].get(match["node"])
            if record in records and key not in records[record]:
                reason = f"{key} is not a field of {record}"
        elif parameter := match["parameter"]:
            value = DEFAULT.match(source, match.end())
            if value and float(value[value.lastindex]) != 0:
                reason = f"move the nonzero {parameter} default into the experiment config"
        if reason:
            line = source.count("\n", 0, match.start()) + 1
            yield f"{path}:{line}: {reason}"


def main():
    records = dict(model_records())
    issues = []
    for path in sorted((ROOT / "src/core/simulation").rglob("*")):
        if path.suffix in {".cpp", ".h", ".hpp", ".cuh", ".inl"}:
            issues.extend(violations(path.relative_to(ROOT), path.read_text(), records))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
