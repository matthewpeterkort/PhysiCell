"""Check project include paths without requiring a CUDA or SYCL toolchain."""

import argparse
import os
import re
import sys
from collections import Counter, deque
from pathlib import Path

INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
PRIMITIVES = "simulation/primitives/"
BASE_HEADERS = {"simulation/precision.h", "gpu/host_device.h"}
MATH_HEADERS = {"algorithm", "array", "bit", "cmath", "cstddef", "cstdint", "limits", "type_traits", "utility"}
EXCEPTIONS = {}


def includes(root):
    files = {path.relative_to(root).as_posix(): path for path in root.rglob("*")
             if path.suffix in {".h", ".hpp", ".inl", ".cpp", ".cuh"}}
    graph = {key: {} for key in files}
    for name, path in files.items():
        for line, text in enumerate(path.read_text().splitlines(), 1):
            match = INCLUDE.match(text)
            if not match:
                continue
            quote, header = match.groups()
            local = os.path.normpath(os.path.join(os.path.dirname(name), header))
            target = local if quote == '"' and local in files else os.path.normpath(header)
            if target in files:
                graph[name][target] = line
            elif name.startswith(PRIMITIVES) and (quote == '"' or header not in MATH_HEADERS):
                raise ValueError(f"{name}:{line} unexpected primitive dependency {header}")
    return graph


def forbidden(owner, target):
    if owner.startswith(PRIMITIVES):
        if target not in BASE_HEADERS and not target.startswith(PRIMITIVES):
            return "primitives may only import primitives, precision and host/device annotations"
    if owner.startswith("simulation/cell/") and target == "simulation/cell/chemistry/profile.h":
        return "cell mechanisms cannot depend on the composed chemistry profile"
    if owner.startswith(("cell_model/chemistry/", "cell_model/expression/", "cell_model/replication/",
                         "cell_model/fate/")) and target == "cell_model/chemistry/network.h":
        return "model records cannot depend on the composed network"
    if owner.startswith(("simulation/cell/", "simulation/field/", "simulation/field.h")):
        if target.startswith(("simulation/population/", "engine/", "config/", "output/")):
            return "local mechanisms cannot depend on population state or orchestration"
    if owner.startswith(("simulation/field/", "simulation/field.h")) and target.startswith("simulation/cell/"):
        return "field code cannot own cell biology"
    if owner.startswith("cell_model/") and target.startswith(("config/", "engine/", "simulation/population/")):
        return "model declarations cannot import parsing, setup or population state"
    if owner.startswith("simulation/population/storage/") and target.startswith(("config/", "engine/setup/")):
        return "resident storage cannot import parsing or host setup"
    return None


def violations(graph, exceptions=EXCEPTIONS):
    unused = set(exceptions)
    for owner in sorted(graph):
        todo = deque([(owner, "")])
        seen = {owner}
        while todo:
            source, chain = todo.popleft()
            for target, line in graph[source].items():
                edge = source, target
                if edge in exceptions and not owner.startswith(PRIMITIVES):
                    unused.discard(edge)
                    continue
                trace = f"{chain}{source}:{line} -> "
                reason = forbidden(owner, target)
                if target == owner:
                    reason = "project include cycle"
                if source == owner and "/detail/" in target:
                    if not owner.startswith(target.rsplit("/detail/", 1)[0] + "/"):
                        reason = "private header outside its owner"
                if reason:
                    yield f"{trace}{target}: {reason}"
                elif target not in seen:
                    seen.add(target)
                    todo.append((target, trace))
    for edge in sorted(unused):
        yield f"unused boundary exception {edge}: {exceptions[edge]}"


def source_errors(graph, host, device, backend):
    actual = Counter(s for s in (*host, *device) if s.startswith("src/"))
    expected = {f"src/{key}" for key in graph if key.endswith(".cpp")}
    other = "cuda" if backend == "sycl" else "sycl"
    expected.discard(f"src/gpu/{other}/context.cpp")
    for path in sorted(expected | actual.keys()):
        if actual[path] != int(path in expected):
            yield f"{path}: listed {actual[path]} times in the active Make source lists"
        elif (path in device) != path.startswith(("src/gpu/", "src/simulation/")):
            yield f"{path}: wrong host/device compilation rule"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cuda", "sycl"])
    parser.add_argument("--host", nargs="*", default=[])
    parser.add_argument("--device", nargs="*", default=[])
    args = parser.parse_args()
    try:
        project = includes(Path(__file__).resolve().parents[1] / "src")
        problems = list(violations(project))
        if args.backend:
            problems.extend(source_errors(project, args.host, args.device, args.backend))
    except ValueError as error:
        sys.exit(str(error))
    if problems:
        sys.exit("\n".join(problems))
