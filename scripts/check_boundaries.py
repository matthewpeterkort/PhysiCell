"""Check project include paths without requiring a CUDA or SYCL toolchain."""

import argparse
import os
import re
import sys
from collections import Counter, deque
from pathlib import Path

if __package__:
    from .cpp_lint import SUFFIXES, code
    from .generate_flatbuffers import SCHEMAS
else:
    from cpp_lint import SUFFIXES, code
    from generate_flatbuffers import SCHEMAS

CONFIG_TYPE = re.compile(r"\b(?:(?:physicell_api|flatbuffers)\s*::|yaml_\w+_t\b)")
CONFIG_FIX = "Fix: Decode in src/core/io/input/ and pass packed indices or scalar values to device code."
INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
PRIMITIVES = "simulation/primitives/"
BASE_HEADERS = {"simulation/precision.h", "gpu/host_device.h"}
MATH_HEADERS = {"algorithm", "array", "bit", "cmath", "cstddef", "cstdint", "limits", "type_traits", "utility"}
EXCEPTIONS = {}
HEADER_LIMITS = {"simulation/population/state.h": 31}
CELL_MECHANISMS = ("simulation/cell/", "simulation/intracellular/device/", "simulation/mechanics/contact/",
                   "simulation/mechanics/motion/", "simulation/mechanics/plate/", "simulation/mechanics/voronoi/")
FIELD_MECHANISMS = ("simulation/field/device/", "simulation/field/device.h")
POPULATION = ("simulation/population/", "simulation/intracellular/population/", "simulation/intracellular/state/",
              "simulation/mechanics/population/")
HOST_INPUT = ("io/input/", "simulation/cell/input/", "simulation/field/input/", "simulation/population/input/",
              "simulation/intracellular/input/", "simulation/mechanics/input/", "simulation/run/input/")
HOST_SETUP = ("simulation/run/", "simulation/population/setup/", "simulation/intracellular/setup/", "simulation/field/setup/",
              "simulation/cell/metabolism/setup/", "simulation/cell/rules/setup/")
MODEL = ("simulation/cell/model/", "simulation/intracellular/model/")
DEVICE_SOURCES = ("gpu/", "simulation/field/device/", "simulation/spatial/",
                  "simulation/population/", "simulation/intracellular/population/", "simulation/mechanics/population/")


def resolve_header(name, header, quote, files, root):
    local = os.path.normpath(os.path.join(os.path.dirname(name), header))
    if quote == '"' and local in files:
        return local
    # Resolve against the including directory, core include path and repository root.
    repo = root.parent.parent
    for base in (root / os.path.dirname(name), root, repo):
        path = Path(os.path.normpath(base / header))
        for directory in (root, root.parent / "generated/cpp", repo / "third_party/flatbuffers/include"):
            if path.is_relative_to(directory):
                target = path.relative_to(directory).as_posix()
                if directory != root or target in files:
                    return target
    return os.path.normpath(header)


def includes(root):
    files = {path.relative_to(root).as_posix(): path for path in root.rglob("*")
             if path.suffix in SUFFIXES}
    graph = {key: {} for key in files}
    for name, path in files.items():
        source = path.read_text()
        clean_source = code(source)
        for use in CONFIG_TYPE.finditer(clean_source):
            namespace = use[0].split("::")[0].strip()
            target = "yaml.h" if namespace.startswith("yaml_") else namespace + "/<type>"
            graph[name].setdefault(target, source.count("\n", 0, use.start()) + 1)
            graph.setdefault(target, {})
        for line, (text, clean) in enumerate(zip(source.splitlines(), clean_source.splitlines()), 1):
            match = INCLUDE.match(text) if clean.lstrip().startswith("#") else None
            if not match:
                continue
            quote, header = match.groups()
            target = resolve_header(name, header, quote, files, root)
            if target == "yaml.h" or target.startswith(("physicell_api/", "flatbuffers/")):
                graph[name].setdefault(target, line)
                graph.setdefault(target, {})
            elif target in files:
                graph[name][target] = line
            elif name.startswith(PRIMITIVES) and (quote == '"' or header not in MATH_HEADERS):
                raise ValueError(f"{name}:{line} unexpected primitive dependency {header}")
    return graph


def schema_errors(directory, schemas):
    """The generator globs top-level schemas. Require a path from the public root, too."""
    reached = set()
    pending = [directory / "model.fbs"]
    while pending:
        path = pending.pop()
        if path in reached or not path.is_file():
            continue
        reached.add(path)
        for header in re.findall(r'^\s*include\s+"([^"]+)"', path.read_text(), re.MULTILINE):
            pending.append(path.parent / header)
    for path in sorted(set(directory.rglob("*.fbs")) - reached.intersection(schemas)):
        yield (f"{path}:1: PC701 schema outside generation or model.fbs include graph\n"
               "Fix: Put the .fbs directly in src/schema/, include it from model.fbs or a reachable schema, "
               "and run make flatbuffers (scripts/generate_flatbuffers.py).")


def forbidden(owner, target):
    if target == "yaml.h" and not owner.startswith("io/input/"):
        return "libyaml belongs only in the input loader"
    if target.startswith(("physicell_api/", "flatbuffers/")) and not owner.startswith(HOST_INPUT + HOST_SETUP):
        return "FlatBuffers configuration is host-only"
    cell_mechanism = owner.startswith(CELL_MECHANISMS) and not owner.startswith(HOST_SETUP + HOST_INPUT + MODEL)
    if owner.startswith(PRIMITIVES):
        if target not in BASE_HEADERS and not target.startswith(PRIMITIVES):
            return "primitives may only import primitives, precision and host/device annotations"
    if cell_mechanism and target == "simulation/intracellular/device/profile.h":
        return "cell mechanisms cannot depend on the composed chemistry profile"
    if owner.startswith(("simulation/intracellular/model/", "simulation/cell/model/expression/",
                         "simulation/cell/model/replication/", "simulation/cell/model/fate/")) and target == "simulation/intracellular/model/network.h":
        return "model records cannot depend on the composed network"
    if cell_mechanism or owner.startswith(FIELD_MECHANISMS):
        if target.startswith(POPULATION + HOST_INPUT + HOST_SETUP + ("io/",)):
            return "local mechanisms cannot depend on population state or orchestration"
    if owner.startswith(FIELD_MECHANISMS) and target.startswith(CELL_MECHANISMS) and not target.startswith(MODEL):
        return "field code cannot own cell biology"
    if owner.startswith(MODEL) and target.startswith(HOST_INPUT + HOST_SETUP + POPULATION):
        return "model declarations cannot import parsing, setup or population state"
    if owner.startswith(("simulation/population/storage/", "simulation/intracellular/state/")) and target.startswith(HOST_INPUT + HOST_SETUP):
        return "resident storage cannot import parsing or host setup"
    return None


def violations(graph, exceptions=EXCEPTIONS):
    unused = set(exceptions)
    for owner in sorted(graph):
        limit = HEADER_LIMITS.get(owner, 20)
        if owner.endswith((".h", ".hpp", ".cuh", ".hh", ".hxx", ".inl", ".ipp")) and len(graph[owner]) > limit:
            yield f"{owner}: {len(graph[owner])} direct project includes (limit {limit})"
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
                if owner.startswith("io/checkpoint/") and target.startswith("simulation/"):
                    yield (f"src/core/{source}:{line}: PC402 checkpoint archive depends on simulation state ({trace}{target})\n"
                           "Fix: Delegate serialization to the state owner from population/output/restart/.")
                    continue
                reason = forbidden(owner, target)
                if target == owner:
                    reason = "project include cycle"
                if source == owner and "/detail/" in target:
                    if not owner.startswith(target.rsplit("/detail/", 1)[0] + "/"):
                        reason = "private header outside its owner"
                if reason:
                    if target == "yaml.h" or target.startswith(("physicell_api/", "flatbuffers/")):
                        yield f"src/core/{source}:{line}: PC501 {reason} ({trace}{target})\n{CONFIG_FIX}"
                    else:
                        yield f"{trace}{target}: {reason}"
                elif target not in seen:
                    seen.add(target)
                    todo.append((target, trace))
    for edge in sorted(unused):
        yield f"unused boundary exception {edge}: {exceptions[edge]}"


def source_errors(graph, host, device, backend):
    actual = Counter(s for s in (*host, *device) if s.startswith("src/core/"))
    expected = {f"src/core/{key}" for key in graph if key.endswith(".cpp")}
    other = "cuda" if backend == "sycl" else "sycl"
    expected.discard(f"src/core/gpu/{other}/context.cpp")
    for path in sorted(expected | actual.keys()):
        if actual[path] != int(path in expected):
            reason = f"listed {actual[path]} times for {backend}, expected {int(path in expected)}"
        elif (path in device) != is_device_source(path.removeprefix("src/core/")):
            reason = "wrong host/device compilation rule"
        else:
            continue
        kind = "device (KOKKOS_ENGINE)" if is_device_source(path.removeprefix("src/core/")) else "host (APP/FIELD)"
        yield (f"{path}:1: PC702 {reason}\n"
               f"Fix: Correct the {kind} source lists in make/engine.mk and rerun make check-includes BACKEND={backend}.")


def is_device_source(path):
    return path.startswith(DEVICE_SOURCES) and not path.startswith(HOST_SETUP + HOST_INPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cuda", "sycl"])
    parser.add_argument("--host", nargs="*", default=[])
    parser.add_argument("--device", nargs="*", default=[])
    args = parser.parse_args()
    try:
        project = includes(Path(__file__).resolve().parents[1] / "src/core")
        problems = list(violations(project))
        problems.extend(schema_errors(Path(__file__).resolve().parents[1] / "src/schema", SCHEMAS))
        if args.backend:
            problems.extend(source_errors(project, args.host, args.device, args.backend))
    except ValueError as error:
        sys.exit(str(error))
    if problems:
        sys.exit("\n".join(problems))
