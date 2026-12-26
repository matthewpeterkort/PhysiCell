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


# Internal simulation roles. Unclassified headers still participate in traversal.
ROLE_DEPENDENCIES = {
    "input": {"input", "model"},
    "model": {"model"},
    "setup": {"setup", "model"},
    "storage": {"storage", "state", "device"},
    "device": {"device"},
    "state": {"state"},
}

# Portable records still located under device/. Keep traversing their includes.
LEGACY_VALUES = {
    "simulation/field/device/mesh/fiber.h",
    "simulation/field/device/mesh/spacing.h",
    "simulation/field/device/mesh/wet_column.h",
    "simulation/field/device/chemistry/buffer_parameters.h",
    "simulation/intracellular/device/index.h",
    "simulation/intracellular/device/profile.h",
    "simulation/intracellular/device/reaction.h",
    "simulation/intracellular/device/reaction_inputs.h",
    "simulation/intracellular/device/regulation.h",
    "simulation/intracellular/device/species_binding.h",
}
LEGACY_ROLE_EDGES = {
    ("simulation/population/input/initial_tissue.cpp", "simulation/population/setup/initial_tissue.h"),
    ("simulation/run/input/settings.cpp", "simulation/population/setup/host_random.h"),
    ("simulation/cell/input/metabolism/read.cpp", "simulation/cell/metabolism/setup/producers.h"),
    ("simulation/cell/input/rules/load.cpp", "simulation/cell/metabolism/setup/producers.h"),
    ("simulation/population/setup/initial_snapshot.cpp", "simulation/intracellular/state/chromatin.h"),
}


def role(path):
    if path.startswith("simulation/"):
        return next((part for part in reversed(path.split("/")[1:-1]) if part in ROLE_DEPENDENCIES), None)
    return None


def layer(path, *names):
    return path.startswith("simulation/") and bool(set(path.split("/")[1:-1]).intersection(names))


def host_only(path):
    return path.startswith(("io/input/", "simulation/run/")) or layer(path, "input", "setup")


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
                graph[name].setdefault(target, line)
            elif name.startswith(PRIMITIVES) and (quote == '"' or header not in MATH_HEADERS):
                raise ValueError(f"src/core/{name}:{line}: PC501 unexpected primitive dependency {header}\n"
                                 "Fix: Pass scalar inputs and use only primitive or standard math headers.")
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
        yield (f"{path}:1: PC701 schema is missing from generation or is never included by model.fbs\n"
               "Fix: Put the .fbs directly in src/schema/, include it from model.fbs or a reachable schema, "
               "and run make flatbuffers (scripts/generate_flatbuffers.py).")


def forbidden(owner, target):
    if target == "yaml.h" and not owner.startswith("io/input/"):
        return "libyaml belongs only in the input loader"
    if target.startswith(("physicell_api/", "flatbuffers/")) and not host_only(owner):
        return "FlatBuffers configuration is host-only"
    cell_mechanism = owner.startswith(CELL_MECHANISMS) and not host_only(owner) and not layer(owner, "model")
    if owner.startswith(PRIMITIVES):
        if target not in BASE_HEADERS and not target.startswith(PRIMITIVES):
            return "primitives may only import primitives, precision and host/device annotations"
    if cell_mechanism or owner.startswith(FIELD_MECHANISMS) or layer(owner, "device"):
        if host_only(target) or target.startswith("io/") or layer(target, "population", "state"):
            return "local mechanisms cannot depend on population state or orchestration"
    if owner.startswith(FIELD_MECHANISMS) and target.startswith(CELL_MECHANISMS) and not layer(target, "model"):
        return "field code cannot own cell biology"
    if layer(owner, "model") and (host_only(target) or layer(target, "population") or (not owner.endswith(".cpp") and layer(target, "device"))):
        return "model declarations cannot import parsing, setup, population or device code"
    if layer(owner, "storage", "state") and host_only(target):
        return "resident storage cannot import parsing or host setup"
    origin, dependency = role(owner), role(target)
    if origin and dependency and dependency not in ROLE_DEPENDENCIES[origin]:
        if target not in LEGACY_VALUES and (owner, target) not in LEGACY_ROLE_EDGES:
            return f"{origin}/ cannot depend on {dependency}/"
    return None


def violations(graph, exceptions=EXCEPTIONS):
    unused = set(exceptions)
    for owner in sorted(graph):
        limit = HEADER_LIMITS.get(owner, 20)
        # Population composition includes one header per resident or storage owner.
        dependencies = [line for header, line in graph[owner].items()
                        if owner != "simulation/population/state.h" or not layer(header, "state", "storage")]
        if owner.endswith((".h", ".hpp", ".cuh", ".hh", ".hxx", ".inl", ".ipp")) and len(dependencies) > limit:
            line = sorted(dependencies)[limit]
            yield (f"src/core/{owner}:{line}: PC501 {len(dependencies)} direct project includes (limit {limit})\n"
                   "Fix: Move implementation includes to a .cpp file or split the header.")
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
                    parent = target.rsplit("/detail/", 1)[0]
                    if not owner.startswith(parent + "/"):
                        yield (f"src/core/{source}:{line}: PC501 private header outside its owner ({trace}{target})\n"
                               f"Fix: Include a public header from {parent}/ and keep detail/ private to that subtree.")
                        continue
                if reason:
                    if target == "yaml.h" or target.startswith(("physicell_api/", "flatbuffers/")):
                        yield f"src/core/{source}:{line}: PC501 {reason} ({trace}{target})\n{CONFIG_FIX}"
                    else:
                        yield (f"src/core/{source}:{line}: PC501 {reason} ({trace}{target})\n"
                               f"Fix: Remove the dependency on {target} from {source} and pass the needed values to {owner}.")
                elif target not in seen:
                    seen.add(target)
                    todo.append((target, trace))
    for edge in sorted(unused):
        yield f"scripts/check_boundaries.py:1: PC501 unused boundary exception {edge}\nFix: Delete this entry from EXCEPTIONS."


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
    return (path.startswith(("gpu/", "simulation/spatial/")) or layer(path, "device", "population")) and not host_only(path)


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
