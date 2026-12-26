"""Check shared phase order, resident owners, snapshot columns and legacy exceptions."""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .cpp_lint import NON_CODE, SUFFIXES, code, pairs
else:
    from cpp_lint import NON_CODE, SUFFIXES, code, pairs

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path("scripts/architecture_legacy.json")
RECORDS = {
    "simulation/population/state.h": {"resident_cell_state", "resident_seed", "resident_view", "gpu_resident_cells"},
    "simulation/population_records.h": {"resident_cell_attributes", "resident_cell"},
    "simulation/intracellular/state/resident.h": {"resident_chemistry"},
    "simulation/population/snapshot.h": {"resident_snapshot", "resident_snapshot_row", "resident_snapshot_volume"},
    "simulation/intracellular/state/owners.h": {"chemistry_state"},
}
PHASES = {
    ("population/timestep.cpp", "advance_resident_cells"): (
        "advance_plate", "advance_transport", "advance_intracellular_chemistry", "advance_phenotype", "advance_mechanics",
    ),
    ("population/transport/advance.cpp", "advance_transport"): (
        "exchange_metabolites", "update_atp", "update_biosynthesis", "update_hypoxia",
    ),
}
PUBLICATIONS = {phase for phases in PHASES.values() for phase in phases}
FIX = {
    "PC203": "Call each listed phase once in the indicated order in the named scheduler.",
    "PC401": "Group buffers in a *_storage owner. Define a resident_* type in its own simulation header and add it by value to resident_view in population/state.h. Register chemistry members in chemistry_owners.",
    "PC402": "Call the resident owner method once in the indicated lifecycle file. Move column operations into that method.",
    "PC403": "Register the column name, units and value together in src/core/io/snapshot/observations.h and test them in test_snapshot_ids.cpp.",
    "PC601": "Remove stale or added exceptions from scripts/architecture_legacy.json. Migrate the code to its owner.",
}
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\w+|::|->|==|!=|<=|>=|\S')
WRITERS = {"io/snapshot/snapshot.cpp", "io/snapshot/snapshot_cells.cpp"}


def diagnostic(path, line, rule, message):
    return f"{path}:{line}: {rule} {message}\nFix: {FIX[rule]}"


def declarations(tokens, spans, start, end):
    """Walk only top-level declarations, skipping function bodies and initializers."""
    i = start
    fields = []
    while i < end:
        word = tokens[i]
        if word == "{" and i in spans:
            if ")" in fields:
                fields.clear()
            i = spans[i] + 1
            continue
        if word == ";":
            if fields and "(" not in fields and fields[0] not in {"using", "static", "friend"}:
                prefix = []
                depth = 0
                part = []
                for token in [*fields, ","]:
                    depth += (token == "<") - (token == ">")
                    if token != "," or depth:
                        part.append(token)
                        continue
                    if "=" in part:
                        part = part[:part.index("=")]
                    if part:
                        yield i, " ".join(prefix + part)
                        if not prefix:
                            name = next((k for k, t in enumerate(part) if t in {"[", ":"}), len(part)) - 1
                            prefix = part[:name]
                    part = []
            fields.clear()
        else:
            fields.append(word)
        i += 1


def sites(path, source, groups_expected=None):
    """Yield (line, rule, scope, normalized declaration or operation)."""
    name = str(path).split("src/core/")[-1]
    if name.startswith(("population/", "intracellular/")) or name == "population_records.h":
        name = "simulation/" + name
    if name not in RECORDS and not name.startswith(("simulation/", "io/snapshot/")):
        return
    clean = NON_CODE.sub(lambda m: code(m[0]) if m[0].startswith(("/", "'", 'R"')) else m[0], source)
    matches = list(TOKEN.finditer(clean))
    t = [m[0] for m in matches]
    spans = pairs(t)
    t += [""] * 6
    stack = []
    groups = []
    # Each writer has one callback that forwards the registered name or value.
    forwarded = False
    label_sink = False
    callback = {"io/snapshot/snapshot.cpp": ("add", "name"), "io/snapshot/snapshot_cells.cpp": ("value", "read")}
    inventory = re.search(r"using\s+chemistry_owners\s*=\s*state_members\s*<([^;]+)>", code(source))
    registered = set(re.findall(r"&\s*chemistry_state\s*::\s*(\w+)", inventory[1])) if inventory else set()

    def site(i, rule, key, owner=None):
        line = source.count("\n", 0, matches[i].start()) + 1
        scope = owner or next((f for f in reversed(stack) if f), "global")
        return line, rule, f"{name} {scope}", key

    for (file, function), phases in PHASES.items():
        if name != "simulation/" + file:
            continue
        for pos, token in enumerate(t):
            if token != function or t[pos + 1] != "(":
                continue
            start = spans.get(pos + 1, pos) + 1
            if start not in spans or t[start] != "{":
                continue
            calls = [t[j] for j in range(start, spans[start]) if t[j] in phases and t[j + 1] == "("]
            if tuple(calls) != phases:
                yield site(pos, "PC203", f"expected {', '.join(phases)}, found {', '.join(calls) or 'none'}", function)

    for i, match in enumerate(matches):
        word = match[0]
        if word in PUBLICATIONS and t[i + 1] == "(" and t[i - 1] != "void":
            for (file, fn), phases in PHASES.items():
                if word in phases and (name != "simulation/" + file or fn not in stack):
                    yield site(i, "PC203", f"call {word} only in {file} {fn}")
        if word in {"struct", "class"} and t[i + 1] in RECORDS.get(name, ()):
            record = t[i + 1]
            j = i + 2
            while t[j] not in {"", ";", "{"}:
                j += 1
            for pos, field in declarations(t, spans, j + 1, spans.get(j, j)):
                # A host scheduling flag has no per-cell storage or lifecycle.
                if record == "gpu_resident_cells" and re.fullmatch(r"bool \w+", field):
                    continue
                if record == "chemistry_state" and re.fullmatch(r"resident_\w+ \w+", field) and field.split()[-1] in registered:
                    continue
                if record == "resident_chemistry" and field == "chemistry_state persistent":
                    continue
                yield site(pos, "PC401", field, "BioFVM::" + record)
        if word == "{":
            j = i - 1
            while t[j] in {"const", "noexcept", "override"}:
                j -= 1
            fn = t[spans[j] - 1] if t[j] == ")" and j in spans else ""
            stack.append("" if fn in {"if", "for", "while", "switch", "]", "KOKKOS_LAMBDA"} else fn)
        elif word == "}" and stack:
            stack.pop()

        if name == "simulation/population/storage/column_setup.h" and word == "allocate" and t[i + 1] == "<":
            start = i
            while start and t[start - 1] not in {";", "}"}:
                start -= 1
            target = t[start:i]
            if "=" in target:
                target = target[:target.index("=")]
                if ")" in target:
                    target = target[len(target) - target[::-1].index(")"):]
            else:
                target = []
            end = i
            while t[end] not in {"", ";", "("}:
                end += 1
            yield site(i, "PC401", " ".join(target + t[i:spans.get(end, end) + 1]))

        if name.startswith("simulation/"):
            if (t[i - 2] == "persistent" and t[i - 1] in {".", "->"}
                    and t[i + 1] in {".", "->"} and ("/lifecycle/" in name or "/output/" in name
                    or name.endswith(("/cycle/type_change.h", "/storage/column_setup.h", "/state/resident.h")))
                    and t[i + 2] not in {"seed", "retain_genome", "divide", "relocate", "change_type",
                                         "allocate", "checkpoint", "capture", "check_format"}):
                yield site(i, "PC402", f"direct {word} storage access via {t[i + 2]}")
            # Existing per-slot writes may disappear during migration. New ones
            # belong in the owner, even if they copy an existing column.
            lifecycle = name.endswith(("/cycle/type_change.h", "/division/daughter.h", "/removal/relocate.h",
                                       "/seeding/initialize.cpp", "/storage/columns.h"))
            chemistry = name == "simulation/intracellular/state/resident.h" and any(
                fn in {"seed", "divide", "relocate", "retain_genome"} for fn in stack
            )
            if (lifecycle or chemistry) and word == "[" and i in spans and t[i - 1].isidentifier():
                end = spans[i] + 1
                if t[end] in {"*", "/", "+", "-"}:
                    end += 1
                if t[end] == "=" and (chemistry or t[i - 2] in {".", "->"}):
                    start = i - 1
                    while t[start - 1] in {".", "->"}:
                        start -= 2
                    while t[end] not in {";", ""}:
                        end += 1
                    yield site(i, "PC402", " ".join(t[start:end]))
            shared = name == "simulation/intracellular/state/resident.h" or name.startswith(("simulation/population/output/", "simulation/population/lifecycle/"))
            if shared and t[i + 1] == "(" and (word == "download_bytes" or (word == "column" and t[i - 1] in {".", "->"})):
                yield site(i, "PC402", " ".join(t[i:spans.get(i + 1, i + 1) + 1]))
        elif name != "io/snapshot/observations.h":
            if word == "labels" and t[i + 1] == "." and t[i + 2] in {"push_back", "emplace_back", "insert"}:
                if label_sink or name != "io/snapshot/snapshot.cpp" or "Snapshot_Observations" not in t:
                    yield site(i, "PC403", "label added directly to the output list")
                label_sink = True
            if word in {"observation_plan", "observation_group"} and t[i - 1] != "<":
                yield site(i, "PC403", f"separate definition of {word}")
            if (word in {"add", "value"} or (name in WRITERS and word in {"label", "emit"})) and t[i + 1] == "(":
                args = t[i + 2:spans.get(i + 1, i + 1)]
                if word == "value" and not args and t[i - 1] in {".", "->"}:
                    continue  # std::optional::value()
                if (not forwarded and args and callback.get(name) == (word, args[0])
                        and args[1:2] == ["("] and "Snapshot_Observations" in t):
                    forwarded = True
                    continue
                yield site(i, "PC403", word + "(" + " ".join(args) + ")")
            if word == "observations" and t[i + 1:i + 6] == [".", "visit", "<", "observation_group", "::"]:
                groups.append(t[i + 6])
    if name in WRITERS and (groups_expected is not None or "Snapshot_Observations" in t):
        if groups != (groups_expected if groups_expected is not None else observation_groups(ROOT)):
            pos = t.index("Snapshot_Observations") if "Snapshot_Observations" in t else 0
            if not matches:
                yield 1, "PC403", name, "missing observation groups"
            else:
                yield site(pos, "PC403", "missing, repeated or reordered observation group")


def observation_groups(root):
    source = code((root / "src/core/io/snapshot/observations.h").read_text())
    enum = re.search(r"enum\s+class\s+observation_group\s*\{([^}]+)\}", source)
    return [name.strip() for name in enum[1].split(",") if name.strip() not in {"", "count"}] if enum else []


def ledger(data):
    return Counter((rule, scope, key) for rule, scopes in data.items()
                   for scope, keys in scopes.items() for key in keys)


def baseline_errors(data, remaining, previous, source=None):
    entries = ledger(data)
    # Match serialized entries in order, including identical keys in different scopes.
    source = source if source is not None else json.dumps(data, indent=2)
    lines = {}
    offset = 0
    for rule, scopes in data.items():
        for scope, keys in scopes.items():
            for key in keys:
                literal = json.dumps(key)
                start = source.find(literal, offset)
                lines[rule, scope, key] = source.count("\n", 0, start) + 1
                offset = start + len(literal)
    for rule, scope, key in sorted(entries):
        entry = rule, scope, key
        line = lines[entry]
        if rule not in {"PC401", "PC402", "PC403"} or not scope or "*" in scope or key in {"*", ""}:
            reason = "wildcard or invalid"
        elif entries[entry] > previous[entry]:
            reason = "new or expanded"
        elif remaining[entry]:
            reason = "unused"
        else:
            continue
        yield diagnostic(BASELINE, line, "PC601", f"{reason} {rule} exception for {scope}: {key}")


def previous_ledger(data):
    # CI checks out full history. Compare the entire PR, including committed changes.
    base = os.getenv("GITHUB_BASE_REF")
    revision = "origin/" + base if base else "HEAD"
    result = subprocess.run(["git", "show", f"{revision}:{BASELINE}"], cwd=ROOT, capture_output=True, text=True)
    if result.returncode == 0:
        return ledger(json.loads(result.stdout))
    # Bootstrap the migration from actual source when the base predates the ledger.
    previous = Counter()
    for name in sorted({scope.split()[0] for _, scope, _ in ledger(data) if scope.strip()}):
        source = subprocess.run(["git", "show", f"{revision}:src/core/{name}"], cwd=ROOT, capture_output=True, text=True)
        for _, rule, scope, key in sites(name, source.stdout):
            previous[rule, scope, key] += 1
    return previous


def check_wiring(root, owners=()):
    """Every inventory member must participate in the live scheduler, including restart."""
    path = Path("src/core/simulation")
    inventory_file = root / path / "intracellular/state/owners.h"
    inventory = inventory_file.read_text() if inventory_file.exists() else ""
    calls = {
        "intracellular/state/resident.h": ("seed", "divide", "relocate", "checkpoint"),
        "population/phenotype/cycle/type_change.h": ("change_type",),
        "population/output/restart/checkpoint.cpp": ("check_format",),
        "population/output/capture/snapshot.cpp": ("capture",),
        "population/storage/column_setup.h": ("allocate",),
    }
    for member in re.findall(r"&\s*chemistry_state\s*::\s*(\w+)", code(inventory)):
        yield from delegations(root, member, calls, persistent=True)
    setup = root / path / "population/storage/column_setup.h"
    source = code(setup.read_text()) if setup.exists() else ""
    for member in owners:
        # Parameter-only bindings have no mutable rows to seed or transfer.
        if re.search(rf"static_assert\s*\(\s*ParameterBinding\s*<\s*{member}_binding\b", source):
            yield from delegations(root, member, {"population/storage/column_setup.h": ("bind",)})
            continue
        yield from delegations(root, member, {
            "population/storage/column_setup.h": ("allocate",),
            "population/storage/columns.h": ("seed",),
            "population/lifecycle/seeding/initialize.cpp": ("seed",),
            "population/lifecycle/division/daughter.h": ("divide|inherit",),
            "population/lifecycle/removal/relocate.h": ("relocate",),
            "population/phenotype/cycle/type_change.h": ("change_type",),
            "population/output/restart/checkpoint.cpp": ("checkpoint",),
            "population/output/capture/snapshot.cpp": ("capture",),
        })


def delegations(root, member, calls, persistent=False):
    prefix = r"\bpersistent\s*\.\s*" if persistent else r"(?:\.|->)\s*"
    for name, operations in calls.items():
        path = Path("src/core/simulation") / name
        source = code((root / path).read_text()) if (root / path).exists() else ""
        # Initial and inserted rows already share resident_seed_columns.
        expected = 0 if name.endswith("/seeding/initialize.cpp") else 1
        for operation in operations:
            target = rf"{prefix}{member}\s*"
            pattern = rf"{target}\.\s*(?:{operation})\s*\("
            if operation in {"allocate", "bind"}:
                binding = rf"{target}=\s*{member}_binding\s*(?:<[^;]*?>)?\s*::\s*bind\s*\("
                pattern = binding if operation == "bind" else rf"{pattern}|{binding}"
            matches = list(re.finditer(pattern, source))
            if len(matches) != expected:
                line = source.count("\n", 0, matches[-1].start()) + 1 if matches else 1
                label = " or ".join(f"{member}.{op}" for op in operation.split("|"))
                if operation == "allocate":
                    label += f" or {member}_binding::bind"
                yield diagnostic(path, line, "PC402", f"expected {expected} calls to {label}, found {len(matches)}")


def violations(path, source, remaining=None, owners=None, groups=None):
    if remaining is None:
        remaining = ledger(json.loads((ROOT / BASELINE).read_text()))
    for line, rule, scope, key in sites(path, source, groups):
        if remaining[rule, scope, key]:
            remaining[rule, scope, key] -= 1
            continue
        if (owners is not None and scope.endswith(" BioFVM::resident_view")
                and re.fullmatch(r"resident_\w+ \w+", key)):
            owners.append((line, *key.split()))
            continue
        if owners is not None and scope.endswith(" BioFVM::gpu_resident_cells"):
            storage = re.fullmatch(r"(\w+_storage)(?: < >)? (\w+)", key)
            if storage:
                owners.append((line, *storage.groups()))
                continue
        # A captured owner may supply one typed output record under the same name.
        if (owners is not None and scope.endswith(" BioFVM::resident_snapshot")
                and any(key == f"{kind}_snapshot {member}" for _, kind, member in owners)):
            continue
        reason = {"PC401": "shared storage added outside an owner", "PC402": "shared code handles a column directly",
                  "PC403": "snapshot column written outside observations.h", "PC203": "phase order violation"}[rule]
        yield diagnostic(path, line, rule, f"{reason} in {scope}: {key}")


def owner_headers(root, owners):
    """Check both directions so removing the view member cannot hide a new owner."""
    simulation = root / "src/core/simulation"
    view = simulation / "population/state.h"
    chemistry = simulation / "intracellular/state/owners.h"
    declared = code(view.read_text())
    if chemistry.exists():
        declared += "\n" + code(chemistry.read_text())
    definitions = set()
    for path in simulation.rglob("*"):
        if path == view or path.suffix not in SUFFIXES - {".cpp", ".cc", ".cu", ".cxx"}:
            continue
        source = code(path.read_text())
        for match in re.finditer(r"\b(?:struct|class)\s+(resident_\w+|\w+_storage)\s*(?:final\s*)?[:{]", source):
            kind = match[1]
            definitions.add(kind)
            if not kind.startswith("resident_") or "state" not in path.relative_to(simulation).parts or kind.endswith("_snapshot"):
                continue
            if not re.search(rf"\b{kind}\s+\w+\s*[{{;=]", declared):
                line = source.count("\n", 0, match.start()) + 1
                yield diagnostic(path.relative_to(root), line, "PC401", f"{kind} has no resident member")
    members = {member for _, kind, member in owners if kind.startswith("resident_")}
    members.update(re.findall(r"&\s*chemistry_state\s*::\s*(\w+)", declared))
    for line, kind, member in owners:
        if kind.endswith("_storage") and member not in members:
            yield diagnostic(view.relative_to(root), line, "PC401", f"{kind} needs a matching resident member {member}")
        if kind not in definitions:
            yield diagnostic(view.relative_to(root), line, "PC401", f"{member} needs a separate header defining {kind}")


def main():
    issues = []
    try:
        source = (ROOT / BASELINE).read_text()
        data = json.loads(source)
        if not (isinstance(data, dict) and all(
            isinstance(scopes, dict) and all(isinstance(keys, list) and all(isinstance(k, str) for k in keys)
                                             for keys in scopes.values()) for scopes in data.values()
        )):
            raise ValueError("expected rule, scope and operation lists")
    except (OSError, ValueError) as error:
        sys.exit(diagnostic(BASELINE, getattr(error, "lineno", 1), "PC601", str(error)))
    remaining = ledger(data)
    owners = []
    groups = observation_groups(ROOT)
    state = ROOT / "src/core/simulation/population/state.h"
    # Discover the owners before checking the corresponding snapshot records.
    paths = sorted((ROOT / "src/core").rglob("*"))
    paths.remove(state)
    for path in [state, *paths]:
        if path.suffix in SUFFIXES:
            issues.extend(violations(path.relative_to(ROOT), path.read_text(), remaining, owners, groups))
    issues.extend(owner_headers(ROOT, owners))
    issues.extend(check_wiring(ROOT, [member for _, kind, member in owners if kind.startswith("resident_")]))
    issues.extend(baseline_errors(data, remaining, previous_ledger(data), source))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
