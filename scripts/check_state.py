"""Check shared phase order, resident owners, snapshot columns and legacy exceptions."""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from functools import cache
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
CHEMISTRY_CALLS = {
    "intracellular/state/resident.h": ("seed", "divide", "relocate", "retain_genome", "checkpoint"),
    "population/phenotype/cycle/type_change.h": ("change_type",),
    "population/output/restart/checkpoint.cpp": ("check_format",),
    "population/output/capture/snapshot.cpp": ("capture",),
    "population/storage/column_setup.h": ("bind",),
}
CHEMISTRY_SITES = {operation: "simulation/" + path
                   for path, operations in CHEMISTRY_CALLS.items() for operation in operations}


# Additional operations belong to a specific coordinator method. Raw rows and
# calls through unrelated owners remain forbidden in shared phases.
CHEMISTRY_OPERATIONS = {
    ("reaction_tables", "type_profiles"): "profiles",
    ("reaction_tables", "species_at"): "pool",
    ("pools", "internal"): "internal",
    ("mitosis", "target"): "round_parameters",
    ("mitosis", "enter"): "enter_phase",
    ("replication", "enter"): "enter_phase",
    ("checkpoints", "reset"): "reset_checkpoint",
    ("replication", "stop"): "stop_cycle",
    ("checkpoints", "stop"): "stop_cycle",
    ("replication_forks", "renew"): "divide",
    ("replication_forks", "unload"): "divide",
    ("replication_forks", "reverse_partition"): "divide",
    ("replication", "checkpoint_error"): "checkpoint",
    ("removal_ledger", "inventory"): "record_removal",
}


def chemistry_operation(name, function, member, operation):
    if operation in {"enabled", "columns"}:
        return function in {"round_parameters", "reset_checkpoint", "record_membrane_loss",
                            "capture_cargo", "prepare_columns", "chemistry"}
    if name == "simulation/population/lifecycle/division/daughter.h":
        return (function, member, operation) == ("resident_divide_cell", "mitosis", "update_nuclei")
    if name != "simulation/intracellular/state/resident.h":
        return False
    if (member, operation) == ("removal_ledger", "cumulative"):
        return function in {"record_membrane_loss", "record_removal"}
    return CHEMISTRY_OPERATIONS.get((member, operation)) == function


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


def verified_methods(root, records, members):
    """Authorize operations by defining type and method, never by directory."""
    setup = root / "src/core/simulation/population/storage/column_setup.h"
    if not setup.exists():
        return set()
    source = code(setup.read_text())
    body = "\n".join(source[a:b] for fn, a, b in bodies(source) if fn == "prepare_columns")
    methods = set()
    for binding in re.findall(r"static_assert\s*\(\s*(?:Persistent|Column)Binding\s*<\s*(\w+_binding)\b", body):
        member = binding.removesuffix("_binding")
        kind = members.get(member)
        if (kind in records and re.search(rf"using\s+view_type\s*=\s*{kind}\s*;", records.get(binding, ""))
                and re.search(rf"\.{member}\s*=\s*{binding}\s*(?:<>)?\s*::\s*bind\s*\(", body)):
            methods.update(((binding, "bind"), (kind, "checkpoint"), (kind, "capture")))
            if re.search(r"\bview\.allocate\s*\(", records[binding]):
                methods.add((kind, "allocate"))
    for concept, kind in re.findall(r"static_assert\s*\(\s*(HostQueue|HostWorkspace)\s*<\s*(\w+_storage)\b", body):
        lifetime, end = ("population_queue", "drain") if concept == "HostQueue" else ("population_workspace", "reset")
        record = records.get(kind, "")
        if (re.search(rf"using\s+host_lifetime\s*=\s*{lifetime}\s*;", record)
                and all(re.search(rf"\b{fn}\s*\(", record) for fn in ("reserve", end))):
            methods.add((kind, end))
    return methods


def core_layout(name, function, statement, records):
    """Only single-width allocations into matching fields in the core layout builders."""
    if name == "simulation/population/setup.cpp" and function == "initialize_columns":
        target, capacity, record = r"auto \* (\w+)", r"plan \. capacity", "resident_view"
    elif name == "simulation/population/storage/profiles/setup.h" and function == "bind_profiles":
        target, capacity, record = r"p \. view \. (\w+)", r"p \. view \. capacity", "resident_view"
    elif (name, function) in {
        ("simulation/population/setup.cpp", "reserve_relationships"),
        ("simulation/mechanics/population/mechanics_setup.h", "reserve_mechanics_scratch"),
    }:
        target, capacity, record = r"p \. (\w+)", r"capacity(?: , initial \. host_columns)?", "gpu_resident_cells"
    else:
        return False
    allocation = rf"{target} = p \. columns \. allocate < ((?:unsigned )?\w+) > \( {capacity} \)"
    match = re.search(rf"(?:^|[){{] |\belse ){allocation}$", statement)
    return bool(match and re.search(rf"\b{match[2]}\s*\*\s*{match[1]}\b", records.get(record, "")))


def declaring_type(tokens, spans, brace):
    """Find the class on an inline or qualified method definition."""
    if tokens[brace - 2] in {"struct", "class"}:
        return tokens[brace - 1]
    if tokens[brace - 3] in {"struct", "class"} and tokens[brace - 1] == "final":
        return tokens[brace - 2]
    j = brace - 1
    while tokens[j] in {"const", "noexcept", "override"}:
        j -= 1
    if tokens[j] == ")" and j in spans:
        pos = spans[j] - 2
        if tokens[pos] == "::":
            return tokens[pos - 3] if tokens[pos - 2:pos] == ["<", ">"] else tokens[pos - 1]
    return ""


@cache
def repository_records():
    """Supply the live contracts for standalone source diagnostics."""
    return dict(definitions(ROOT))


def private_members(records):
    """Match live owners by their typed capture and host storage by its declared lifetime."""
    resident = re.findall(r"\b(resident_\w+)\s+(\w+)\s*[;={]", records.get("resident_view", ""))
    private = {member for kind, member in resident if re.search(r"\busing\s+snapshot_type\b", records.get(kind, ""))}
    storage = re.findall(r"\b(\w+_storage)\s*(?:<>\s*)?(\w+)\s*[;={]", records.get("gpu_resident_cells", ""))
    queues = {member for kind, member in storage
              if re.search(r"\busing\s+host_lifetime\s*=\s*population_queue\b", records.get(kind, ""))}
    return private | queues, queues


def archive_column(tokens, spans, i):
    """Archives transfer a pointer and a count. A one-index domain lookup is a read."""
    if tokens[i - 1] not in {".", "->"} or tokens[i + 1] != "(":
        return False
    if tokens[i - 2] in {"stream", "archive"}:
        return True
    end = spans.get(i + 1, i + 1)
    j = i + 2
    while j < end:
        if tokens[j] == ",":
            return True
        j = spans.get(j, j) + 1 if tokens[j] in {"(", "[", "{"} else j + 1
    return False


def bounded_transfer(tokens, spans, i):
    """Only a same-element, extent-checked span copy may perform a raw output transfer."""
    signature = "void download_span ( std :: span < T > destination , std :: span < const T > source )".split()
    call = "download_bytes ( destination . data ( ) , source . data ( ) , destination . size_bytes ( ) ) ;".split()
    guard = "if ( destination . size ( ) != source . size ( ) ) throw std :: length_error (".split()
    body = "if ( ! destination . empty ( ) )".split()
    if tokens[i:i + len(call)] != call or tokens[i - len(body):i] != body:
        return False
    close = i - len(body) - 2
    opening = spans.get(close, -1)
    start = opening - len(guard)
    return (tokens[close + 1] == ";" and tokens[start + 1:opening + 1] == guard
            and tokens[start - len(signature):start] == signature
            and spans.get(start) == i + len(call))


def sites(path, source, groups_expected=None, methods=(), records=None):
    """Yield (line, rule, scope, normalized declaration or operation)."""
    name = str(path).split("src/core/")[-1]
    if name.startswith(("population/", "intracellular/", "mechanics/")) or name == "population_records.h":
        name = "simulation/" + name
    if name not in RECORDS and not name.startswith(("simulation/", "io/snapshot/")):
        return
    clean = NON_CODE.sub(lambda m: code(m[0]) if m[0].startswith(("/", "'", 'R"')) else m[0], source)
    matches = list(TOKEN.finditer(clean))
    t = [m[0] for m in matches]
    spans = pairs(t)
    t += [""] * 6
    stack = []
    classes = []
    groups = []
    label_sink = False
    cell_writer = name == "io/snapshot/snapshot_cells.cpp"
    writer_function = "write_cell_snapshot_column" if cell_writer else "save_snapshot"
    sink = "emit" if cell_writer else "label"
    audited = name == "io/snapshot/observations/sinks.h"
    buffer = "value" if cell_writer else "add"
    buffer_type = "Row_Buffer" if cell_writer else "Label_Buffer"
    sink_type = "Row_Sink" if cell_writer else "Schema_Sink"
    inventory = re.search(r"using\s+chemistry_owners\s*=\s*state_members\s*<([^;]+)>", code(source))
    registered = set(re.findall(r"&\s*chemistry_state\s*::\s*(\w+)", inventory[1])) if inventory else set()

    shared = name == "simulation/intracellular/state/resident.h" or name.startswith(
        ("simulation/population/output/", "simulation/population/lifecycle/"))
    lifecycle = name.endswith(("/cycle/type_change.h", "/division/daughter.h", "/removal/relocate.h",
                               "/seeding/initialize.cpp", "/storage/columns.h"))
    scheduler = shared or lifecycle or name.endswith(("/timestep.cpp", "/contacts/interactions.h", "/setup.cpp"))
    if scheduler:
        private, queues = private_members(records if records is not None else repository_records())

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
            classes.append(declaring_type(t, spans, i))
            stack.append("" if fn in {"if", "for", "while", "switch", "]", "KOKKOS_LAMBDA"} else fn)
        elif word == "}" and stack:
            stack.pop()
            classes.pop()

        if name.startswith("simulation/") and word == "allocate" and t[i + 1] == "<":
            function = next(filter(None, reversed(stack)), "")
            kind = next(filter(None, reversed(classes)), "")
            if function in {"bind", "allocate"} and (kind, function) in methods:
                continue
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
            stop = spans.get(end, end) + 1
            statement = " ".join(t[start:stop])
            if not core_layout(name, function, statement, records or {}):
                yield site(i, "PC401", " ".join(target + t[i:stop]))

        if name.startswith("simulation/"):
            if t[i - 2] == "persistent" and t[i - 1] in {".", "->"} and t[i + 1] in {".", "->"}:
                operation = t[i + 2]
                if operation in CHEMISTRY_SITES:
                    if name != CHEMISTRY_SITES[operation]:
                        yield site(i, "PC402", f"misplaced {word}.{operation}")
                elif t[i + 3] == "(" and chemistry_operation(name, next(filter(None, reversed(stack)), ""), word, operation):
                    pass
                elif ("/lifecycle/" in name or "/output/" in name
                      or name.endswith(("/cycle/type_change.h", "/storage/column_setup.h", "/state/resident.h"))):
                    yield site(i, "PC402", f"direct {word} storage access via {operation}")
            # Existing per-slot writes may disappear during migration. New ones
            # belong in the owner, even if they copy an existing column.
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
            if scheduler and word in private:
                if t[i + 1] in {".", "->"}:
                    method = t[i + 2]
                    end = spans.get(i + 3, i + 3) + 1
                    if (t[i + 3] != "(" or t[end] in {"[", ".", "->"}
                            or method in {"row", "data", "rates_at", "contacts_at", "mutable_rates", "record"}
                            or (word in queues and method != "drain")):
                        yield site(i, "PC402", f"direct {word} storage access via {method}")
                elif t[i + 1] == "[" or word in queues:
                    yield site(i, "PC402", f"direct access to {word}")
            if scheduler and word in {"events", "ancestry"} and t[i - 1] in {".", "->"} and t[i + 1] == "[":
                yield site(i, "PC402", f"direct access to {word}")
            transfer = word == "download_bytes" or (word == "column" and archive_column(t, spans, i))
            if transfer and t[i + 1] == "(" and (shared or "advance_resident_cells" in stack or "drain_lineage_events" in stack):
                kind = next(filter(None, reversed(classes)), "")
                function = next(filter(None, reversed(stack)), "")
                if (word == "download_bytes" and name.startswith("simulation/population/output/")
                        and bounded_transfer(t, spans, i)):
                    continue
                allowed = {"checkpoint"} if word == "column" else {"capture", "drain"}
                if function not in allowed or (kind, function) not in methods:
                    yield site(i, "PC402", " ".join(t[i:spans.get(i + 1, i + 1) + 1]))
        elif name != "io/snapshot/observations.h":
            if word == "labels" and t[i + 1] == "." and t[i + 2] in {"push_back", "emplace_back", "insert"}:
                if label_sink or not audited or t[i + 2] != "push_back":
                    yield site(i, "PC403", "label added directly to the output list")
                label_sink = True
            if word in {"observation_plan", "observation_group"} and t[i - 1] != "<":
                yield site(i, "PC403", f"separate definition of {word}")
            if word == "buffer_array" and t[i + 1] == "(":
                yield site(i, "PC403", "unregistered bulk copy")
            if word == "legacy_array" and t[i + 1] == "(" and not audited:
                if not cell_writer or writer_function not in stack or t[i - 2:i] != ["value", "."]:
                    yield site(i, "PC403", "bulk copy outside the checked row buffer")
            if cell_writer and word == "output" and t[i - 1] != ">":
                if t[i - 3:i] != ["Row_Buffer", "value", "{"] or writer_function not in stack:
                    yield site(i, "PC403", "direct access to cell output")
            if name in WRITERS and word in {"Label_Buffer", "Row_Buffer", "Schema_Sink", "Row_Sink"}:
                expected = {
                    buffer_type: [buffer, "{", "output", ",", "labels", ",", "index", "}"] if cell_writer else
                                 [buffer, "{", "labels", ",", "width", ",", "projected", "}"],
                    sink_type: [sink, "{", "context" if cell_writer else "frame", ",", buffer, "}"],
                }.get(word)
                if not expected or writer_function not in stack or t[i + 1:i + 1 + len(expected)] != expected:
                    yield site(i, "PC403", f"unregistered {word}")
            if name in WRITERS and word == buffer and t[i + 1] != "(":
                if not (t[i - 1] == buffer_type or t[i - 5] == sink_type or
                        (cell_writer and t[i + 1:i + 3] == [".", "legacy_array"])):
                    yield site(i, "PC403", f"unregistered use of {word}")
            if (word in {"add", "value"} or (name in WRITERS and word in {"label", "emit"})) and t[i + 1] == "(":
                args = t[i + 2:spans.get(i + 1, i + 1)]
                if word == "value" and not args and t[i - 1] in {".", "->"}:
                    continue  # std::optional::value()
                yield site(i, "PC403", word + "(" + " ".join(args) + ")")
            if word == "observations" and t[i + 1:i + 6] == [".", "visit", "<", "observation_group", "::"]:
                if writer_function not in stack or t[i + 7:i + 11] != [">", "(", sink, ")"]:
                    yield site(i, "PC403", f"expected {sink} visitor in {writer_function}")
                groups.append(t[i + 6])
    if name in WRITERS and groups_expected and "Snapshot_Observations" in t:
        for kind in (buffer_type, sink_type):
            if t.count(kind) != 1:
                yield site(t.index("Snapshot_Observations"), "PC403", f"expected a single {kind}")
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


def definitions(root):
    """Index complete declarations, including captured types with noncanonical names."""
    simulation = root / "src/core/simulation"
    for path in simulation.rglob("*"):
        if path.suffix not in SUFFIXES - {".cpp", ".cc", ".cu", ".cxx"}:
            continue
        source = code(path.read_text())
        for match in re.finditer(r"\b(?:struct|class)\s+(\w+)\s*(?:final\s*)?(?::[^;{]*)?\{", source):
            depth = 1
            for brace in re.finditer(r"[{}]", source[match.end():]):
                depth += 1 if brace[0] == "{" else -1
                if not depth:
                    yield match[1], source[match.end():match.end() + brace.start()]
                    break


def discover(root):
    """Collect relationships independently of whether a declaration consumes a legacy site."""
    records = dict(definitions(root))
    population = root / "src/core/simulation/population/state.h"
    inventory = root / "src/core/simulation/intracellular/state/owners.h"
    members = {}
    if population.exists():
        for _, _, scope, key in sites(population, population.read_text()):
            if scope.endswith(" BioFVM::resident_view") and re.fullmatch(r"resident_\w+ \w+", key):
                kind, member = key.split()
                members[member] = kind
    chemistry = {}
    if inventory.exists():
        for member in re.findall(r"&\s*chemistry_state\s*::\s*(\w+)", code(inventory.read_text())):
            field = re.search(rf"\b(resident_\w+)\s+{member}\b", records.get("chemistry_state", ""))
            chemistry[member] = field[1] if field else ""
    return records, members, chemistry


def captures(records, members):
    """A named snapshot_type binds the actual record to the live member."""
    for member, kind in members.items():
        alias = re.search(r"\busing\s+snapshot_type\s*=\s*(\w+)\s*;", records.get(kind, ""))
        if alias:
            yield f"{alias[1]} {member}"


def snapshot_errors(records, relationships):
    path = Path("src/core/simulation/population/snapshot.h")
    captured = records.get("resident_snapshot", "")
    for key in relationships:
        kind, member = key.split()
        if kind not in records:
            yield diagnostic(path, 1, "PC401", f"{member} needs a definition of {kind}")
        elif not re.search(rf"\b{kind}\s+{member}\s*[;={{]", captured):
            yield diagnostic(path, 1, "PC401", f"missing captured member {key}")
    linked = {key.split()[0] for key in relationships}
    for kind in records:
        if re.fullmatch(r"resident_\w+_snapshot", kind) and kind not in linked:
            yield diagnostic(path, 1, "PC401", f"orphaned snapshot record {kind}")


FUNCTIONS = {
    "population/storage/column_setup.h": "prepare_columns",
    "mechanics/population/contacts/interactions.h": "resident_absorb",
    "population/storage/columns.h": "resident_seed_columns",
    "population/lifecycle/division/daughter.h": "resident_divide_cell",
    "population/lifecycle/removal/relocate.h": "resident_move_tail",
    "population/phenotype/cycle/type_change.h": "resident_change_type",
    "population/output/restart/checkpoint.cpp": "checkpoint_columns",
    "population/output/capture/snapshot.cpp": "capture_resident_cells",
}


def bodies(source):
    tokens = list(TOKEN.finditer(source))
    words = [m[0] for m in tokens]
    spans = pairs(words)
    for i, word in enumerate(words):
        if word != "{" or i not in spans:
            continue
        j = i - 1
        while j >= 0 and words[j] in {"const", "noexcept", "override"}:
            j -= 1
        if j >= 0 and words[j] == ")" and j in spans:
            yield words[spans[j] - 1], tokens[i].end(), tokens[spans[i]].start()


def check_wiring(root, owners=(), discovered=None):
    """Check binding and each transition in its own function, including failed division."""
    path = Path("src/core/simulation")
    records, members, chemistry = discovered or discover(root)
    setup = root / path / "population/storage/column_setup.h"
    source = code(setup.read_text()) if setup.exists() else ""
    setup_body = "\n".join(source[start:end] for fn, start, end in bodies(source) if fn == "prepare_columns")
    for member, kind in chemistry.items():
        body = records.get(kind, "")
        if not body:
            yield diagnostic(path / "intracellular/state/owners.h", 1, "PC401", f"undefined chemistry owner {member}")
        if kind in {"resident_reaction_tables", "resident_removal_ledger"}:
            binding_kind = "Parameter" if kind == "resident_reaction_tables" else "Accounting"
            if not re.search(rf"static_assert\s*\(\s*{binding_kind}Binding\s*<\s*{member}_binding\b", setup_body):
                yield diagnostic(setup.relative_to(root), 1, "PC402", f"verify binding for {member}")
            required = {"bind"} if kind == "resident_reaction_tables" else {"bind", "checkpoint", "capture"}
            yield from delegations(root, member, CHEMISTRY_CALLS, persistent=True, omitted=CHEMISTRY_SITES.keys() - required)
            continue
        for flag in ("changes_type", "retains_genome"):
            if not re.search(rf"\b{flag}\s*=\s*(true|false)\s*;", body):
                yield diagnostic(path / "intracellular/state/owners.h", 1, "PC402", f"declare {member}.{flag}")
        binding = re.search(rf"static_assert\s*\(\s*(Persistent|Column)Binding\s*<\s*{member}_binding\b", setup_body)
        if not binding:
            yield diagnostic(setup.relative_to(root), 1, "PC402", f"verify binding for {member}")
        elif binding[1] == "Column":
            binder = records.get(f"{member}_binding", "")
            if (re.search(r"\b(?:program_type|storage_type|upload|upload_table|upload_bytes)\b", binder)
                    or re.search(rf"\b{member}_storage\b", records.get("gpu_resident_cells", ""))):
                yield diagnostic(setup.relative_to(root), 1, "PC401", f"{member} column binding duplicates parameter storage")
        omitted = set()
        if re.search(r"\btagged_format\s*=\s*false\s*;", body):
            omitted.add("check_format")
        if re.search(r"\bchanges_type\s*=\s*false\s*;", body):
            omitted.add("change_type")
        if re.search(r"\bretains_genome\s*=\s*false\s*;", body):
            omitted.add("retain_genome")
        yield from delegations(root, member, CHEMISTRY_CALLS, persistent=True, omitted=omitted)
        transitions = tuple(op for owner, op in CHEMISTRY_OPERATIONS if owner == member)
        if transitions:
            yield from delegations(root, member, {"intracellular/state/resident.h": transitions}, persistent=True)
        if kind == "resident_mitosis":
            yield from delegations(root, member, {"population/lifecycle/division/daughter.h": ("update_nuclei",)}, persistent=True)
    verified = verified_methods(root, records, members)
    for member in owners:
        if members.get(member) == "resident_chemistry":
            if not chemistry or not re.search(r"\bchemistry_state\s+persistent\b", records.get("resident_chemistry", "")):
                yield diagnostic(path / "intracellular/state/resident.h", 1, "PC401", "missing chemistry inventory")
            yield from delegations(root, member, {
                "population/storage/columns.h": ("seed",),
                "population/lifecycle/division/daughter.h": ("divide",),
                "population/lifecycle/removal/relocate.h": ("relocate",),
            })
            continue
        if re.search(rf"static_assert\s*\(\s*ParameterBinding\s*<\s*{member}_binding\b", setup_body):
            yield from delegations(root, member, {"population/storage/column_setup.h": ("bind",)})
            continue
        body = records.get(members.get(member), "")
        omitted = {"change_type"} if re.search(r"\bchanges_type\s*=\s*false\s*;", body) else set()
        if re.search(r"\bvoid\s+ingest\s*\(", body):
            yield from delegations(root, member, {"mechanics/population/contacts/interactions.h": ("ingest",)})
        binding = f"{member}_binding"
        if binding in records and (binding, "bind") not in verified:
            yield diagnostic(setup.relative_to(root), 1, "PC401", f"verify binding for {member}")
        yield from delegations(root, member, {
            "population/storage/column_setup.h": ("bind" if binding in records else "allocate",),
            "population/storage/columns.h": ("seed",),
            "population/lifecycle/seeding/initialize.cpp": ("seed",),
            "population/lifecycle/division/daughter.h": ("divide|inherit",),
            "population/lifecycle/removal/relocate.h": ("relocate",),
            "population/phenotype/cycle/type_change.h": ("change_type",),
            "population/output/restart/checkpoint.cpp": ("checkpoint",),
            "population/output/capture/snapshot.cpp": ("capture",),
        }, omitted=omitted)


def delegations(root, member, calls, persistent=False, omitted=()):
    prefix = r"\bpersistent\s*\.\s*" if persistent else r"(?:\.|->)\s*"
    for name, operations in calls.items():
        path = Path("src/core/simulation") / name
        source = code((root / path).read_text()) if (root / path).exists() else ""
        regions = list(bodies(source))
        for operation in operations:
            expected = int(operation not in omitted and not name.endswith("/seeding/initialize.cpp"))
            function = "chemistry" if operation == "check_format" else FUNCTIONS.get(name, operation)
            if persistent:
                function = CHEMISTRY_OPERATIONS.get((member, operation), function)
            target = rf"{prefix}{member}\s*"
            pattern = rf"{target}\.\s*(?:{operation})\s*\("
            if operation in {"allocate", "bind"}:
                binding = rf"{target}=\s*{member}_binding\s*(?:<[^;]*?>)?\s*::\s*bind\s*\("
                pattern = binding if operation == "bind" else rf"{pattern}|{binding}"
            matches = list(re.finditer(pattern, source))
            misplaced = [m for m in matches if not any(
                fn == function and start <= m.start() < end for fn, start, end in regions)]
            if len(matches) != expected or misplaced:
                line = source.count("\n", 0, (misplaced or matches)[-1].start()) + 1 if matches else 1
                label = " or ".join(f"{member}.{op}" for op in operation.split("|"))
                yield diagnostic(path, line, "PC402", f"expected {expected} calls to {label} in {function}, "
                                 f"found {len(matches)} ({len(misplaced)} misplaced)")


def violations(path, source, remaining=None, owners=None, groups=None, snapshots=(), methods=(), records=None):
    if remaining is None:
        remaining = ledger(json.loads((ROOT / BASELINE).read_text()))
    for line, rule, scope, key in sites(path, source, groups, methods, records):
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
                and key in snapshots):
            continue
        reason = {"PC401": "shared storage added outside an owner", "PC402": "shared code handles a column directly",
                  "PC403": "snapshot column written outside observations.h", "PC203": "phase order violation"}[rule]
        yield diagnostic(path, line, rule, f"{reason} in {scope}: {key}")


def owner_headers(root, owners, discovered=None, snapshots=(), methods=()):
    """Check both directions so removing the view member cannot hide a new owner."""
    simulation = root / "src/core/simulation"
    view = simulation / "population/state.h"
    chemistry = simulation / "intracellular/state/owners.h"
    declared = code(view.read_text())
    if chemistry.exists():
        declared += "\n" + code(chemistry.read_text())
    definitions = set()
    captured = {key.split()[0] for key in snapshots}
    for path in simulation.rglob("*"):
        if path == view or path.suffix not in SUFFIXES - {".cpp", ".cc", ".cu", ".cxx"}:
            continue
        source = code(path.read_text())
        for match in re.finditer(r"\b(?:struct|class)\s+(resident_\w+|\w+_storage)\s*(?:final\s*)?[:{]", source):
            kind = match[1]
            definitions.add(kind)
            if not kind.startswith("resident_") or "state" not in path.relative_to(simulation).parts or kind in captured:
                continue
            if not re.search(rf"\b{kind}\s+\w+\s*[{{;=]", declared):
                line = source.count("\n", 0, match.start()) + 1
                yield diagnostic(path.relative_to(root), line, "PC401", f"{kind} has no resident member")
    for member, kind in (discovered or {}).items():
        if kind not in definitions:
            yield diagnostic(view.relative_to(root), 1, "PC401", f"{member} needs a separate header defining {kind}")
    members = set(discovered or {})
    members.update(member for _, kind, member in owners if kind.startswith("resident_"))
    members.update(re.findall(r"&\s*chemistry_state\s*::\s*(\w+)", declared))
    for line, kind, member in owners:
        host = (kind, "drain") in methods or (kind, "reset") in methods
        if kind.endswith("_storage") and member not in members and not host:
            yield diagnostic(view.relative_to(root), line, "PC401", f"{kind} needs a matching resident member {member}")
        if kind not in definitions and kind != (discovered or {}).get(member):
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
    inventory = discover(ROOT)
    records, members, chemistry = inventory
    snapshots = set(captures(records, members)) | set(captures(records, chemistry))
    methods = verified_methods(ROOT, records, members | chemistry)
    for path in sorted((ROOT / "src/core").rglob("*")):
        if path.suffix in SUFFIXES:
            issues.extend(violations(path.relative_to(ROOT), path.read_text(), remaining, owners, groups, snapshots, methods, records))
    issues.extend(snapshot_errors(records, snapshots))
    issues.extend(owner_headers(ROOT, owners, members, snapshots, methods))
    issues.extend(check_wiring(ROOT, [member for _, kind, member in owners if kind.startswith("resident_")], inventory))
    issues.extend(baseline_errors(data, remaining, previous_ledger(data), source))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
