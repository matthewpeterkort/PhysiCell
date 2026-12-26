"""Check shared phase order, resident owners, snapshot columns and transport records."""

import re
import sys
from collections import Counter
from functools import cache
from pathlib import Path

if __package__:
    from .cpp_lint import NON_CODE, SUFFIXES, code, pairs
else:
    from cpp_lint import NON_CODE, SUFFIXES, code, pairs

ROOT = Path(__file__).resolve().parents[1]
RETIRED_LEDGER = Path("scripts/architecture_legacy.json")
RECORDS = {
    "simulation/population/storage/cycle.h": {"resident_cell_state", "resident_seed"},
    "simulation/population/state.h": {"resident_cell_state", "resident_seed", "resident_view", "gpu_resident_cells"},
    "simulation/population_records.h": {"resident_cell_attributes", "resident_cell"},
    "simulation/intracellular/state/resident.h": {"resident_chemistry"},
    "simulation/population/snapshot.h": {"resident_snapshot", "resident_snapshot_row", "resident_snapshot_volume"},
    "simulation/population/snapshot_records.h": {"resident_snapshot_row", "resident_snapshot_volume"},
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
    "PC601": "Delete scripts/architecture_legacy.json. Architecture exceptions are retired.",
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
    for binding in re.findall(r"static_assert\s*\(\s*(?:Persistent|Column|Relationship|Placement)Binding\s*<\s*(\w+_binding)\b", body):
        member = binding.removesuffix("_binding")
        kind = members.get(member)
        if kind not in records or not re.search(rf"\.{member}\s*=\s*{binding}\s*(?:<>)?\s*::\s*bind\s*\(", body):
            continue
        declaration = records.get(binding, "")
        # A checked alias specializes the binder for this exact resident view.
        alias = re.fullmatch(rf"(\w+_binding)\s*<\s*{kind}\s*(?:,\s*{member}_storage\s*)?>", declaration)
        if alias and re.search(r"using\s+view_type\s*=\s*View\s*;", records.get(alias[1], "")):
            methods.add((alias[1], "bind"))
        elif not re.search(rf"using\s+view_type\s*=\s*{kind}\s*;", declaration):
            continue
        methods.update(((binding, "bind"), (kind, "checkpoint"), (kind, "capture")))
        if re.search(r"\bview\.allocate\s*\(", records[binding]):
            methods.add((kind, "allocate"))
    if (re.search(r"static_assert\s*\(\s*HistoryBinding\s*<\s*history_binding\b", body)
            and re.search(r"history_binding<>\s*::\s*bind\s*\([^;]*p\.history\s*,", body)
            and re.search(r"using\s+storage_type\s*=\s*history_storage<Buffer>\s*;", records.get("history_binding", ""))):
        methods.update({("history_binding", "bind"), ("history_storage", "checkpoint")})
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
    elif (name, function) == ("simulation/population/storage/cycle.h", "bind"):
        return (statement.endswith("{ slot_profiles = columns . template allocate < resident_profile_ids > ( capacity )")
                and "resident_profile_ids* slot_profiles" in records.get("cycle_profile_rows", ""))
    elif (name, function) == ("simulation/mechanics/population/mechanics_setup.h", "reserve_mechanics_scratch"):
        target, capacity, record = r"p \. spatial \. (\w+)", "capacity", "spatial_storage"
    elif (name, function) == ("simulation/population/storage/spatial.h", "reserve"):
        return (statement.endswith(") sorted_positions = columns . allocate < spatial_xyz > ( capacity )")
                and "spatial_xyz* sorted_positions" in records.get("spatial_workspace_storage", ""))
    else:
        return False
    allocation = rf"{target} = p \. execution \. columns \. allocate < (\w+) > \( {capacity} \)"
    match = re.search(rf"(?:^|[){{] |\belse ){allocation}$", statement)
    if not match:
        return False
    if record == "resident_view" and match.groups() == ("cells", "resident_cell_state"):
        return ("resident_cell_rows cells" in records.get(record, "")
                and "resident_cell_state* rows" in records.get("resident_cell_rows", ""))
    return bool(re.search(rf"\b{match[2]}\s*\*\s*{match[1]}\b", records.get(record, "")))


def transport_layout(source, record, fields):
    """Check the entire wire shape so an extra scalar cannot become persistent state."""
    if record == "resident_snapshot_row":
        shape = "14,true"
        dimensions = [1, 3, 1, 3, 1, "resident_death_models", 1, 3]
    elif record == "resident_snapshot_volume":
        shape = "3,false"
        dimensions = [1, 1, 1]
    else:
        return False
    if f"static_assert(SnapshotTransport<{record},{shape}>);" not in "".join(source.split()):
        return False
    if len(fields) != len(dimensions):
        return False
    for i, ((_, field), width) in enumerate(zip(fields, dimensions, strict=True)):
        scalar = "gpu_cell_id" if i == 0 and record == "resident_snapshot_row" else "real"
        extent = "" if width == 1 else rf" \[ {width} \]"
        if not re.fullmatch(rf"{scalar} \w+{extent}", field):
            return False
    return True


def packed_member(source, record, field):
    """Core ABI scalars need a checked representation. Feature records still require a binding."""
    role = {"resident_cell_attributes": "attributes", "resident_cell": "capture",
            "resident_cell_state": "live", "resident_seed": "seed"}.get(record)
    if not role or not re.search(rf"static_assert\s*\(\s*PackedRow\s*<\s*{record}\s*,\s*packed_role::{role}\s*,", source):
        return False
    if not re.search(rf"struct\s+{record}\b[^{{;]*{{[^}}]*?\brole\s*=\s*packed_role::{role}\s*;", source):
        return False
    if role == "attributes":
        return bool(re.fullmatch(r"gpu_cell_id id|unsigned int phase|resident_type_index type|std :: int8_t death|"
                                 r"bool( (active|movable|outside|divide|remove|attack_stop_pending))? : 1", field))
    if role == "live":
        return field == "real elapsed"
    if field == "real death_rates [ resident_death_models ]":
        return True
    if role == "seed":
        return field in {"resident_profile_ids profiles", "resident_cell_state state"}
    return field in {"gpu_phenotype_input phenotype", "real elapsed", "unsigned int substrate_profile"}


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


def sites(path, source, require_plan=False, methods=(), records=None):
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
    setup_inputs = []
    local_positions = []
    aliases = [set()]
    visits = 0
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
                               "/seeding/initialize.cpp", "/seeding/position.h", "/storage/columns.h"))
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
            # The only shared base is itself a checked packed record.
            bases = t[i + 2:j]
            if ":" in bases and not (record in {"resident_cell", "resident_cell_state"}
                                     and bases == [":", "resident_cell_attributes"]):
                yield site(i, "PC401", "unverified base " + " ".join(bases), "BioFVM::" + record)
            fields = list(declarations(t, spans, j + 1, spans.get(j, j)))
            if transport_layout(clean, record, fields):
                continue
            for pos, field in fields:
                if packed_member(clean, record, field):
                    continue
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
            # Population_Setup inputs can share names with resident owners.
            parameters = t[spans[j] + 1:j] if scheduler and fn else []
            setup_inputs.append({parameters[k + 2] for k in range(len(parameters) - 2)
                                 if parameters[k:k + 2] == ["Population_Setup", "&"]})
            local_positions.append(set())
            aliases.append(set())
            classes.append(declaring_type(t, spans, i))
            stack.append("" if fn in {"if", "for", "while", "switch", "]", "KOKKOS_LAMBDA"} else fn)
        elif word == "}" and stack:
            stack.pop()
            classes.pop()
            setup_inputs.pop()
            local_positions.pop()
            aliases.pop()
        if (lifecycle and local_positions and word == "gpu_cell_location" and t[i + 1].isidentifier()
                and t[i + 2:i + 5] == ["{", "}", ";"] and t[i - 1] in {"{", ";", "}"}):
            local_positions[-1].add(t[i + 1])

        # Track local names for borrowed columns and label collections across nested blocks.
        if (scheduler or name.startswith("io/snapshot/")) and word.isidentifier() and t[i + 1] in {"=", "{"}:
            start = i + 2
            while t[start] in {"&", "*", "("}:
                start += 1
            if (any(t[start] in scope for scope in aliases)
                    or (scheduler and t[start + 1] in {".", "->"}
                        and (lifecycle or t[start] in {"view", "v", "persistent"} or t[start + 2] in private))
                    or (not scheduler and (t[start] == "labels" or t[start + 2] == "labels"))):
                aliases[-1].add(word)
        aliased = t[i - 1] not in {".", "->"} and any(word in scope for scope in aliases)
        if scheduler and aliased and t[i - 1] == "*" and t[i + 1] == "=" and not t[i - 2].isidentifier():
            yield site(i, "PC402", f"write through column alias {word}")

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
            chemistry = name == "simulation/intracellular/state/resident.h" and any(
                fn in {"seed", "divide", "relocate", "retain_genome"} for fn in stack
            )
            if scheduler and word == "[" and i in spans and t[i - 1].isidentifier():
                member = t[i - 2] in {".", "->"}
                borrowed = not member and any(t[i - 1] in scope for scope in aliases)
                end = spans[i] + 1
                start = i - 1
                while start >= 2 and t[start - 1] in {".", "->"}:
                    start -= 2
                increment = (["+", "+"], ["-", "-"])
                writing = (t[end] == "=" or (t[end] in {"+", "-", "*", "/", "%", "&", "|", "^"} and t[end + 1] == "=")
                           or t[end:end + 2] in increment or t[start - 2:start] in increment)
                if writing and (chemistry or (lifecycle and member) or borrowed):
                    # Value-initialized local coordinates have no resident backing.
                    if (t[i - 2:i] == [".", "position"] and t[i - 4] not in {".", "->"}
                            and any(t[i - 3] in names for names in local_positions)):
                        continue
                    while t[end] not in {";", ""}:
                        end += 1
                    yield site(i, "PC402", " ".join(t[start:end]))
            if scheduler and word in private and not (
                    t[i - 1] == "." and any(t[i - 2] in inputs for inputs in setup_inputs)):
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
            transfer = word == "download_bytes" or (word in {"column", "tagged_column"} and archive_column(t, spans, i))
            if transfer and t[i + 1] == "(" and (shared or "advance_resident_cells" in stack or "drain_lineage_events" in stack):
                kind = next(filter(None, reversed(classes)), "")
                function = next(filter(None, reversed(stack)), "")
                if (word == "download_bytes" and name.startswith("simulation/population/output/")
                        and bounded_transfer(t, spans, i)):
                    continue
                allowed = {"checkpoint"} if word in {"column", "tagged_column"} else {"capture", "drain"}
                if function not in allowed or (kind, function) not in methods:
                    yield site(i, "PC402", " ".join(t[i:spans.get(i + 1, i + 1) + 1]))
        elif name != "io/snapshot/observations.h":
            if ((word == "labels" or aliased) and t[i + 1] in {".", "->"}
                    and t[i + 2] in {"push_back", "emplace_back", "insert", "assign", "resize", "clear"}):
                if word != "labels" or label_sink or not audited or t[i + 2] != "push_back":
                    yield site(i, "PC403", "label added directly to the output list")
                label_sink = True
            if word in {"observation_plan", "observation_group"}:
                yield site(i, "PC403", f"separate definition of {word}")
            if word in {"buffer_array", "legacy_array"} and t[i + 1] == "(":
                yield site(i, "PC403", "unregistered bulk copy")
            if cell_writer and word == "output" and t[i - 1] != ">":
                if t[i - 3:i] != ["Row_Buffer", "value", "{"] or writer_function not in stack:
                    yield site(i, "PC403", "direct access to cell output")
            if name in WRITERS and word in {"Label_Buffer", "Row_Buffer", "Schema_Sink", "Row_Sink"}:
                expected = {
                    buffer_type: [buffer, "{", "output", ",", "index", "}"] if cell_writer else
                                 [buffer, "{", "labels", ",", "width", "}"],
                    sink_type: [sink, "{", "context" if cell_writer else "frame", ",", buffer, "}"],
                }.get(word)
                if not expected or writer_function not in stack or t[i + 1:i + 1 + len(expected)] != expected:
                    yield site(i, "PC403", f"unregistered {word}")
            if name in WRITERS and word == buffer and t[i + 1] != "(":
                if not (t[i - 1] == buffer_type or t[i - 5] == sink_type):
                    yield site(i, "PC403", f"unregistered use of {word}")
            if (word in {"add", "value"} or (name in WRITERS and word in {"label", "emit"})) and t[i + 1] == "(":
                args = t[i + 2:spans.get(i + 1, i + 1)]
                if word == "value" and not args and t[i - 1] in {".", "->"}:
                    continue  # std::optional::value()
                yield site(i, "PC403", word + "(" + " ".join(args) + ")")
            if name in WRITERS and word == sink and t[i - 1] != sink_type:
                if t[i - 4:i] != ["observations", ".", "visit", "("] or t[i + 1] != ")":
                    yield site(i, "PC403", f"unregistered use of {sink}")
            if name in WRITERS and word == "visit":
                if (writer_function not in stack or t[i - 2:i] != ["observations", "."]
                        or t[i + 1:i + 5] != ["(", sink, ")", ";"]):
                    yield site(i, "PC403", f"expected {sink} visitor in {writer_function}")
                visits += 1
    if name in WRITERS and (require_plan or "Snapshot_Observations" in t):
        for kind in ("Snapshot_Observations", buffer_type, sink_type, "visit"):
            if (visits if kind == "visit" else t.count(kind)) != 1:
                pos = t.index("Snapshot_Observations") if "Snapshot_Observations" in t else 0
                if matches:
                    yield site(pos, "PC403", f"expected a single {kind}")
                else:
                    yield 1, "PC403", name, "missing observation plan"


def retirement_errors(root):
    path = root / RETIRED_LEDGER
    if path.exists() or path.is_symlink():
        yield diagnostic(RETIRED_LEDGER, 1, "PC601", "retired architecture exception file")


def definitions(root):
    """Index complete declarations, including captured types with noncanonical names."""
    simulation = root / "src/core/simulation"
    for path in simulation.rglob("*"):
        if path.suffix not in SUFFIXES - {".cpp", ".cc", ".cu", ".cxx"}:
            continue
        source = code(path.read_text())
        yield from re.findall(r"\busing\s+(\w+_binding)\s*=\s*(\w+_binding\s*<[^;]+>)\s*;", source)
        for match in re.finditer(r"\b(?:struct|class)\s+(\w+)\s*(?:final\s*)?(?::[^;{]*)?\{", source):
            depth = 1
            for brace in re.finditer(r"[{}]", source[match.end():]):
                depth += 1 if brace[0] == "{" else -1
                if not depth:
                    yield match[1], source[match.end():match.end() + brace.start()]
                    break


def discover(root):
    """Collect resident and chemistry relationships before validating their consumers."""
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


def representation_members(records):
    """Host representations are composed by value and independent of live column bindings."""
    contracts = {
        "records": ("position_frame frame", "vector<resident_cell>", "vector<gpu_cell_location>"),
        "imported": ("resident_imports rows", "vector<resident_cell>", "cell(", "id("),
        "projection": ("vector<resident_snapshot_row>", "vector<resident_snapshot_volume>", "validate(", "prepare(", "reset_selection(", "id("),
        "field": ("fluid_snapshot", "extracellular_snapshot", "capture(gpu_field&"),
    }
    for member, requirements in contracts.items():
        kind = "snapshot_" + member
        if all(part in records.get(kind, "") for part in requirements):
            yield f"{kind} {member}"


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
            yield from delegations(root, "volume", {"population/lifecycle/division/daughter.h": ("finish_division",)})
    verified = verified_methods(root, records, members)
    if "history_storage" in records:
        if ("history_binding", "bind") not in verified:
            yield diagnostic(setup.relative_to(root), 1, "PC401", "verify contact history binding")
        yield from delegations(root, "history", {
            "mechanics/population/advance.cpp": ("begin",),
            "population/output/restart/checkpoint.cpp": ("checkpoint_rows", "checkpoint"),
            "population/output/capture/snapshot.cpp": ("capture",),
        }, functions={**FUNCTIONS, "mechanics/population/advance.cpp": "advance_mechanics",
                      "population/output/restart/checkpoint.cpp": "checkpoint_resident_cells"})
    for member in owners:
        if members.get(member) in {"resident_cell_rows", "resident_cycle", "resident_spatial_membership", "resident_runtime"}:
            yield from core_wiring(root, member, members[member], records)
            continue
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
        calls = {
            "population/storage/column_setup.h": ("bind" if binding in records else "allocate",),
            "population/lifecycle/division/daughter.h": ("divide|inherit",),
            "population/lifecycle/removal/relocate.h": ("relocate",),
            "population/phenotype/cycle/type_change.h": ("change_type",),
            "population/output/restart/checkpoint.cpp": ("checkpoint",),
            "population/output/capture/snapshot.cpp": ("capture",),
        }
        if re.search(rf"static_assert\s*\(\s*RelationshipBinding\s*<\s*{binding}\b", setup_body):
            yield from relationship_calls(root, member, body)
            del calls["population/lifecycle/removal/relocate.h"]
            omitted.add("change_type")
        if member in {"attachment_limits", "cell_damage"}:
            # Both values are captured in the packed phenotype/cell record.
            del calls["population/output/capture/snapshot.cpp"]
            name, function, method = (
                ("population/state.h", "attachment_limit", "base") if member == "attachment_limits" else
                ("population/phenotype/input.h", "resident_phenotype_input", "value"))
            yield from delegations(root, member, {name: (method,)}, functions={name: function})
        stage = re.search(r"\binitialization\s*=\s*plate_initialization\s*::\s*(base|attachment|placement)\s*;", body)
        if stage:
            if not re.search(rf"static_assert\s*\(\s*ColumnBinding\s*<\s*{member}_binding\b", setup_body):
                yield diagnostic(setup.relative_to(root), 1, "PC402", f"verify column binding for {member}")
            calls["population/storage/column_setup.h"] = ("bind",)
            if not re.search(r"\bchanges_type\s*=\s*(true|false)\s*;", body):
                yield diagnostic(path / "population/state.h", 1, "PC402", f"declare {member}.changes_type")
            if stage[1] == "placement" and "change_type" not in omitted:
                calls["population/phenotype/cycle/type_change.h"] = ("adjust",)
            yield from plate_stages(root, member, stage[1])
        else:
            calls["population/storage/columns.h"] = ("seed",)
            calls["population/lifecycle/seeding/initialize.cpp"] = ("seed",)
        functions = FUNCTIONS
        if member == "rates":
            calls["population/lifecycle/division/daughter.h"] = ("copy",)
            calls["population/lifecycle/removal/relocate.h"] = ("copy",)
            calls["population/phenotype/cycle/type_change.h"] = ("seed",)
            functions = {**FUNCTIONS, "population/output/capture/snapshot.cpp": "resident_read_cells"}
        if member in {"volume", "kinematics"}:
            contract = "PlacementBinding" if member == "volume" else "PersistentBinding"
            if (not re.search(rf"static_assert\s*\(\s*{contract}\s*<\s*{binding}\b", setup_body)
                    or (binding, "bind") not in verified):
                yield diagnostic(setup.relative_to(root), 1, "PC401", f"verify {contract} for {member}")
            functions = {**FUNCTIONS, "population/output/capture/snapshot.cpp": "resident_read_cells"}
            calls["population/output/restart/checkpoint.cpp"] = tuple(
                op for owner, op in CHECKPOINT_SEGMENTS if owner == member)
            division = "population/lifecycle/division/daughter.h"
            if member == "volume":
                calls[division] = ("partition", "inherit")
                yield from checkpoint_order(root)
            else:
                calls[division] = ("inherit", "birth", "separate")
        yield from delegations(root, member, calls, omitted=omitted, functions=functions)


def core_wiring(root, member, kind, records):
    """Mandatory views have no optional enablement or synthetic biological lifecycle."""
    setup = Path("src/core/simulation/population/setup.cpp")
    source = code((root / setup).read_text())
    bindings = {
        "resident_cell_rows": ("cells", "resident_cell_rows(cells)"),
        "resident_cycle": ("cycle", "p.cycle.bind("),
        "resident_spatial_membership": ("spatial", "p.spatial.bind("),
        "resident_runtime": ("runtime", "p.execution.control.bind("),
    }
    name, expression = bindings[kind]
    body = "".join(source[a:b] for fn, a, b in bodies(source) if fn == "initialize_columns")
    if name != member or not records.get(kind) or body.count(f".{member} = {expression}") != 1:
        yield diagnostic(setup, 1, "PC401", f"verify mandatory binding for {kind}")
    calls = {}
    functions = dict(FUNCTIONS)
    initialize = "population/lifecycle/seeding/initialize.cpp"
    if member != "runtime":
        calls["population/output/restart/checkpoint.cpp"] = ("checkpoint",)
    if member in {"cells", "cycle"}:
        calls["population/lifecycle/division/daughter.h"] = ("inherit" if member == "cells" else "copy",)
        calls["population/lifecycle/removal/relocate.h"] = ("relocate" if member == "cells" else "copy",)
    if member == "cells":
        calls[initialize] = ("seed",)
        functions[initialize] = "seed_resident_row"
    if member == "cycle":
        calls["population/storage/columns.h"] = ("seed",)
        calls["population/phenotype/cycle/type_change.h"] = ("change_type",)
    if member == "spatial":
        calls[initialize] = ("generate",)
        functions[initialize] = "resident_generate_cells"
    yield from delegations(root, member, calls, functions=functions)


# Preserve the physical order of intersecting checkpoint segments.
CHECKPOINT_SEGMENTS = (
    ("execution", "checkpoint"), ("cells", "checkpoint"),
    ("kinematics", "checkpoint_locations"), ("volume", "checkpoint_components"),
    ("cycle", "checkpoint"), ("kinematics", "checkpoint_motion"),
    ("cell_damage", "checkpoint"), ("volume", "checkpoint_targets"),
    ("kinematics", "checkpoint_speed"), ("volume", "checkpoint_geometry"),
    ("secretion", "checkpoint"), ("rates", "checkpoint"), ("spatial", "checkpoint"),
)


def checkpoint_order(root):
    path = Path("src/core/simulation/population/output/restart/checkpoint.cpp")
    source = code((root / path).read_text()) if (root / path).exists() else ""
    body = "".join(source[a:b] for name, a, b in bodies(source) if name == "checkpoint_columns")
    calls = re.findall(r"\b(\w+)\s*\.\s*(checkpoint\w*)\s*\(", body)
    tracked = {owner for owner, _ in CHECKPOINT_SEGMENTS}
    ordered = tuple(call for call in calls if call[0] in tracked)
    if ordered != CHECKPOINT_SEGMENTS:
        yield diagnostic(path, 1, "PC402", "missing, duplicate or reordered checkpoint segment")


def relationship_calls(root, member, body):
    links = "mechanics/population/springs/links.h"
    restart = "population/output/restart/checkpoint.cpp"
    yield from delegations(root, member, {links: ("disconnect",)}, functions={links: "resident_disconnect"})
    yield from delegations(root, member, {links: ("relocate",)}, functions={links: "resident_relocate_edges"})
    for path in ("population/lifecycle/commit.cpp", "population/lifecycle/removal/relocate.h"):
        yield from delegations(root, member, {path: ("disconnect", "relocate")}, omitted={"disconnect", "relocate"})
    if re.search(r"\brebuild_index\s*=\s*true\s*;", body):
        yield from delegations(root, member, {restart: ("clear_index",)},
                               functions={restart: "checkpoint_resident_cells"})
        path = Path("src/core/simulation") / restart
        source = code((root / path).read_text()) if (root / path).exists() else ""
        for function, pattern in (
            ("rebuild_attack_index", r"\bgraph\s*\.\s*reconstruct\s*\("),
            ("checkpoint_resident_cells", r"\brebuild_attack_index\s*\("),
        ):
            found = sum(len(re.findall(pattern, source[start:end])) for fn, start, end in bodies(source)
                        if fn == function)
            if found != 1:
                yield diagnostic(path, 1, "PC402", f"expected one reconstruction in {function}, found {found}")
    elif not re.search(r"\brebuild_index\s*=\s*false\s*;", body):
        yield diagnostic(Path("src/core/simulation") / links, 1, "PC402", f"declare {member}.rebuild_index")


def removal_order(root):
    lifecycle = Path("src/core/simulation/population/lifecycle")
    stages = {
        "commit.cpp": {
            "resident_commit_population": ("resident_remove_linked",),
            "resident_fill_vacancies": ("resident_fill_vacancy",),
        },
        "removal/relocate.h": {
            "resident_remove_linked": ("resident_disconnect", "remove_from_bin", "resident_relocate_edges",
                                       "resident_move_tail", "relocate_bin"),
            "resident_fill_vacancy": ("resident_move_tail",),
        },
    }
    tracked = {call for functions in stages.values() for calls in functions.values() for call in calls}
    for filename, functions in stages.items():
        path = lifecycle / filename
        source = code((root / path).read_text())
        for name, expected in functions.items():
            calls = tuple(call for fn, start, end in bodies(source) if fn == name
                          for call in re.findall(r"\b(\w+)\s*\(", source[start:end]) if call in tracked)
            if calls != expected:
                yield diagnostic(path, 1, "PC402", f"expected {expected} in {name}, found {calls}")


def plate_stages(root, member, stage):
    """Check each distinct position producer and the subsequent sparse override pass."""
    path = Path("src/core/simulation/population/lifecycle/seeding/initialize.cpp")
    source = code((root / path).read_text()) if (root / path).exists() else ""
    regions = list(bodies(source))
    expected = {
        "seed": [] if stage == "placement" else ["seed_resident_row"],
        "place": ["resident_load_cells", "resident_generate_cells", "seed_insertions"] if stage == "placement" else [],
        "measure": [] if stage == "base" else ["apply_measurements"],
    }
    for operation, functions in expected.items():
        matches = re.finditer(rf"(?:\.|->)\s*{member}\s*\.\s*{operation}\s*\(", source)
        actual = [next((fn for fn, start, end in regions if start <= m.start() < end), "") for m in matches]
        if Counter(actual) != Counter(functions):
            yield diagnostic(path, 1, "PC402", f"expected {member}.{operation} in {functions}, found {actual}")
    yield from delegations(root, member, {"population/storage/columns.h": ("seed",)}, omitted={"seed"})


def observed_workspaces(records):
    """Only separately defined, reservable scratch with a typed capture can own derived output."""
    for kind, member in re.findall(r"\b(\w+_workspace)\s+(\w+)\s*[;={]", records.get("gpu_resident_cells", "")):
        body = records.get(kind, "")
        if (kind == member + "_workspace" and list(captures(records, {member: kind}))
                and all(re.search(rf"\bvoid\s+{op}\s*\(", body) for op in ("reserve", "apply"))):
            yield member, kind


def delegations(root, member, calls, persistent=False, omitted=(), functions=None):
    prefix = r"\bpersistent\s*\.\s*" if persistent else r"(?:\.|->)\s*"
    for name, operations in calls.items():
        path = Path("src/core/simulation") / name
        source = code((root / path).read_text()) if (root / path).exists() else ""
        regions = list(bodies(source))
        for operation in operations:
            expected = int(operation not in omitted and (not name.endswith("/seeding/initialize.cpp") or name in (functions or {})))
            function = "chemistry" if operation == "check_format" else (functions or FUNCTIONS).get(name, operation)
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


def violations(path, source, *, owners=None, require_plan=False, snapshots=(), methods=(), records=None, workspaces=()):
    for line, rule, scope, key in sites(path, source, require_plan, methods, records):
        if records and scope.endswith(" BioFVM::gpu_resident_cells"):
            if key == "projection_range projection" and all(
                part in records.get("projection_range", "") for part in ("void publish(", "void invalidate(", "void validate(")
            ):
                continue
            if key == "resident_view view" and "resident_view" in records:
                continue
            if key == "population_execution execution" and all(
                part in records.get("population_execution", "")
                for part in ("column_storage columns", "population_control_storage control", "void schedule(", "void checkpoint(")
            ):
                continue
            if key == "population_clocks clocks" and "void checkpoint(" in records.get("population_clocks", ""):
                continue
        if (owners is not None and scope.endswith(" BioFVM::resident_view")
                and re.fullmatch(r"resident_\w+ \w+", key)):
            owners.append((line, *key.split()))
            continue
        if owners is not None and scope.endswith(" BioFVM::gpu_resident_cells"):
            if key in workspaces:
                continue
            storage = re.fullmatch(r"(\w+_storage)(?: < >)? (\w+)", key)
            if storage:
                owners.append((line, *storage.groups()))
                continue
        role = {"resident_seed": "seed_type", "resident_cell_state": "packed_type",
                "resident_cell": "(?:seed|capture)_type"}.get(scope.split("::")[-1])
        if records and role:
            seed = re.fullmatch(r"(\w+) (\w+)", key)
            if seed and seed[1] in records:
                owner = re.search(rf"\b(resident_\w+)\s+{seed[2]}\s*;", records.get("resident_view", ""))
                if (owner and (f"{seed[2]}_binding", "bind") in methods
                        and re.search(rf"using\s+{role}\s*=\s*{seed[1]}\s*;", records.get(owner[1], ""))):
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
        host = ((kind, "drain") in methods or (kind, "reset") in methods
                or (kind == "history_storage" and member == "history" and (kind, "checkpoint") in methods))
        if kind.endswith("_storage") and member not in members and not host:
            yield diagnostic(view.relative_to(root), line, "PC401", f"{kind} needs a matching resident member {member}")
        if kind not in definitions and kind != (discovered or {}).get(member):
            yield diagnostic(view.relative_to(root), line, "PC401", f"{member} needs a separate header defining {kind}")


def main():
    issues = list(retirement_errors(ROOT))
    owners = []
    inventory = discover(ROOT)
    records, members, chemistry = inventory
    scratch = dict(observed_workspaces(records))
    workspaces = {f"{kind} {member}" for member, kind in scratch.items()}
    snapshots = set(captures(records, members)) | set(captures(records, chemistry)) | set(captures(records, scratch))
    snapshots.update(captures(records, {"history": "history_storage"}))
    snapshots.update(representation_members(records))
    issues.extend(removal_order(ROOT))
    methods = verified_methods(ROOT, records, members | chemistry)
    for path in sorted((ROOT / "src/core").rglob("*")):
        if path.suffix in SUFFIXES:
            issues.extend(violations(path.relative_to(ROOT), path.read_text(), owners=owners, require_plan=True,
                                     snapshots=snapshots, methods=methods, records=records, workspaces=workspaces))
    issues.extend(snapshot_errors(records, snapshots))
    issues.extend(owner_headers(ROOT, owners, members, snapshots, methods))
    issues.extend(check_wiring(ROOT, [member for _, kind, member in owners if kind.startswith("resident_")], inventory))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
