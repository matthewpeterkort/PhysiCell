"""Member and operation level migration ledger for resident state and snapshot writers."""

import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

if __package__:
    from .cpp_lint import NON_CODE, code, pairs
else:
    from cpp_lint import NON_CODE, code, pairs

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path("scripts/architecture_legacy.json")
RECORDS = {
    "simulation/population/state.h": {"resident_cell_state", "resident_seed", "resident_view", "gpu_resident_cells"},
    "simulation/population_records.h": {"resident_cell_attributes", "resident_cell"},
    "simulation/intracellular/state/resident.h": {"resident_chemistry"},
    "simulation/population/snapshot.h": {"resident_snapshot", "resident_snapshot_row", "resident_snapshot_volume"},
    "simulation/intracellular/state/owners.h": {"chemistry_state"},
}
FIX = {
    "PC401": "Put persistent data and allocation in a named owner in intracellular/state/owners.h and register its member pointer.",
    "PC402": "Delegate the transition, capture or archive transfer to the persistent owner.",
    "PC403": "Pair the lazy label, units and accessor in io/snapshot/observations.h and supply independent sentinels.",
    "PC601": "Remove stale or added exceptions from scripts/architecture_legacy.json. Migrate the code to its owner.",
}
LABEL = re.compile(r'"(?:chromatin_(?:accessible|persistent|reversible)_|metabolic_(?:release|uptake|consumption)_|hypoxia_memory)')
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


def sites(path, source):
    """Yield (line, rule, scope, normalized declaration or operation)."""
    name = str(path).split("src/core/")[-1]
    if name.startswith(("population/", "intracellular/")) or name == "population_records.h":
        name = "simulation/" + name
    if name not in RECORDS and not name.startswith(("simulation/population/", "io/snapshot/", "simulation/intracellular/")):
        return
    clean = NON_CODE.sub(lambda m: code(m[0]) if m[0].startswith(("/", "'", 'R"')) else m[0], source)
    matches = list(TOKEN.finditer(clean))
    t = [m[0] for m in matches]
    spans = pairs(t)
    t += [""] * 6
    stack = []
    groups = []
    inventory = re.search(r"using\s+chemistry_owners\s*=\s*state_members\s*<([^;]+)>", code(source))
    registered = set(re.findall(r"&\s*chemistry_state\s*::\s*(\w+)", inventory[1])) if inventory else set()

    def site(i, rule, key, owner=None):
        line = source.count("\n", 0, matches[i].start()) + 1
        scope = owner or next((f for f in reversed(stack) if f), "global")
        return line, rule, f"{name} {scope}", key

    for i, match in enumerate(matches):
        word = match[0]
        if word in {"struct", "class"} and t[i + 1] in RECORDS.get(name, ()):
            record = t[i + 1]
            j = i + 2
            while t[j] not in {"", ";", "{"}:
                j += 1
            for pos, field in declarations(t, spans, j + 1, spans.get(j, j)):
                if record == "chemistry_state" and field.split()[-1] in registered:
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

        if name.endswith("/storage/column_setup.h") and word == "allocate" and t[i + 1] == "<":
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
            owner = word == "chromatin" or (t[i - 2] == "persistent" and t[i - 1] in {".", "->"})
            if owner and t[i + 1] in {".", "->"} and t[i + 2] not in {
                "seed", "retain_genome", "divide", "relocate", "change_type", "allocate",
                "checkpoint", "capture", "check_format", "parameters", "resize", "data", "emplace_back",
            }:
                if not (t[i + 2] == "row" and name in {
                    "simulation/intracellular/population/advance.cpp",
                    "simulation/population/phenotype/expression/chromatin.h",
                }):
                    yield site(i, "PC402", f"direct {word} storage access via {t[i + 2]}")
            # Existing per-slot writes may disappear during migration. New ones
            # belong in the owner, even if they copy an existing column.
            lifecycle = name.endswith(("/cycle/type_change.h", "/division/daughter.h", "/removal/relocate.h",
                                       "/seeding/initialize.cpp", "/storage/columns.h"))
            chemistry = name.endswith("/state/resident.h") and any(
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
            shared = name.endswith("/state/resident.h") or "/output/" in name or "/lifecycle/" in name
            if shared and t[i + 1] == "(" and (word == "download_bytes" or (word == "column" and t[i - 1] in {".", "->"})):
                yield site(i, "PC402", " ".join(t[i:spans.get(i + 1, i + 1) + 1]))
        elif name != "io/snapshot/observations.h":
            if LABEL.match(word):
                yield site(i, "PC403", "duplicate observation label " + word)
            if word in {"add", "value"} and t[i + 1] == "(" and t[i - 1] not in {".", "->"}:
                args = t[i + 2:spans.get(i + 1, i + 1)]
                if not any(LABEL.match(arg) for arg in args):
                    yield site(i, "PC403", word + "(" + " ".join(args) + ")")
            if word == "observations" and t[i + 1:i + 6] == [".", "visit", "<", "observation_group", "::"]:
                groups.append(t[i + 6])
    if name in WRITERS and ("Snapshot_Observations" in t or "observations.h" in source and "visit" in t):
        if groups != ["metabolism", "expression", "adaptation"]:
            pos = t.index("Snapshot_Observations") if "Snapshot_Observations" in t else 0
            yield site(pos, "PC403", "missing, repeated or reordered observation group")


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


def check_wiring(root):
    """Every inventory member must participate in the live scheduler, including restart."""
    path = Path("src/core/simulation")
    inventory = (root / path / "intracellular/state/owners.h").read_text()
    calls = {
        "intracellular/state/resident.h": ("seed", "divide", "relocate", "checkpoint"),
        "population/phenotype/cycle/type_change.h": ("change_type",),
        "population/output/restart/checkpoint.cpp": ("check_format",),
        "population/output/capture/snapshot.cpp": ("capture",),
        "population/storage/column_setup.h": ("allocate",),
    }
    for member in re.findall(r"&\s*chemistry_state\s*::\s*(\w+)", code(inventory)):
        for name, operations in calls.items():
            source = code((root / path / name).read_text())
            for operation in operations:
                pattern = rf"\bpersistent\s*\.\s*{member}\s*\.\s*{operation}\s*\("
                matches = list(re.finditer(pattern, source))
                if len(matches) != 1:
                    line = source.count("\n", 0, matches[-1].start()) + 1 if matches else 1
                    yield diagnostic(path / name, line, "PC402", f"expected one delegation to {member}.{operation}, found {len(matches)}")
