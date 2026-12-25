"""PC002. Check schema declarations against wire history and both generated adapters."""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

from .generate_flatbuffers import CPP, PYTHON, ROOT, SCALARS, model_tables, read_contract

BASELINE = Path("src/schema/wire-baseline.txt")
REGENERATE = "Run make flatbuffers and commit both generated directories."


def fail(location, reason, fix=REGENERATE):
    raise ValueError(f"{location}: PC002 {reason}\nFix: {fix}")


def git(*args):
    try:
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def base_wire(ref):
    # The checked-in pre-rollout inventory is also the floor in source archives
    # and shallow checkouts. CI fetches history to protect subsequent additions.
    if not ref:
        return {}
    commit = git("merge-base", "HEAD", ref) or git("rev-parse", "--verify", f"{ref}^{{commit}}")
    if not commit:
        return {}
    paths = git("ls-tree", "-r", "--name-only", commit, "src/schema").splitlines()
    sources = {path: git("show", f"{commit}:{path}") for path in paths if path.endswith(".fbs")}
    wire = {}
    read_contract(sources, wire=wire)
    return wire


def check_wire(previous, wire, locations):
    for table, slots in previous.items():
        if table not in wire:
            fail(f"{BASELINE}:1", f"removed wire table {table}", f"Restore table {table} and its slots.")
        for index, expected in enumerate(slots):
            current = wire[table]
            actual = current[index] if index < len(current) else "<removed>"
            if actual != expected:
                key = actual.split(":")[0]
                fail(
                    locations.get((table, key), locations[table]),
                    f"{table} wire slot {index} expected {expected}, found {actual}",
                    "Restore the original slot and presence attributes. Append new fields at the end.",
                )
        for slot in wire[table][len(slots) :]:
            if {"required", "mandatory"} & set(slot.split(":")[2:]):
                fail(
                    locations[table, slot.split(":")[0]],
                    f"{table}.{slot} rejects old buffers",
                    "Append an optional field and handle omission during preparation.",
                )


def reachable(tables, root):
    pending = [root]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in tables:
            continue
        seen.add(name)
        pending.extend(kind.strip("[]") for kind in tables[name].values())
    return seen


def check_adapters(contract, locations, metadata, headers, yaml):
    tables, _, choices, required, _, presence, legacy = contract
    reflected = {
        name: re.findall(r'"(\w+)"', fields)
        for name, fields in re.findall(r"struct (\w+)::Traits \{.*?field_names = \{(.*?)\};", headers, re.S)
    }
    visitors = dict(re.findall(r"void visit\((\w+)T& object, Reader& read\)\n\{(.*?)\n\}", yaml, re.S))
    ordinary = set(model_tables(tables))
    active = {}
    for name, fields in tables.items():
        active[name] = {k: v for k, v in fields.items() if (name, k) not in legacy}
        slots = reflected.get(name, [])
        for index, key in enumerate(fields):
            if index >= len(slots) or slots[index] != key:
                fail(
                    locations[name, key], f"{name}.{key} missing or misplaced at C++ reflection slot {index}"
                )
        if name not in reflected or len(slots) != len(fields):
            fail(locations[name], f"{name} C++ reflection slots differ from schema")
        if name in ordinary and name not in visitors:
            fail(locations[name], f"missing YAML visitor for {name}")
        expected = [f"constexpr auto& keys = {name}::Traits::field_names;"]
        for index, (key, kind) in enumerate(fields.items()):
            field = name, key
            child = kind.strip("[]")
            if child not in tables and child not in SCALARS and child != "string":
                fail(
                    locations[field],
                    f"{name}.{key} unsupported type {kind}",
                    "Use a declared table or a scalar supported by both readers.",
                )
            if field in legacy:
                continue
            if metadata["FIELDS"].get(name, {}).get(key) != kind:
                fail(locations[field], f"{name}.{key} missing or mistyped in Python metadata")
            if metadata["CHOICES"].get(field) != choices.get(field) or (
                (field in metadata["REQUIRED"]) != (field in required)
            ):
                fail(locations[field], f"{name}.{key} Python required/allowed constraints differ")
            if name in ordinary:
                prefix = f"object.{key}_present = " if key in presence.get(name, ()) else ""
                statement = f"{prefix}read(keys[{index}], object.{key});"
                if statement not in visitors[name]:
                    fail(locations[field], f"{name}.{key} YAML visitor must use {statement}")
                expected.append(statement)
        if name in ordinary and visitors[name].split() != " ".join(expected).split():
            fail(locations[name], f"{name} YAML visitor has unexpected statements")
    if set(visitors) != ordinary or reflected.keys() != tables.keys():
        fail(f"{CPP}/yaml_generated.h:1", "unexpected visitor or reflected table")
    if metadata != dict(FIELDS=active, CHOICES=choices, REQUIRED=required):
        fail(f"{PYTHON}/_contract.py:1", "unexpected Python contract entries")


def check_witnesses(tables, baseline, locations, covered):
    for name in sorted(reachable(tables, "Model")):
        for key in list(tables[name])[len(baseline.get(name, ())) :]:
            if (name, key) not in covered:
                fail(
                    locations[name, key],
                    f"{name}.{key} has no native preparation case",
                    "Add a valid model using this field in tests/fixtures/schema/*.yaml.",
                )


def check():
    for path in git("ls-files", "--cached", "--others", "--exclude-standard", "*.fbs").splitlines():
        if Path(path).parent != Path("src/schema"):
            fail(f"{path}:1", "misplaced schema", "Move the declaration into src/schema/*.fbs.")
    locations, wire = {}, {}
    contract = read_contract(locations=locations, wire=wire)
    try:
        inventory = (ROOT / BASELINE).read_text().strip()
    except OSError:
        fail(f"{BASELINE}:1", "missing field list", "Restore src/schema/wire-baseline.txt from Git.")
    baseline = {name: slots for name, *slots in map(str.split, inventory.splitlines())}
    if not baseline or "Model" not in baseline:
        fail(f"{BASELINE}:1", "incomplete wire inventory", "Restore the original tracked inventory.")
    branch = os.getenv("GITHUB_BASE_REF")
    revision = "origin/" + branch if branch else "HEAD"
    original = git("show", f"{revision}:{BASELINE}")
    if original and original != inventory:
        fail(f"{BASELINE}:1", "the original field list changed",
             "Restore wire-baseline.txt and cover new model fields in tests/fixtures/schema/*.yaml.")
    check_wire(baseline, wire, locations)
    ref = os.getenv("PHYSICELL_SCHEMA_BASE")
    if not ref and branch and original:
        ref = revision
    check_wire(base_wire(ref or "HEAD"), wire, locations)
    path = PYTHON / "_contract.py"
    try:
        tree = ast.parse((ROOT / path).read_text())
        metadata = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body}
    except (OSError, SyntaxError, ValueError, AttributeError):
        fail(f"{path}:1", "missing or malformed Python metadata")
    if not {"FIELDS", "REQUIRED", "CHOICES"} <= metadata.keys():
        fail(f"{path}:1", "incomplete Python metadata")
    if not (ROOT / CPP / "yaml_generated.h").exists():
        fail(f"{CPP}/yaml_generated.h:1", "missing YAML visitors")
    headers = "\n".join(path.read_text() for path in (ROOT / CPP).glob("*_generated.h"))
    check_adapters(contract, locations, metadata, headers, (ROOT / CPP / "yaml_generated.h").read_text())
    return contract, locations, baseline


if __name__ == "__main__":
    try:
        check()
    except ValueError as error:
        sys.exit(str(error))
