"""Merge named model records in declaration order and retain ownership of each edit."""

from collections.abc import Mapping
from copy import deepcopy
from graphlib import CycleError, TopologicalSorter


def name(row):
    return str(row.get("name", row.get("substrate", row.get("lesion_class", "")))) if isinstance(row, dict) else ""


def contracts(profiles):
    active, owners, dependencies = {}, {}, {}
    for index, profile in enumerate(profiles):
        key = profile.identity
        if not (profile.settings or profile.parameters or profile.exports or profile.imports or profile.requires):
            continue
        location = profile.location(index)
        if key in active:
            raise ValueError(f"Duplicate profile {key} at {active[key]} and {location}")
        active[key] = location
        dependencies[key] = set(profile.requires) | set(profile.imports.values())
        for path in profile.exports:
            if path in owners:
                raise ValueError(f"Two owners of {path}: {owners[path]} and {key}")
            owners[path] = key
    try:
        tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ValueError(f"Profile dependency cycle: {' -> '.join(exc.args[1])}") from exc
    seen = set()
    for profile in profiles:
        key = profile.identity
        missing = dependencies.get(key, set()) - seen
        if missing:
            raise ValueError(f"{key} requires earlier profiles {sorted(missing)}")
        for path, owner in profile.imports.items():
            if owners.get(path) != owner:
                raise ValueError(f"{key} imports {path} but {owner} does not export it")
        seen.add(key)


class Merge:
    def __init__(self):
        self.settings = {}
        self.records = {}
        self.changes = []
        self.owners = {}
        self.indices = {}
        self.sources = {}

    def location(self, path, source=None):
        if source is None:
            source = self.source
        if source not in self.sources:
            return source
        profile, index = self.sources[source]
        return profile.location(index, path)

    def origin(self, path):
        while path not in self.owners and path:
            path = path.rpartition("/")[0]
        return self.owners.get(path, "initial model")

    def replace(self, path, left, right):
        self.changes.append(dict(path=path, before=left, after=right,
                                 previous=self.location(path, self.origin(path)), source=self.location(path)))
        self.owners[path] = self.source
        for child in [p for p in self.owners if p.startswith(path + "/")]:
            del self.owners[child]
        if isinstance(left, (list, dict)):
            for child in [p for p in self.indices if p == path or p.startswith(path + "/")]:
                del self.indices[child]
        return deepcopy(right)

    def merge(self, left, right, path):
        if path in self.replaces:
            self.replaces.remove(path)
            return self.replace(path, left, right)
        if isinstance(left, dict) and isinstance(right, Mapping) and "parameter" not in left and "parameter" not in right:
            for key, value in right.items():
                child = f"{path}/{key}"
                if key in left and value is None and child in self.replaces:
                    self.replaces.remove(child)
                    self.replace(child, left.pop(key), None)
                elif key in left:
                    left[key] = self.merge(left[key], value, child)
                else:
                    left[key] = deepcopy(value)
                    self.owners[child] = self.source
        elif isinstance(left, list) and isinstance(right, list):
            if path.endswith("/proteins") and not right:
                return self.replace(path, left, [])
            if path not in self.indices:
                self.indices[path] = {name(row): i for i, row in enumerate(left)}
            index = self.indices[path]
            if "" in index or len(index) != len(left) or len({name(row) for row in right}) != len(right):
                raise ValueError(f"Ambiguous profile list at {path} in {self.source}")
            for row in right:
                label = name(row)
                if not label:
                    raise ValueError(f"Need named records to overlay {path}")
                child = f"{path}/{label}"
                if label in index:
                    i = index[label]
                    left[i] = self.merge(left[i], row, child)
                else:
                    index[label] = len(left)
                    left.append(deepcopy(row))
                    self.owners[child] = self.source
        elif path.endswith("/initial_fmol") and "/species/" in path:
            raise ValueError(f"Two initial amounts at {path}: {self.location(path, self.origin(path))} supplied {left!r}, "
                             f"{self.location(path)} supplied {right!r}. Declare an explicit replacement")
        elif left != right:
            raise ValueError(f"Conflicting settings at {path}: {self.location(path, self.origin(path))} supplied {left!r}, "
                             f"{self.location(path)} supplied {right!r}. Declare which profile replaces it")
        return left

    def add(self, profile, index):
        self.source = profile.location(index)
        self.sources[self.source] = profile, index
        self.replaces = set(profile.replaces)
        if len(self.replaces) != len(profile.replaces):
            raise ValueError(f"Duplicate replacement in {self.source}")
        self.merge(self.settings, profile.settings, "")
        for key, value in profile.parameters.items():
            path = f"parameters/{key}"
            if key in self.records:
                old = self.records[key]
                if path not in self.replaces or value.units != old.units:
                    raise ValueError(f"Conflicting parameter {key} requires explicit replacement in matching units: "
                                     f"{self.location(path, self.origin(path))} {old.values} {old.units}, "
                                     f"{self.location(path)} {value.values} {value.units}")
                self.replaces.remove(path)
                self.replace(path, old.values, value.values)
            self.records[key] = value
            self.owners[path] = self.source
        if self.replaces:
            raise ValueError(f"Unused replacements in {self.source}: {sorted(self.replaces)}")
        for path in profile.exports:
            node = self.settings
            for part in path.strip("/").split("/"):
                if isinstance(node, list):
                    node = next((row for row in node if name(row) == part), None)
                else:
                    node = node.get(part) if isinstance(node, dict) else None
                if node is None:
                    raise ValueError(f"Missing export {path} in {self.source}")
            if self.origin(path) != self.source:
                raise ValueError(f"{self.source} cannot export {path} owned by {self.origin(path)}")
