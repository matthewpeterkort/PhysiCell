"""Read ordinary YAML mappings and keep source positions outside the model data."""

from pathlib import Path

import yaml

from .profiles import name


class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate input key near {node.start_mark}")
        return result


def input_location(path):
    filename, marker, record = str(path).rpartition("#")
    if marker and Path(filename).suffix in (".yaml", ".yml") and not Path(path).is_file():
        if not record:
            raise ValueError(f"Missing YAML record in {path}")
        return Path(filename), record
    return Path(path), None


def resolve_input(path):
    filename, record = input_location(path)
    filename = filename.resolve(strict=True)
    return filename, f"{filename}#{record}" if record is not None else filename


def _entry(mapping, node, key):
    for (label, value), (_, child) in zip(mapping.items(), node.value, strict=True):
        if label == key:
            return value, child
    raise KeyError(key)


def read_input(path, *, nodes=None, shared=None, whole=False):
    filename, record = input_location(path)
    with filename.open(encoding="utf-8") as stream:
        loader = _Loader(stream)
        try:
            root = loader.get_single_node()
            data = loader.construct_document(root) if root else None
            if not isinstance(data, dict):
                raise ValueError(f"Expected a mapping in {path}")
            if whole:
                if record is not None:
                    raise ValueError("Pass a whole YAML file to validate every record")
                return data
            if shared is not None:
                for key in shared:
                    shared[key] = data.get(key, shared[key])
            if record is None:
                record = data.get("default_record")
            if record is not None:
                try:
                    if record not in data and "records" in data:
                        data, root = _entry(data, root, "records")
                        if not isinstance(data, dict):
                            raise ValueError(f"Expected named records in {filename}")
                    data, root = _entry(data, root, record)
                except KeyError as error:
                    raise ValueError(f"Unknown YAML record {record!r} in {filename}") from error
                if not isinstance(data, dict):
                    raise ValueError(f"Expected a mapping at {path}")
            if nodes is not None:
                # A profile may be inline in a study or stand alone in a file.
                nodes[id(data)] = root
                for (key, value), (_, node) in zip(data.items(), root.value, strict=True):
                    if isinstance(value, dict):
                        nodes[id(value)] = node
                    elif key in ("additional_profiles", "profiles") and isinstance(value, list):
                        for entry, item in zip(value, node.value, strict=True):
                            if isinstance(entry, dict):
                                nodes[id(entry)] = item
            return data
        finally:
            loader.dispose()


def profile_lines(data, nodes):
    root = nodes.get(id(data)) if nodes else None
    if root is None:
        return {}
    lines = {"": root.start_mark.line + 1}

    def visit(value, node, path):
        if isinstance(value, dict):
            for (key, child), (label, subnode) in zip(value.items(), node.value, strict=True):
                destination = f"{path}/{key}"
                lines[destination] = label.start_mark.line + 1
                visit(child, subnode, destination)
        elif isinstance(value, list):
            for index, (entry, item) in enumerate(zip(value, node.value, strict=True)):
                destination = f"{path}/{name(entry) or index}"
                lines[destination] = item.start_mark.line + 1
                visit(entry, item, destination)

    for (key, value), (_, node) in zip(data.items(), root.value, strict=True):
        if key in ("settings", "parameters"):
            visit(value, node, "" if key == "settings" else "parameters")
    return lines
