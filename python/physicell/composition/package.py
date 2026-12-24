"""Separate inline study inputs while keeping plate and data paths rooted beside the original."""

import re
from pathlib import Path

import yaml

from .sources import read_input


def split_study(source, *, name="split"):
    """Write a new sibling manifest and a dedicated directory of its inline inputs."""
    from ..study import WellStudy

    source = Path(source).resolve(strict=True)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Use a simple name for the new study")
    entry = source.with_name(f"{name}.yaml")
    directory = source.with_name(f"{name}.profiles")
    if entry.exists() or directory.exists():
        raise FileExistsError(f"Choose an unused study name beside {source}")
    WellStudy.from_yaml(source)
    shared = {"plates": {}, "environment": None, "numerics": None, "pathways": None}
    manifest = read_input(source, shared=shared)
    for section, value in shared.items():
        if value is not None and (section != "plates" or value):
            manifest.setdefault(section, value)
    parts = {}

    def separate(path, value):
        if isinstance(value, str):
            return value
        parts[path] = value
        return (Path(directory.name) / path).as_posix()

    for role in ("cell", "compound", "condition", "protocol", "observation"):
        manifest[role] = separate(f"{role}/base.yaml", manifest[role])
    for i, profile in enumerate(manifest.get("additional_profiles", ())):
        if isinstance(profile, str):
            continue
        label = re.sub(r"[^A-Za-z0-9_-]+", "-", profile["name"]).strip("-") or "module"
        manifest["additional_profiles"][i] = separate(f"modules/{i:03d}-{label}.yaml", profile)
    if not parts:
        raise ValueError(f"{source} already uses separate files")

    directory.mkdir()
    for path, value in parts.items():
        target = directory / path
        target.parent.mkdir(exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(value, stream, sort_keys=False, allow_unicode=True)
    with entry.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(manifest, stream, sort_keys=False, allow_unicode=True)
    return entry
