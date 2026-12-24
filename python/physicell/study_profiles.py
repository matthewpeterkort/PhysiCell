"""Versioned cell and compound inputs. Resolution has no access to comparison data."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import InitVar, asdict, dataclass, field
from typing import Any

from .composition.resolution import compose as compose
from .composition.sources import input_location, profile_lines
from .composition.sources import read_input as read_input
from .config_schema import validate_config
from .experiment_setup import environment_settings


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(path):
    filename, _ = input_location(path)
    with filename.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
        return sha.hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2) + "\n"


@dataclass(frozen=True, kw_only=True)
class Evidence:
    status: str
    source: str
    condition: str
    method: str
    uncertainty: str
    conversion: str

    def __post_init__(self):
        if self.status not in {"measured", "derived", "estimated", "transferred", "synthetic", "unknown"}:
            raise ValueError(f"Unrecognized evidence status {self.status}")
        if not all(isinstance(x, str) and x.strip() for x in asdict(self).values()):
            raise ValueError("Evidence requires source, condition, method, uncertainty and conversion")


@dataclass(frozen=True, kw_only=True)
class Measurement:
    quantity: str
    compartment: str
    units: str
    evidence: Evidence
    values: tuple[float, ...] = ()

    def __post_init__(self):
        if not self.quantity or not self.compartment or not self.units:
            raise ValueError("Specify quantity, compartment and units")
        if bool(self.values) == (self.evidence.status == "unknown"):
            raise ValueError("Unknown measurements must remain empty. All other measurements require values")
        if len(set(self.values)) != len(self.values) or any(
            isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in self.values
        ):
            raise ValueError("Supply distinct nonnegative values in native units")

    @classmethod
    def read(cls, row):
        return cls(**{**row, "evidence": Evidence(**row["evidence"]), "values": tuple(row.get("values", ()))})


@dataclass(frozen=True, kw_only=True)
class Profile:
    """A versioned fragment of ordinary model settings, with source records for its quantities."""

    name: str
    revision: str
    evidence: Evidence
    settings: Mapping[str, Any]
    parameters: Mapping[str, Measurement]
    replaces: tuple[str, ...] = ()

    scope: str = ""
    requires: tuple[str, ...] = ()
    exports: tuple[str, ...] = ()
    imports: Mapping[str, str] = field(default_factory=dict)
    origin: InitVar[str | None] = None

    @property
    def identity(self):
        return f"{self.scope}:{self.name}" if self.scope else self.name

    def location(self, index, path=""):
        line = getattr(self, "_lines", {}).get(path)
        suffix = f":{line}" if line is not None else ""
        return f"{self._origin or self.identity}{suffix} [profile {index}, {self.identity}@{self.revision}]"

    @classmethod
    def from_yaml(cls, path):
        nodes = {}
        data = read_input(path, nodes=nodes)
        return cls.read(data, source=str(path), nodes=nodes)

    @classmethod
    def read_reference(cls, root, reference):
        """Resolve a profile file or an inline profile in another experiment."""
        source = root / reference
        _, record = input_location(source)
        name = reference.rpartition("#")[0] if record is not None else reference
        checksum = fingerprint(source)
        return name, checksum, cls.from_yaml(source)

    @classmethod
    def read(cls, data, *, source=None, nodes=None):
        validate_config(data, "profile", source=source or "profile")
        fields = dict(data)
        if "environment" in fields:
            native = environment_settings(fields.pop("environment"))
            if overlap := fields["settings"].keys() & native.keys():
                raise ValueError(f"Environment and settings both define {', '.join(sorted(overlap))}")
            fields["settings"] = {**fields["settings"], **native}
        if "origin" in fields:
            raise ValueError("Profile origin is assigned by the loader")
        for key in ("replaces", "requires", "exports"):
            if not isinstance(fields.get(key, ()), (list, tuple)):
                raise ValueError(f"Profile {key} must be an ordered list")
            fields[key] = tuple(fields.get(key, ()))
        fields["evidence"] = Evidence(**data["evidence"])
        fields["parameters"] = {k: Measurement.read(v) for k, v in data.get("parameters", {}).items()}
        profile = cls(**fields, origin=source)
        object.__setattr__(profile, "_lines", profile_lines(data, nodes))
        return profile

    def __post_init__(self, origin):
        object.__setattr__(self, "_origin", origin)
        if not self.name or not self.revision:
            raise ValueError("A profile needs a name and independent revision")
        if any(not isinstance(group, (tuple, list)) for group in (self.requires, self.replaces, self.exports)):
            raise ValueError("Profile requires, replaces and exports must be ordered lists")
        if not isinstance(self.scope, str) or not isinstance(self.imports, Mapping):
            raise ValueError("Expected a scope name and a mapping of imports")
        if any(not isinstance(p, str) or not p.startswith("/") for p in (*self.exports, *self.imports)):
            raise ValueError("Use absolute setting paths for imports and exports")
        if any(not isinstance(p, str) or not p for p in (*self.requires, *self.imports.values())):
            raise ValueError("Profile dependencies need named owners")


def resolve_profiles(*profiles: Profile):
    """Yield every declared combination. Unknown evidence stays visible and cannot supply a value."""
    yield from compose(profiles, study=True)
