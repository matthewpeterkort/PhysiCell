"""Validate the identity of a saved study and each case consumed by analysis."""

import json

from ..study_profiles import fingerprint


def check_study(path, expected=None):
    metadata = fingerprint(path)
    receipt = json.loads((path.parent / "complete.json").read_text(encoding="utf-8"))
    if metadata != receipt["study_sha256"] or (expected is not None and expected != metadata):
        raise ValueError(f"Study manifest changed after execution at {path}")
    return metadata


def check_case(root, case, expected, *, required=False):
    folder = root / case["path"]
    path = folder / "case.json"
    if not required and not path.exists():
        return None
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt["study_sha256"] != expected or receipt["performance"]["path"] != case["path"]:
        raise ValueError(f"Unmatched case receipt at {folder}")
    for name, checksum in receipt.get("tables", {}).items():
        if name not in ("reconciliation.csv", "material.csv", "bath.csv") or fingerprint(folder / name) != checksum:
            raise ValueError(f"Changed {name} at {folder}")
    return receipt
