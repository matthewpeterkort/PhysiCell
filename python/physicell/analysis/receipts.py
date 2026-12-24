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
    tables = receipt.get("tables", {})
    if receipt.get("tables_version") == 2:
        actual = {path.name for path in folder.glob("*.csv") if path.name != "predictions.csv"}
        if set(tables) != actual:
            raise ValueError(f"Changed case table inventory at {folder}")
        allowed = actual
    else:
        allowed = {"reconciliation.csv", "material.csv", "bath.csv"}
    for name, checksum in tables.items():
        if name not in allowed or fingerprint(folder / name) != checksum:
            raise ValueError(f"Changed {name} at {folder}")
    return receipt
