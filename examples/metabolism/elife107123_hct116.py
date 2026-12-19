"""Frozen HCT116 lactate/glucose ratio comparison to eLife Figure 3S1B."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORKBOOK = ROOT / "output/tumor-biology/sources/elife107123/fig3s1-data3.xlsx"
FREEZE = Path(__file__).with_name("elife107123_freeze.json")
DEFAULT_OUTPUT = ROOT / "output/tumor-biology/sources/elife107123/hct116_comparison.json"
SHEET = "B"
TARGETS = {
    "+serine": ("B7", "C7", "D7"),
    "-serine": ("E7", "F7", "G7"),
}


def read_sheet_b(path: Path = WORKBOOK) -> dict:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as archive:
        shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        shared = ["".join(node.text or "" for node in item.iter(ns + "t"))
                  for item in shared_root.findall(ns + "si")]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relmap = {item.attrib["Id"]: item.attrib["Target"] for item in rels}
        sheet = next(item for item in workbook.findall(".//" + ns + "sheet")
                     if item.attrib["name"] == SHEET)
        target = relmap[sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
        sheet_path = target if target.startswith("xl/") else "xl/" + target.lstrip("/")
        root = ET.fromstring(archive.read(sheet_path))
        cells = {}
        for cell in root.findall(".//" + ns + "sheetData/" + ns + "row/" + ns + "c"):
            value = cell.find(ns + "v")
            if value is None:
                continue
            text = value.text or ""
            if cell.attrib.get("t") == "s":
                text = shared[int(text)]
            cells[cell.attrib["r"]] = {"value": text, "type": cell.attrib.get("t", "n")}
        merge = root.find(ns + "mergeCells")
        merges = [item.attrib["ref"] for item in merge] if merge is not None else []
    return {"cells": cells, "merges": merges}


def parse_values(data: dict, freeze: dict) -> dict:
    cells = data["cells"]
    row_label = cells.get("A7", {}).get("value")
    headers = {"+serine": cells.get("B1", {}).get("value"),
               "-serine": cells.get("E1", {}).get("value")}
    rejects = []
    if row_label != "HCT116":
        rejects.append(f"row A7 label mismatch: {row_label!r}")
    if "B1:D1" not in data["merges"] or "E1:G1" not in data["merges"]:
        rejects.append("merged treatment headers B1:D1 / E1:G1 not verified")
    if headers != {"+serine": "+serine", "-serine": "-serine"}:
        rejects.append(f"treatment headers mismatch: {headers}")

    conditions = {}
    for condition, refs in TARGETS.items():
        values = []
        raw = {}
        for ref in refs:
            cell = cells.get(ref, {})
            raw[ref] = cell
            numeric = None
            if cell.get("type", "n") == "n" and cell.get("value") is not None:
                try:
                    candidate = float(cell["value"])
                    if math.isfinite(candidate):
                        numeric = candidate
                except ValueError:
                    numeric = None
            if numeric is None or numeric <= 0:
                rejects.append(f"{condition} {ref} invalid/nonpositive/nonfinite")
            else:
                values.append(numeric)
        conditions[condition] = {
            "cells": refs,
            "raw": raw,
            "values": values,
            "n": len(values),
            "mean": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        }

    prediction = freeze["existing_hct116_predictions"]
    model = prediction["model"]
    comparator = prediction["simpler_comparator"]
    tolerance_rule = freeze["tolerance"]["rule"]
    results = {}
    passes = []
    for condition, item in conditions.items():
        if item["mean"] is None or item["sample_sd"] is None:
            results[condition] = {"eligible": False, "reason": "missing/invalid replicates"}
            passes.append(False)
            continue
        tolerance = 2.0 * item["sample_sd"]
        model_error = abs(model - item["mean"])
        comparator_error = abs(comparator - item["mean"])
        condition_pass = model_error <= tolerance and model_error < comparator_error
        results[condition] = {
            "eligible": True,
            "mean": item["mean"],
            "sample_sd": item["sample_sd"],
            "n": item["n"],
            "tolerance_2sd": tolerance,
            "model": model,
            "model_minus_observed": model - item["mean"],
            "model_absolute_error": model_error,
            "simpler_comparator": comparator,
            "comparator_absolute_error": comparator_error,
            "model_beats_comparator": model_error < comparator_error,
            "passes_frozen_condition": condition_pass,
        }
        passes.append(condition_pass)
    condition_difference = None
    if conditions["-serine"]["mean"] is not None and conditions["+serine"]["mean"] is not None:
        condition_difference = conditions["-serine"]["mean"] - conditions["+serine"]["mean"]
    return {
        "source": freeze["source"],
        "assay_metadata": freeze["assay_metadata"],
        "eligibility": freeze["eligibility"],
        "checks": {
            "row_label": row_label,
            "treatment_headers": headers,
            "merges": data["merges"],
            "rejects": rejects,
            "eligible": not rejects,
        },
        "conditions": conditions,
        "comparison": results,
        "condition_difference_minus_serine_minus_plus_serine": condition_difference,
        "tolerance": freeze["tolerance"],
        "overall_pass": bool(passes) and all(passes) and not rejects,
        "decision": (
            "Independent eLife HCT116 72 h assay transfer: pass only if both +/-serine means meet 2-SD tolerance and beat stoichiometric comparator 2.0; otherwise preserve failure; no refit or engine promotion."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    result = parse_values(read_sheet_b(args.workbook), freeze)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
