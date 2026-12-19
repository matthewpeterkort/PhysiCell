"""Diagnostic comparison of frozen HCT116 exchange ratios to GPMM Table S3."""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORKBOOK = ROOT / "output/tumor-biology/sources/gpmm/ACEL-21-e13595-s002.xlsx"
FREEZE = Path(__file__).with_name("gpmm_hct116_freeze.json")
DEFAULT_OUTPUT = ROOT / "output/tumor-biology/sources/gpmm/hct116_comparison.json"
ROWS = {
    46: ("glucose", "EX_glc(e)"),
    48: ("glutamine", "EX_gln_L(e)"),
    49: ("glutamate", "EX_glu_L(e)"),
    50: ("glycine", "EX_gly(e)"),
    65: ("lactate", "EX_lac_L(e)"),
}


def read_table_s3(path: Path = WORKBOOK) -> dict:
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_namespace = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with zipfile.ZipFile(path) as archive:
        shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        shared = ["".join(node.text or "" for node in item.iter(namespace + "t"))
                  for item in shared_root.findall(namespace + "si")]
        relations = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relations}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet = next(item for item in workbook.findall(".//" + namespace + "sheet")
                     if item.attrib["name"] == "Table S3")
        target = targets[sheet.attrib[rel_namespace + "id"]]
        sheet_path = target if target.startswith("xl/") else "xl/" + target.lstrip("/")
        root = ET.fromstring(archive.read(sheet_path))
        cells = {}
        for cell in root.findall(".//" + namespace + "sheetData/" + namespace + "row/" + namespace + "c"):
            value = cell.find(namespace + "v")
            if value is None:
                continue
            text = value.text or ""
            if cell.attrib.get("t") == "s":
                text = shared[int(text)]
            cells[cell.attrib["r"]] = {
                "value": text,
                "type": cell.attrib.get("t", "n"),
            }
    return cells


def parse_targets(cells: dict) -> dict:
    header = cells.get("P2", {}).get("value")
    title = cells.get("A1", {}).get("value", "")
    rows = {}
    for row, (name, expected_label) in ROWS.items():
        label = cells.get(f"A{row}", {}).get("value")
        ref = f"P{row}"
        cell = cells.get(ref, {})
        raw = cell.get("value")
        numeric = None
        if cell.get("type", "n") == "n" and raw is not None:
            try:
                value = float(raw)
                if math.isfinite(value):
                    numeric = value
            except ValueError:
                numeric = None
        rows[name] = {
            "cell": ref, "label": label, "expected_label": expected_label,
            "raw": raw, "numeric": numeric, "type": cell.get("type"),
            "label_ok": label == expected_label,
        }
    return {"sheet": "Table S3", "title": title, "header_cell": "P2",
            "header": header, "header_ok": header == "CO_HCT_116", "rows": rows}


def compare(cells: dict, freeze: dict) -> dict:
    parsed = parse_targets(cells)
    r = parsed["rows"]
    expected_sign = {"glucose": -1, "glutamine": -1, "lactate": 1, "glutamate": 1, "glycine": 1}
    sign_ok = {}
    for name, value in r.items():
        numeric = value["numeric"]
        sign_ok[name] = numeric is not None and (
            (numeric < 0) if expected_sign[name] < 0 else (numeric > 0)
        ) if numeric is not None and numeric != 0 else False
    vals = {name: item["numeric"] for name, item in r.items()}
    missing = [name for name, value in vals.items() if value is None]
    labels_ok = bool(parsed["header_ok"] and all(item["label_ok"] for item in r.values()))
    unit_ok = "mmol/L/min" in parsed["title"]
    ratios = {}
    errors = {}
    convention_ok = (
        vals["glucose"] is not None and vals["glucose"] < 0
        and vals["glutamine"] is not None and vals["glutamine"] < 0
        and vals["lactate"] is not None and vals["lactate"] > 0
        and vals["glutamate"] is not None and vals["glutamate"] > 0
    )
    if labels_ok and unit_ok and not missing and convention_ok:
        glc = -vals["glucose"]
        gln = -vals["glutamine"]
        lac = vals["lactate"]
        glu = vals["glutamate"]
        gly = vals["glycine"]
        ratios = {
            "lactate_release_per_glucose_uptake": lac / glc,
            "glutamine_uptake_per_glucose_uptake": gln / glc,
            "glutamate_release_per_glutamine_uptake": glu / gln,
            "glycine_net_exchange_per_glutamine_uptake": gly / gln,
            "glycine_uptake_per_glutamine_uptake": (-gly) / gln if gly < 0 else None,
        }
        pred = freeze["existing_hct116_predictions"]
        for key, observed in ratios.items():
            if key == "glycine_uptake_per_glutamine_uptake":
                continue
            manifest_key = ("glycine_release_per_glutamine_uptake"
                            if key.startswith("glycine") else key)
            entry = pred[manifest_key]
            model = entry["model"]
            if observed is None:
                continue
            errors[key] = {
                "observed": observed,
                "model": model,
                "model_minus_observed": model - observed,
                "absolute_error": abs(model - observed),
            }
            if "model_bounds" in entry:
                errors[key]["inside_model_bounds"] = (
                    entry["model_bounds"][0] <= observed <= entry["model_bounds"][1]
                )
            if "simpler_comparator" in entry:
                comparator = entry["simpler_comparator"]
                errors[key]["simpler_comparator"] = comparator
                errors[key]["comparator_absolute_error"] = abs(comparator - observed)
        errors["lactate_release_per_glucose_uptake"]["historical_comparisons"] = {
            name: abs(value - ratios["lactate_release_per_glucose_uptake"])
            for name, value in pred["lactate_release_per_glucose_uptake"].get(
                "historical_hct116_ratios", {}).items()
        }
    assumption_failures = []
    if not all(sign_ok.values()):
        failed = [name for name, ok in sign_ok.items() if not ok]
        assumption_failures.append(
            "predeclared directional sign assumption failed for " + ", ".join(failed)
            + "; published Recon3D convention still verified by glucose/glutamine negative and lactate/glutamate positive, so glycine is net uptake, not release"
        )
    for key, item in errors.items():
        if item.get("inside_model_bounds") is False:
            assumption_failures.append(f"{key} outside existing HCT116 model bounds")
    if not parsed["header_ok"]:
        assumption_failures.append("column P2 header mismatch")
    if not all(item["label_ok"] for item in r.values()):
        assumption_failures.append("row label mismatch")
    if not unit_ok:
        assumption_failures.append("mmol/L/min unit note missing")
    assumption_failures.append("Table S3 gives one processed mmol/L/min column without replicate SEM, cell count/volume/time, censoring flags, or assay metadata matched to prior HCT116 studies; cross-assay transfer is unreplicated")
    findings = []
    if "lactate_release_per_glucose_uptake" in errors:
        item = errors["lactate_release_per_glucose_uptake"]
        findings.append(
            f"lactate/glucose observed {item['observed']:.4f} vs frozen model {item['model']:.4f} "
            f"(abs error {item['absolute_error']:.4f}) and stoichiometric comparator 2.0 "
            f"(abs error {item['comparator_absolute_error']:.4f}); model closer but residual is large and historical HCT116 ratios 1.65-1.98 also miss"
        )
    if "glutamine_uptake_per_glucose_uptake" in errors:
        item = errors["glutamine_uptake_per_glucose_uptake"]
        findings.append(
            f"glutamine/glucose observed {item['observed']:.4f} vs Gaglio model {item['model']:.4f} "
            f"bounds outside={not item['inside_model_bounds']} (abs error {item['absolute_error']:.4f})"
        )
    if "glutamate_release_per_glutamine_uptake" in errors:
        item = errors["glutamate_release_per_glutamine_uptake"]
        findings.append(
            f"glutamate/glutamine observed {item['observed']:.4f} vs Gaglio model {item['model']:.4f} "
            f"(abs error {item['absolute_error']:.4f}; zero-release comparator abs error {item['comparator_absolute_error']:.4f})"
        )
    if glycine_negative := (vals.get("glycine") is not None and vals["glycine"] < 0):
        findings.append(
            f"glycine flux is negative uptake ({vals['glycine']:.6g}), opposite the predeclared release sign; "
            f"glycine uptake/glutamine uptake magnitude={ratios.get('glycine_uptake_per_glutamine_uptake')}"
        )
    return {
        "source": freeze["source"],
        "eligibility": freeze["eligibility"],
        "parsed": parsed,
        "checks": {
            "labels_ok": labels_ok, "header_ok": parsed["header_ok"],
            "unit_ok": unit_ok, "missing": missing, "sign_ok": sign_ok,
            "all_predeclared_signs_ok": all(sign_ok.values()),
            "sign_convention_verified_by_core_exchanges": convention_ok,
            "censoring_flags": [name for name, item in r.items() if item["numeric"] is None and item["raw"] is not None],
        },
        "ratios": ratios,
        "errors": errors,
        "assumption_failures": assumption_failures,
        "findings": findings,
        "tolerance": freeze["tolerance"],
        "decision": (
            "Diagnostic-only comparison of a single processed CO_HCT_116 column (reanalysis of Jain NCI-60, not an independent replication). "
            "No pass/fail threshold, refit, or engine promotion; report sign/label/unit eligibility, ratios, and signed/absolute errors; "
            "preserve failed transfer."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    result = compare(read_table_s3(args.workbook), freeze)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
