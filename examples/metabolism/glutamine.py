"""Read untreated human HCT116 13C-MFA flux ratios from Gaglio et al. 2020.

Source: Gaglio et al., Cancer & Metabolism 8, 13 (2020), DOI
10.1186/s40170-020-00227-4, Additional file 2 (MOESM2.xlsx), sheet Sheet1.
The workbook gives untreated and drug-treated A549 and HCT116 fluxes from
[U-13C6]glucose and [U-13C5]glutamine tracers plus measured extracellular fluxes.
The workbook does not state absolute flux units, so this check reports only
dimensionless ratios and uses no absolute rate; confirm units with the authors'
figure or methods before fitting rates. Treated and A549 rows are retained in
the CSV as external evidence but excluded from untreated HCT116 extraction.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLUXES = Path(__file__).with_name("gaglio_2020_fluxes.csv")
HAO_FLUXES = Path(__file__).with_name("hao_2016_hct116_glutamine.csv")
EVIDENCE = Path(__file__).with_name("glutamine_evidence.csv")
HAO_DOI = "10.1038/ncomms11971"
SOURCE_DOI = "10.1186/s40170-020-00227-4"
SOURCE_FILE = "MOESM2.xlsx"
CONDITION = "HCT116 control"


def load_hct116_control(path: Path = FLUXES) -> dict[str, dict]:
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["condition"] != CONDITION:
                continue
            rows[row["reaction"]] = {
                "flux": None if row["flux"] == "" else float(row["flux"]),
                "lower_bound": None if row["lower_bound"] == "" else float(row["lower_bound"]),
                "upper_bound": None if row["upper_bound"] == "" else float(row["upper_bound"]),
            }
    return rows


def biomass_row(rows: dict[str, dict]) -> dict:
    matches = [value for name, value in rows.items() if name.endswith("-> Biomass")]
    if len(matches) != 1:
        raise ValueError("Expected exactly one biomass reaction")
    return matches[0]


def summarize(path: Path = FLUXES) -> dict:
    rows = load_hct116_control(path)
    glucose = rows["GLC.E -> GLC.C"]["flux"]
    lactate = rows["LAC -> LAC.E"]["flux"]
    glutamine = rows["GLN.E -> GLN"]["flux"]
    glutaminolysis = rows["GLN <-> GLU"]["flux"]
    glutamate_export = rows["GLU -> GLU.E"]["flux"]
    biomass = biomass_row(rows)["flux"]
    biomass_name = next(name for name in rows if name.endswith("-> Biomass"))
    glutamine_biomass_coefficient = 48.3
    return {
        "source": {"doi": SOURCE_DOI, "file": SOURCE_FILE, "condition": CONDITION,
                   "units": "unstated in workbook; ratios only"},
        "fluxes": {
            "glucose_uptake": glucose,
            "lactate_export": lactate,
            "glutamine_uptake": glutamine,
            "glutaminolysis": glutaminolysis,
            "glutamate_export": glutamate_export,
            "biomass": biomass,
            "biomass_reaction": biomass_name,
        },
        "ratios": {
            "lactate_per_glucose": lactate / glucose,
            "glutamine_per_glucose": glutamine / glucose,
            "glutaminolysis_per_glutamine": glutaminolysis / glutamine,
            "glutamate_export_per_glutamine": glutamate_export / glutamine,
            "glutamate_export_per_glutaminolysis": glutamate_export / glutaminolysis,
            "biomass_glutamine_per_uptake": glutamine_biomass_coefficient * biomass / glutamine,
        },
        "checks": {
            "glycolytic_carbon_recovery_fraction": 3 * lactate / (6 * glucose),
            "glutamine_to_glutamate_fraction": glutaminolysis / glutamine,
        },
        "hao_2016": summarize_hao_2016(),
        "evidence": load_evidence(),
        "literature_pass": {
            "status": "closed",
            "absolute_flux_units": "unresolved for Gaglio 2020 MOESM2 (workbook units unstated); Hao 2016 gives absolute fmol/cell/h only at one 2 mM concentration",
            "stopping_rule": "Original methods, supplement, and deposited data checked; retain supported ratios, mark absolute flux units unresolved, and do not reopen unless a specific new measurement could change a pending modeling decision.",
            "decision": "No engine glutamine kinetic parameter or absolute flux is promoted from this pass.",
        },
    }


def load_evidence(path: Path = EVIDENCE) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def load_hao_2016(path: Path = HAO_FLUXES) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows.append({
                "cell_line": row["cell_line"],
                "genotype": row["genotype"],
                "condition": row["condition"],
                "initial_glutamine_mM": float(row["initial_glutamine_mM"]),
                "duration_h": float(row["duration_h"]),
                "value": float(row["value"]),
                "units": row["units"],
                "source": row["source"],
                "notes": row["notes"],
            })
    return rows


def summarize_hao_2016(path: Path = HAO_FLUXES) -> dict:
    rows = load_hao_2016(path)
    return {
        "source": {"doi": HAO_DOI, "figure": "Fig. 7a", "file": path.name,
                   "assay": "1e6 cells, T25, 2 mM [U-13C5]glutamine, 24 h, GC-MS leftover medium",
                   "unit_note": "nmol/h per million cells equals fmol/cell/h"},
        "rows": rows,
        "isogenic_ratio_mutant_over_wt": next(
            row["value"] for row in rows if row["genotype"] == "PIK3CA_mutant"
        ) / next(row["value"] for row in rows if row["genotype"] == "PIK3CA_WT"),
        "parental_context": "HCT116 parental line carries heterozygous PIK3CA H1047R; mutant clone matches parental genotype",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/metabolism/gaglio-glutamine.json")
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
