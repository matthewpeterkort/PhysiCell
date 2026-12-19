"""Summarize primary human HCT116 fatty-acid uptake/oxidation evidence."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

EVIDENCE = Path(__file__).with_name("fatty_acid_evidence.csv")


def load_evidence(path: Path = EVIDENCE) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def lin_depletion_flux_bound(n_cells: float, volume_mL: float,
                             concentration_uM: float = 100.0,
                             depleted_fraction: float = 0.90,
                             hours: float = 24.0) -> dict:
    if n_cells <= 0 or volume_mL <= 0 or hours <= 0:
        raise ValueError("cell count, volume, and time must be positive")
    if not (0.0 < depleted_fraction <= 1.0):
        raise ValueError("depleted fraction must be in (0, 1]")
    amount_nmol = concentration_uM * volume_mL * depleted_fraction
    fmol_per_cell_h = amount_nmol / n_cells / hours * 1e6
    return {
        "n_cells": n_cells,
        "volume_mL": volume_mL,
        "concentration_uM": concentration_uM,
        "depleted_fraction": depleted_fraction,
        "hours": hours,
        "depleted_amount_nmol": amount_nmol,
        "fmol_per_cell_h": fmol_per_cell_h,
        "note": "Lin 2024 reports >90% depletion of 100 uM BSA-palmitate over 24 h but not cell count or medium volume; this bound requires measured cell count and volume and is not a reported flux.",
    }


def lin_2024_method_audit() -> dict:
    return {
        "source": "PMC11016156 / DOI 10.1016/j.aca.2024.342511",
        "protocol": "HCT116 plated in high-glucose DMEM + 10% dialyzed FBS until 70% confluence; medium replaced with 100 uM BSA-[U-13C16]palmitate in DMEM + 10% dialyzed lipid-stripped FBS for 24 h; media/cells extracted for NMR.",
        "reported": ">90% palmitate depleted from medium; ~20% desaturated WT vs7% SCD1 KO; ~100 nmol lipid glycerol in 50 uL NMR tube (~2 mM); no free palmitate in cell extract; minor Krebs-cycle labeling.",
        "missing_for_flux": "cell count per dish, medium volume, plate format, and measured time course; 70% confluence alone does not determine cells/mL.",
        "decision": "Methods checked; no cell-normalized uptake or beta-oxidation flux can be computed from reported values.",
    }


def method_audits() -> dict:
    return {
        "Zaytseva 2015": {
            "source": "PMC4662462 / DOI 10.18632/oncotarget.3783",
            "reported": "HCT116 1.5e4 cells/well in XF96 plates, plated 24 h before assay, equilibrated 1 h; XF Palmitate-BSA FAO substrate assay per manufacturer; fluorescent palmitate uptake unchanged (data not shown).",
            "missing_for_flux": "medium volume, exact palmitate concentration/incubation time, and reported uptake/oxidation amounts; cell count alone is insufficient.",
        },
        "Itzenhauser 2026": {
            "source": "PMC13634124 / DOI 10.1111/jcmm.71393",
            "reported": "HCT116 4.5e5 cells/well in 6-well plates, low-glucose DMEM (100 mg/dL), 24 h adhesion, then oleate/BSA at indicated time points/concentrations; Seahorse 1.5e4 cells/well XFp; quantitative supernatant FFA/TG curves shown for HT29/Caco-2, not HCT116.",
            "missing_for_flux": "HCT116 well volume, supernatant FFA/TG data and matched viable-cell counts/times; no per-cell HCT116 uptake flux.",
        },
        "Giudetti 2026": {
            "source": "PMC13090646 / DOI 10.1016/j.mcpro.2026.101554",
            "reported": "HCT116 and HCT15 treated with 0.2 mM PA or OA/BSA for 24 h; viability in 96-well at 1e4 cells/well; Seahorse 1e4 cells/well XFp; proteomics n=6 biological replicates.",
            "missing_for_flux": "medium fatty-acid depletion or uptake/oxidation amounts and time course; no per-cell flux.",
        },
    }


def summarize(path: Path = EVIDENCE) -> dict:
    rows = load_evidence(path)
    studies = sorted({row["study"] for row in rows})
    return {
        "studies": studies,
        "cell_line": "HCT116",
        "rows": rows,
        "quantitative_rows": [row for row in rows if row["value"] != "qualitative"],
        "lin_2024_method_audit": lin_2024_method_audit(),
        "method_audits": method_audits(),
        "decision": (
            "Record evidence only; no absolute HCT116 per-cell fatty-acid uptake or "
            "oxidation flux is available with medium volume, cell count and time. "
            "No fatty-acid kinetics were fitted or promoted to the engine."
        ),
        "next_measurements": [
            "Pair cell-normalized medium palmitate/oleate depletion with cell count, volume and time.",
            "Quantify beta-oxidation products (13CO2, acyl-carnitine, TCA labeling) versus esterified lipid storage.",
            "Test a second human HCT116 condition (nutrient restriction, hypoxia or FAO inhibitor) before fitting.",
        ],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/fatty-acid-evidence.json"))
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
