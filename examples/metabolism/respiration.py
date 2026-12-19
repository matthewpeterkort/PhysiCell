"""Summarize HCT116 respiration/ATP evidence and a glucose-lactate-O2 bound."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

EVIDENCE = Path(__file__).with_name("respiration_evidence.csv")
O2_MOL_PER_CELL_S = 6.35e-17
O2_FMOL_PER_CELL_H = O2_MOL_PER_CELL_S * 3600.0 * 1e15
GLUCOSE_CARBONS = 6.0
LACTATE_CARBONS = 3.0


def load_evidence(path: Path = EVIDENCE) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def carbon_to_lactate_fraction(glucose_fmol_cell_h: float, lactate_fmol_cell_h: float) -> float:
    """Fraction of measured glucose carbon appearing as released lactate (max 1)."""
    return (LACTATE_CARBONS * lactate_fmol_cell_h) / (GLUCOSE_CARBONS * glucose_fmol_cell_h)


def stoichiometric_bound(glucose_fmol_cell_h: float, lactate_fmol_cell_h: float,
                         oxygen_fmol_cell_h: float = O2_FMOL_PER_CELL_H) -> dict:
    glycolytic_glucose = lactate_fmol_cell_h / 2.0
    residual_glucose = glucose_fmol_cell_h - glycolytic_glucose
    oxygen_for_residual_glucose = 6.0 * max(residual_glucose, 0.0)
    oxygen_gap = oxygen_fmol_cell_h - oxygen_for_residual_glucose
    return {
        "glucose_fmol_cell_h": glucose_fmol_cell_h,
        "lactate_fmol_cell_h": lactate_fmol_cell_h,
        "lactate_per_glucose": lactate_fmol_cell_h / glucose_fmol_cell_h,
        "glucose_carbon_to_lactate_fraction": carbon_to_lactate_fraction(
            glucose_fmol_cell_h, lactate_fmol_cell_h),
        "glycolytic_glucose_if_lactate_from_glucose": glycolytic_glucose,
        "residual_glucose_for_oxidation": residual_glucose,
        "o2_for_residual_glucose_if_fully_oxidized": oxygen_for_residual_glucose,
        "o2_max_fmol_cell_h": oxygen_fmol_cell_h,
        "o2_gap_fmol_cell_h": oxygen_gap,
        "o2_gap_fraction": oxygen_gap / oxygen_fmol_cell_h,
    }


def summarize(path: Path = EVIDENCE) -> dict:
    rows = load_evidence(path)
    conditions = {
        "Grassian 21%": stoichiometric_bound(302.2, 498.6),
        "Grassian 2%": stoichiometric_bound(752.4, 1416.0),
        "Barnes untreated 0 mM lactic acid": stoichiometric_bound(506.0, 995.6),
    }
    return {
        "studies": sorted({row["study"] for row in rows}),
        "o2_max_fmol_cell_h": O2_FMOL_PER_CELL_H,
        "conditions": conditions,
        "decision": (
            "Evidence matrix plus stoichiometric bound only. If all released lactate "
            "comes from glucose, residual glucose oxidation accounts for only part of "
            "Mao's oxygen consumption in the Barnes condition (and fails to balance "
            "Grassian 21%); glutamine/fatty-acid oxidation, lactate recycling or assay "
            "differences must supply the remainder. No ATP pool, P/O ratio or absolute "
            "ATP production rate is measured, so no ATP coupling parameter is fitted or "
            "promoted to the engine."
        ),
        "next_measurements": [
            "Measure HCT116 OCR and 13C-substrate oxidation alongside glucose/lactate exchange in the same assay.",
            "Measure cellular ATP production/turnover and P/O stoichiometry with inhibitors.",
            "Pair oxygen consumption, lactate exchange and carbon balance across oxygen tensions before fitting respiration/ATP coupling.",
        ],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/respiration-evidence.json"))
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
