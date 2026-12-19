"""Summarize primary human HCT116 acidity/pH evidence and buffer baseline."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

EVIDENCE = Path(__file__).with_name("acidity_evidence.csv")
LACTIC_ACID_PKA = 3.86


def load_evidence(path: Path = EVIDENCE) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def bicarbonate_capacity(hco3_mM: float, pHe: float, pHi: float) -> float:
    """Intracellular CO2/HCO3- buffering capacity (mM per pH unit), Hulikova 2011."""
    return 2.303 * hco3_mM * 10.0 ** (pHi - pHe)


def hepes_capacity(concentration_mM: float, pH: float = 7.4,
                   pKa: float = 7.55) -> float:
    ratio = 10.0 ** (pKa - pH)
    return 2.303 * concentration_mM * ratio / (1.0 + ratio) ** 2


def buffer_sensitivity_check() -> dict:
    beta_carb = bicarbonate_capacity(22.0, 7.4, 6.7)
    beta_1 = hepes_capacity(1.0)
    beta_40 = hepes_capacity(40.0)
    predicted_with_carb = (beta_carb + beta_1) / (beta_carb + beta_40)
    predicted_without_carb = beta_1 / beta_40
    observed_ratio = 0.243 / 0.314
    return {
        "bicarbonate_beta_mM_per_pH": beta_carb,
        "hepes_1mM_beta_mM_per_pH": beta_1,
        "hepes_40mM_beta_mM_per_pH": beta_40,
        "predicted_gradient_ratio_40_over_1_with_bicarbonate": predicted_with_carb,
        "predicted_gradient_ratio_40_over_1_without_bicarbonate": predicted_without_carb,
        "observed_gradient_ratio_40_over_1": observed_ratio,
        "note": "Hulikova 2011 reports pHi gradients 0.243 +/- 0.044 at 40 mM HEPES and 0.314 +/- 0.079 at 1 mM HEPES. A linear buffer-only model predicts a much smaller gradient at 40 mM (0.328 with bicarbonate, 0.025 without) than the observed 0.774 ratio, so active transport/H+ flux must be included; no pH field or buffer-only parameter is promoted.",
    }


def summarize(path: Path = EVIDENCE) -> dict:
    rows = load_evidence(path)
    studies = sorted({row["study"] for row in rows})
    return {
        "studies": studies,
        "rows": rows,
        "bicarbonate_capacity_check": {
            "condition": "5% CO2 / 22 mM HCO3-, pHe 7.4, pHi 6.7",
            "beta_mM_per_pH": bicarbonate_capacity(22.0, 7.4, 6.7),
            "formula": "2.303 * [HCO3-]e * 10^(pHi - pHe)",
        },
        "buffer_sensitivity_check": buffer_sensitivity_check(),
        "decision": (
            "Evidence matrix only: HCT116 core pHi/pHe, acid-efflux gradients, "
            "mobile-buffer dependence and in vivo pH/lactate are recorded, but no "
            "paired HCT116 time-resolved pH/lactate series with known medium "
            "buffer composition/titration exists. No extracellular pH field or "
            "acid load parameter is fitted or promoted; pH remains separate from lactate yield."
        ),
        "next_measurements": [
            "Measure medium pH and lactate jointly over time in HCT116 with known bicarbonate/HEPES composition.",
            "Titrate medium with lactic acid/HCl to measure extracellular buffer capacity.",
            "Separate CO2/HCO3- from lactate/H+ contributions in spheroid core pHi/pHe gradients.",
        ],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/acidity-evidence.json"))
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
