"""Summarize HCT116 storage/turnover and death/lysis-release evidence."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

EVIDENCE = Path(__file__).with_name("turnover_evidence.csv")


def load_evidence(path: Path = EVIDENCE) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def late_balance() -> dict:
    return {
        "lactate_gain_days_4_11_mM": 15.60,
        "maximum_glucose_only_lactate_gain_mM": 5.85,
        "excess_lactate_mM": 9.75,
        "minimum_water_loss_fraction": 0.204,
    }


def literature_search() -> dict:
    return {
        "queries": [
            '(HCT116 AND ("intracellular lactate" OR glycogen) AND "time course")',
            "(HCT116 AND lysis AND (lactate OR glucose) AND release)",
            '(HCT116 AND "stored carbon" AND lactate)',
        ],
        "result": "No primary untreated HCT116 intracellular lactate/glycogen time course or paired medium-metabolite release after death/lysis was identified in this targeted Europe PMC pass; hits were unrelated CRC or review/mechanism papers.",
        "decision": "Storage/turnover and death/lysis release remain data-blocked; reopen only with paired untreated HCT116 intracellular pool and medium/viability time courses plus cell-free evaporation controls.",
    }


def summarize(path: Path = EVIDENCE) -> dict:
    rows = load_evidence(path)
    return {
        "studies": sorted({row["study"] for row in rows}),
        "rows": rows,
        "blondeel_late_balance": late_balance(),
        "literature_search": literature_search(),
        "decision": (
            "Evidence matrix only. HCT116 intracellular lactate is measured only "
            "in engineered/treated Bax-ko autophagy experiments, death/necrosis "
            "timing is reported without paired metabolite release, and the late "
            "Blondeel lactate excess is not attributable to water loss, delayed "
            "release or lysis uniquely. No stored-carbon state or lysis release "
            "parameter is fitted or promoted to the engine."
        ),
        "next_measurements": [
            "Measure cell-free evaporation/volume controls and viable-cell time integral for Blondeel spheroids.",
            "Measure intracellular lactate/glycogen pool time courses alongside medium glucose/lactate in untreated HCT116.",
            "Pair medium metabolite measurements with viability/lysis markers after death to quantify release.",
        ],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/turnover-evidence.json"))
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
