"""Summarize primary human HCT116 lactate-exchange and utilization evidence."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

EVIDENCE = Path(__file__).with_name("lactate_evidence.csv")


def load_evidence(path: Path = EVIDENCE) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def summarize(path: Path = EVIDENCE) -> dict:
    rows = load_evidence(path)
    return {
        "studies": sorted({row["study"] for row in rows}),
        "rows": rows,
        "decision": (
            "Evidence matrix only: primary human HCT116 studies provide 21%/2% "
            "oxygen glucose-lactate fluxes, 24 h untreated and acidic-pH lactate "
            "release, 3D spheroid time courses, and relative 13C3-lactate "
            "utilization; no absolute lactate import/oxidation flux or paired "
            "time-resolved pH/lactate buffer series was extracted. The frozen "
            "proportional-yield benchmark remains a preserved held-out failure "
            "(Barnes 834.8 vs 996 +/- 58 fmol/cell/h), and no lactate-import, "
            "MCT-kinetic or pH mechanism is promoted."
        ),
        "required_next_measurements": [
            "Absolute HCT116 lactate uptake/oxidation mass balance with concentration series and cell/medium normalization.",
            "Time-resolved medium pH and lactate with known bicarbonate/HEPES composition and titration.",
            "Independent HCT116 replicate trajectories to separate assay-condition yield differences from transport control.",
        ],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/lactate-evidence.json"))
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
