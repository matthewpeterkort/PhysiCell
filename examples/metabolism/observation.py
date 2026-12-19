"""Audit observation/assay-model inputs for HCT116 and melanoma datasets."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

try:
    from .assay_volume import blondeel_storage_bound, blondeel_volume_bound, mao_serial_sampling_bounds
except ImportError:
    from assay_volume import blondeel_storage_bound, blondeel_volume_bound, mao_serial_sampling_bounds

EVIDENCE = Path(__file__).with_name("observation_evidence.csv")
BLONDEEL_WORKING_VOLUME_UL = 200.0
SCHMID_LACTATE_NMOL_PER_H = 2.21  # one 480 um HCT116-eGFP perfused spheroid, Fig. 5a


def load_evidence(path: Path = EVIDENCE) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def blondeel_amounts(volume_ul: float = BLONDEEL_WORKING_VOLUME_UL) -> dict:
    """Convert Blondeel plotted mM means to per-spheroid amounts at the protocol working volume."""
    g4, l4 = 16.775, 4.525
    g11, l11 = 13.85, 20.125
    glucose_loss = (g4 - g11) * volume_ul
    lactate_gain = (l11 - l4) * volume_ul
    glucose_only_ceiling = 2.0 * glucose_loss
    return {
        "volume_uL": volume_ul,
        "glucose_loss_days_4_11_nmol": glucose_loss,
        "lactate_gain_days_4_11_nmol": lactate_gain,
        "maximum_glucose_only_lactate_gain_nmol": glucose_only_ceiling,
        "excess_lactate_nmol": lactate_gain - glucose_only_ceiling,
        "minimum_water_loss_fraction": 1.0 - (2.0 * g4 + l4) / (2.0 * g11 + l11),
    }


def blondeel_vs_schmid(volume_ul: float = BLONDEEL_WORKING_VOLUME_UL) -> dict:
    amounts = blondeel_amounts(volume_ul)
    average_nmol_per_h = amounts["lactate_gain_days_4_11_nmol"] / (7.0 * 24.0)
    return {
        "blondeel_average_lactate_nmol_per_h_per_spheroid": average_nmol_per_h,
        "schmid_reported_lactate_nmol_per_h_per_480um_spheroid": SCHMID_LACTATE_NMOL_PER_H,
        "ratio_blondeel_to_schmid": average_nmol_per_h / SCHMID_LACTATE_NMOL_PER_H,
        "note": "Per-spheroid rates; Blondeel spheroid size and viable-cell integral are not reported here, so size/cell normalization is required before comparing per-cell rates.",
    }


def summarize(path: Path = EVIDENCE) -> dict:
    rows = load_evidence(path)
    return {
        "studies": sorted({row["study"] for row in rows}),
        "rows": rows,
        "resolved_count": len(rows),
        "blondeel_working_volume_uL": BLONDEEL_WORKING_VOLUME_UL,
        "blondeel_late_amounts": blondeel_amounts(),
        "blondeel_vs_schmid": blondeel_vs_schmid(),
        "mao_serial_sampling_bounds": mao_serial_sampling_bounds(),
        "blondeel_volume_bound": blondeel_volume_bound(),
        "blondeel_storage_bound_500um": blondeel_storage_bound(500.0),
        "decision": (
            "Observation/assay models are audited per study: Mao depth geometry and "
            "serial 5 uL sampling are reproduced; Rousset hanging-drop sensor/volume "
            "assumptions are explicit; Blondeel still lacks measured volume/evaporation "
            "and viable-cell integral; Murphy equatorial-section readouts have frozen "
            "manifests but lack an engine agent-based spheroid readout pipeline. No "
            "new observation model or engine change is promoted without those inputs."
        ),
        "next_measurements": [
            "Record cell-free evaporation and actual well volumes for Blondeel spheroids.",
            "Provide replicate-level radial section measurements and segmentation uncertainty for melanoma benchmarks.",
            "Build an engine spheroid readout pipeline matching frozen section definitions before cross-comparing engine radii.",
        ],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/observation-evidence.json"))
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
