"""Frozen calibration/held-out check for HCT116 lactate yield from measured glucose.

Calibration: Grassian et al. 21% O2 HCT116 fluxes (fmol/cell/h).
Held out: Barnes et al. 2020 untreated HCT116 24 h assay (0 mM lactic acid),
reported in `barnes_2020_hct116_rates.csv` as digitized means +/- SEM.
Reserved/diagnostic: Gaglio et al. 2020 HCT116 control lactate/glucose ratio.
The simpler baseline is fixed proportional yield: lactate = yield * glucose.
"""

import json
import sys
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.metabolism.exchange import BARNES, BARNES_BASELINE, GAGLIO_LACTATE_PER_GLUCOSE, NORMOXIA

ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "output/tumor-biology/lactate"
SD_MULTIPLIER = 2.0


@dataclass(frozen=True)
class Split:
    study: str
    glucose_fmol_cell_h: float
    glucose_sem: float
    lactate_fmol_cell_h: float
    lactate_sem: float
    conditions: str
    role: str


CALIBRATION = Split(
    study="Grassian 21% O2",
    glucose_fmol_cell_h=NORMOXIA.glucose,
    glucose_sem=0.0,
    lactate_fmol_cell_h=NORMOXIA.lactate,
    lactate_sem=0.0,
    conditions="HCT116 tracer medium 17.5 mM glucose; 21% O2",
    role="calibration",
)
HELD_OUT = Split(
    study="Barnes 2020 untreated HCT116",
    glucose_fmol_cell_h=BARNES_BASELINE.glucose,
    glucose_sem=BARNES[0.0]["glucose_sem"],
    lactate_fmol_cell_h=BARNES_BASELINE.lactate,
    lactate_sem=BARNES[0.0]["lactate_sem"],
    conditions="HCT116 24 h 12-well; 5.6 mM glucose, 2 mM glutamine, 10% FBS; 0 mM lactic acid; 1H NMR",
    role="held_out",
)


def proportional_yield(measured_glucose: float, yield_ratio: float) -> float:
    return yield_ratio * measured_glucose


def fit_yield(calibration: Split = CALIBRATION) -> float:
    return calibration.lactate_fmol_cell_h / calibration.glucose_fmol_cell_h


def manifest() -> dict:
    return {
        "baseline": "fixed proportional yield; lactate = yield * measured glucose",
        "parameters": ["yield_ratio"],
        "calibration": asdict(CALIBRATION),
        "held_out": asdict(HELD_OUT),
        "reserved": {
            "study": "Gaglio 2020 HCT116 control",
            "lactate_per_glucose": GAGLIO_LACTATE_PER_GLUCOSE,
            "role": "reserved diagnostic ratio; not used to fit",
        },
        "tolerance": {
            "sd_multiplier": SD_MULTIPLIER,
            "basis": "combined propagated SEM of yield*glucose and observed lactate",
        },
        "source_files": ["examples/metabolism/barnes_2020_hct116_rates.csv", "examples/metabolism/exchange.py"],
    }


def assess(frozen_manifest: dict) -> dict:
    yield_ratio = fit_yield()
    held = frozen_manifest["held_out"]
    predicted = proportional_yield(held["glucose_fmol_cell_h"], yield_ratio)
    residual = predicted - held["lactate_fmol_cell_h"]
    propagated_sem = yield_ratio * held["glucose_sem"]
    combined_sem = sqrt(propagated_sem**2 + held["lactate_sem"]**2)
    tolerance = frozen_manifest["tolerance"]["sd_multiplier"] * combined_sem
    z_score = residual / combined_sem if combined_sem else float("nan")
    reserved_ratio = frozen_manifest["reserved"]["lactate_per_glucose"]
    return {
        "fitted_yield_ratio": yield_ratio,
        "held_out_prediction_fmol_cell_h": predicted,
        "held_out_residual_fmol_cell_h": residual,
        "held_out_propagated_sem_fmol_cell_h": propagated_sem,
        "held_out_combined_sem_fmol_cell_h": combined_sem,
        "held_out_tolerance_fmol_cell_h": tolerance,
        "held_out_z_score": z_score,
        "held_out_passed": abs(residual) <= tolerance,
        "reserved_ratio": reserved_ratio,
        "reserved_minus_fitted_yield": reserved_ratio - yield_ratio,
        "reserved_only_prediction_fmol_cell_h": proportional_yield(held["glucose_fmol_cell_h"], reserved_ratio),
        "reserved_only_residual_fmol_cell_h": proportional_yield(
            held["glucose_fmol_cell_h"], reserved_ratio
        ) - held["lactate_fmol_cell_h"],
        "decision": "FAIL held-out calibration transfer; preserve as failed forecast",
    }


def summarize() -> dict:
    frozen = manifest()
    return {"manifest": frozen, "results": assess(frozen)}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = summarize()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = args.output_dir / "freeze.json"
    if freeze_path.exists() and json.loads(freeze_path.read_text(encoding="utf-8")) != result["manifest"]:
        raise SystemExit("frozen manifest changed; use a new output directory to preserve the split")
    freeze_path.write_text(json.dumps(result["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "results.json").write_text(
        json.dumps(result["results"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["results"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
