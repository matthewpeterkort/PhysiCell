"""Check both medium changes in empty wells at the published AU565 concentrations."""

import argparse
import csv
import math
import subprocess
from pathlib import Path

from au565_observations import concentrations
from physicell import (
    CellType,
    Domain,
    InitialConditions,
    MediumChange,
    Model,
    Snapshot,
    Substrate,
    TimeSettings,
)

DOSE_MIN = 24 * 60
REFRESH_MIN = DOSE_MIN + 48 * 60
END_MIN = DOSE_MIN + 96 * 60
STEP_MIN = 30
AREA_UM2 = 1.9e8


def delivery_model(volume_ml, dose_nm):
    """One mixed compartment. Track each fill separately to detect a skipped refresh."""
    side = math.sqrt(AREA_UM2)
    depth = volume_ml * 1e12 / AREA_UM2
    return Model(
        domain=Domain(x_min=0, x_max=side, y_min=0, y_max=side, z_min=-depth / 2, z_max=depth / 2,
                      dx=side, dy=side, dz=depth, use_2d=True),
        time=TimeSettings(duration=END_MIN - STEP_MIN / 2, dt_diffusion=STEP_MIN,
                          dt_phenotype=STEP_MIN, dt_mechanics=STEP_MIN),
        substrates=[Substrate(name=name, units="nM") for name in ("first_fill", "second_fill")],
        medium_schedule=[
            MediumChange(time=DOSE_MIN, substrate="first_fill", fraction=1, concentration=dose_nm),
            MediumChange(time=REFRESH_MIN, substrate="first_fill", fraction=1, concentration=0),
            MediumChange(time=REFRESH_MIN, substrate="second_fill", fraction=1, concentration=dose_nm),
        ],
        cell_types=[CellType(name="unused", id=0)],
        initial_conditions=InitialConditions(cells_per_type=0),
        seed=17,
        settings={"save": {"full_data": {"interval": STEP_MIN, "enable": True}}},
    )


def verify_delivery(case, volume_ml, dose_nm, executable):
    case.mkdir(parents=True)
    path = case / "model.yaml"
    path.write_text(delivery_model(volume_ml, dose_nm).to_yaml())
    run = case / "native"
    with (case / "native.log").open("x") as log:
        subprocess.run([str(executable), str(path), "--run-dir", str(run), "--snapshot-format", "compact",
                        "--capacity", "1"], stdout=log, stderr=subprocess.STDOUT, check=True)
    # The native frame at an intervention time still contains the old medium.
    expected_fmol = dose_nm * volume_ml * 1000
    paths = [run / "initial.json", *sorted(run.glob("output*.json"))]
    for minute, frame_path in zip(range(0, END_MIN + 1, STEP_MIN), paths, strict=True):
        frame = Snapshot(frame_path)
        if frame.simulation_time != minute or frame.cell_count != 0:
            raise ValueError(f"Unexpected sample at {frame_path}")
        expected = (expected_fmol if DOSE_MIN < minute <= REFRESH_MIN else 0,
                    expected_fmol if minute > REFRESH_MIN else 0)
        field = frame.well_material_fmol()["field"]
        amounts = field["first_fill"], field["second_fill"]
        if not all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8) for a, b in zip(amounts, expected, strict=True)):
            raise ValueError(f"{case} at {minute} min has {amounts} fmol, expected {expected}")
        yield volume_ml, dose_nm, minute - DOSE_MIN, *amounts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Authors' AU565_round1 directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    args = parser.parse_args()
    doses = concentrations(args.source)
    executable = args.executable.resolve(strict=True)
    args.output.mkdir(parents=True)
    with (args.output / "delivery.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("volume_ml", "dose_nM", "minutes_since_dosing", "first_fill_fmol", "second_fill_fmol"))
        # Bracket Corning's recommended working volumes. The study's fill is unknown.
        for volume in (0.8, 1.0):
            for dose in doses:
                case = args.output / f"{volume:g}ml-{dose:g}nM"
                writer.writerows(verify_delivery(case, volume, dose, executable))
    print(args.output / "delivery.csv")


if __name__ == "__main__":
    main()
