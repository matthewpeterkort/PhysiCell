"""Fit the smaller HCT116 spheroid and predict the larger one."""

import argparse
import csv
from dataclasses import replace
from math import log
from pathlib import Path

from scipy.optimize import brentq

from .spheroid import DIAMETERS, MEDIUM_DIFFUSIVITY, TISSUE_DIFFUSIVITY, Assay, simulate

# Rousset et al. Table 1, real parts of -d for each drop (Eq. 19).
# For small drops d is complex. Its real part describes the current envelope.
SMALL_DECAY = (0.0110, 0.0115, 0.0142)
LARGE_DECAY = (0.0497, 0.0577, 0.0618)


def first_hour_decay(assay):
    rows = simulate(assay)
    hour = next(row for row in rows if row["time_min"] == 60)
    return log(rows[0]["remaining_glucose_nmol"] / hour["remaining_glucose_nmol"]) / 60


def transfer_rows():
    for transport, diffusivity in (("uniform", MEDIUM_DIFFUSIVITY), ("regional", TISSUE_DIFFUSIVITY)):
        small, large = (Assay(diameter, diffusivity) for diameter in DIAMETERS)
        # Deliberately wide numerical brackets expose physiologically implausible fits.
        for parameter, bounds in (("uptake_slope", (0.05, 1024)), ("drop_volume_ul", (0.08, 2))):
            baseline = getattr(small, parameter)
            for small_target in SMALL_DECAY:
                factor = brentq(
                    lambda factor: first_hour_decay(replace(small, **{parameter: baseline * factor})) - small_target,
                    *bounds, xtol=1e-5,
                )
                fitted_small = replace(small, **{parameter: baseline * factor})
                predicted_large = replace(large, **{parameter: baseline * factor})
                large_decay = first_hour_decay(predicted_large)
                yield {
                    "transport": transport,
                    "parameter": parameter,
                    "small_sensor_decay_per_min": small_target,
                    "shared_parameter_multiplier": factor,
                    "uptake_slope_pL_per_cell_min": fitted_small.uptake_slope,
                    "drop_volume_uL": fitted_small.drop_volume_ul,
                    "large_predicted_decay_per_min": large_decay,
                    "large_min_sensor_decay_per_min": min(LARGE_DECAY),
                    "large_max_sensor_decay_per_min": max(LARGE_DECAY),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/spheroid-transfer.csv"))
    args = parser.parse_args()
    rows = list(transfer_rows())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
