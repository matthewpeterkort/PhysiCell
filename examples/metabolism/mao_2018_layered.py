"""Reproduce the Mao et al. monolayer assay with its reported depth geometry.

Mao et al., PLoS Comput Biol 2018, DOI 10.1371/journal.pcbi.1006469:
- Methods: 95,000 HCT116 cells/well, 0.2 mL glucose-free medium without FCS,
  eight initial glucose concentrations (0.10-1.77 mM), 20% O2, serial 5 uL
  samples at 1, 2 and 4 h, four replicates; Figure 2B reports means +/- SD.
- S1 Text MABM: medium depth resolved in 1D; Table 1 gives cell volume 1.2 pL,
  Dmedium-glucose 0.05244 mm^2/min, monolayer Vmax 9.0e-17 mol/cell/s
  (5.4 fmol/cell/min), Km 0.092 mM. The 0.2 mL coarse-grid example uses
  NZB = 40 layers of 164 um (6.56 mm depth); at 0.2 mL each layer is 5 uL,
  matching the serial sample volume. S1 Eq. S8 uses a reversible membrane flux;
  we test a linear conductance with the same 1.2 pL intracellular compartment.

Observable: the S1 fit reproduces the 0.50 and 1.32 mM four-hour readings only
when the sample is represented by the bulk (depth-averaged) concentration and
the 5 uL withdrawal is well mixed. A top-layer reading over-predicts those
endpoints. We therefore report the depth-averaged observable and remove 5 uL
proportionally from the remaining medium at 1 and 2 h. The excluded 0.10 mM
series remains a failed low-supply check.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

DOI = "10.1371/journal.pcbi.1006469"
PMID = "30356233"
WELL_VOLUME_UL = 200.0
CELL_COUNT = 95_000
SAMPLE_VOLUME_UL = 5.0
SAMPLE_TIMES_MIN = (60.0, 120.0, 240.0)
LAYER_COUNT = 40
LAYER_DEPTH_UM = 164.0
WELL_DEPTH_UM = LAYER_COUNT * LAYER_DEPTH_UM
WELL_AREA_UM2 = 0.2e12 / WELL_DEPTH_UM
LAYER_VOLUME_PL = WELL_AREA_UM2 * LAYER_DEPTH_UM / 1000.0
CELL_VOLUME_UM3 = 1200.0
CELL_FMOL_PER_MM = CELL_VOLUME_UM3 * 1e-3
DIFFUSIVITY_UM2_PER_MIN = 0.05244e6
MONOLAYER_MAX = 5.4
MONOLAYER_KM_MM = 0.092
OBSERVED_4H_MM = {0.10: 0.07, 0.50: 0.22, 1.32: 0.80}
FIT_POINTS = (0.50, 1.32)
HELD_OUT_POINT = 0.10
# Digitized open-diamond caps at 4 h on the logarithmic Figure 2B axis.
LOW_SUPPLY_4H_MM = 0.0687
LOW_SUPPLY_4H_SD_MM = 0.0025


def _diffusion_rate() -> float:
    return DIFFUSIVITY_UM2_PER_MIN / LAYER_DEPTH_UM**2


def layered_remaining(initial: float, maximum: float, half_saturation: float = MONOLAYER_KM_MM,
                      membrane_rate: float | None = None, *,
                      observable: str = "bulk") -> float:
    """Run the 40-layer 1D assay from a uniform initial concentration (mM)."""
    if observable not in {"bulk", "top"}:
        raise ValueError("observable must be 'bulk' or 'top'")
    concentrations = np.full(LAYER_COUNT, initial, dtype=float)
    intracellular = 0.0
    volume_scale = 1.0
    start = 0.0
    measured = initial
    for sample_index, end in enumerate(SAMPLE_TIMES_MIN):
        depth = LAYER_DEPTH_UM * volume_scale
        diffusion = DIFFUSIVITY_UM2_PER_MIN / depth**2
        layer_fmol_per_mm = LAYER_VOLUME_PL * volume_scale

        def rhs(_time, state):
            outside = state[:LAYER_COUNT]
            inside = state[LAYER_COUNT] if membrane_rate is not None else 0.0
            change = np.zeros(LAYER_COUNT)
            change[0] += diffusion * (outside[1] - outside[0])
            change[1:-1] += diffusion * (outside[:-2] - 2.0 * outside[1:-1] + outside[2:])
            change[-1] += diffusion * (outside[-2] - outside[-1])
            if membrane_rate is None:
                uptake = maximum * max(outside[0], 0.0) / (half_saturation + max(outside[0], 0.0))
                change[0] -= CELL_COUNT * uptake / layer_fmol_per_mm
                return change
            flux = membrane_rate * CELL_FMOL_PER_MM * (outside[0] - inside)
            uptake = maximum * max(inside, 0.0) / (half_saturation + max(inside, 0.0))
            change[0] -= CELL_COUNT * flux / layer_fmol_per_mm
            inside_rate = (flux - uptake) / CELL_FMOL_PER_MM
            return np.concatenate((change, [inside_rate]))

        state = np.concatenate((concentrations, [intracellular])) if membrane_rate is not None else concentrations
        solution = solve_ivp(rhs, [start, end], state, method="BDF", rtol=1e-6, atol=1e-9)
        concentrations = solution.y[:LAYER_COUNT, -1]
        if membrane_rate is not None:
            intracellular = solution.y[LAYER_COUNT, -1]
        measured = float(concentrations.mean() if observable == "bulk" else concentrations[-1])
        if sample_index < len(SAMPLE_TIMES_MIN) - 1:
            volume_scale *= (WELL_VOLUME_UL - SAMPLE_VOLUME_UL) / WELL_VOLUME_UL
        start = end
    return measured


def fit_layered(observable: str = "bulk") -> dict:
    def direct_residuals(parameters):
        maximum, half = parameters
        return [layered_remaining(initial, maximum, half, observable=observable) - OBSERVED_4H_MM[initial]
                for initial in FIT_POINTS]

    direct = least_squares(direct_residuals, [MONOLAYER_MAX, MONOLAYER_KM_MM],
                           bounds=([1e-3, 1e-5], [200.0, 100.0]))

    def membrane_residuals(parameters):
        maximum, rate = parameters
        return [layered_remaining(initial, maximum, MONOLAYER_KM_MM, rate, observable=observable)
                - OBSERVED_4H_MM[initial] for initial in FIT_POINTS]

    # The default finite-difference step is smaller than the adaptive ODE solver's
    # numerical noise. Use centered differences at a resolvable relative step.
    rate_ceiling = 1e5
    membrane = least_squares(membrane_residuals, [MONOLAYER_MAX, 10.0],
                             bounds=([1e-3, 1e-4], [200.0, rate_ceiling]),
                             jac="3-point", diff_step=1e-3, x_scale="jac")
    if not direct.success or not membrane.success:
        raise RuntimeError(f"Layered calibration did not converge: {direct.message} / {membrane.message}")
    return {
        "direct": {
            "max_rate": float(direct.x[0]),
            "half_saturation": float(direct.x[1]),
            "cost": float(direct.cost),
            "held_out_prediction": layered_remaining(HELD_OUT_POINT, direct.x[0], direct.x[1],
                                                     observable=observable),
        },
        "membrane": {
            "max_rate": float(membrane.x[0]),
            "membrane_rate": float(membrane.x[1]),
            "membrane_rate_near_ceiling": bool(np.isclose(membrane.x[1], rate_ceiling, rtol=1e-6)),
            "half_saturation": MONOLAYER_KM_MM,
            "cost": float(membrane.cost),
            "held_out_prediction": layered_remaining(HELD_OUT_POINT, membrane.x[0], MONOLAYER_KM_MM,
                                                     membrane.x[1], observable=observable),
        },
    }


def summarize() -> dict:
    published = {initial: layered_remaining(initial, MONOLAYER_MAX, MONOLAYER_KM_MM)
                 for initial in (0.10, 0.50, 1.32)}
    top = {initial: layered_remaining(initial, MONOLAYER_MAX, MONOLAYER_KM_MM, observable="top")
           for initial in (0.50, 1.32)}
    fits = fit_layered("bulk")
    return {
        "source": {"doi": DOI, "pmid": PMID, "figure": "Fig. 2B", "text": "Methods and S1 Text"},
        "protocol": {
            "cell_line": "HCT116",
            "cell_count": CELL_COUNT,
            "well_volume_uL": WELL_VOLUME_UL,
            "sample_volume_uL": SAMPLE_VOLUME_UL,
            "sample_times_min": list(SAMPLE_TIMES_MIN),
            "replicates": 4,
            "initial_concentrations_mM": [0.10, 0.27, 0.50, 0.72, 0.90, 1.32, 1.51, 1.77],
            "medium": "glucose-free medium without FCS, 20% O2",
            "layer_count": LAYER_COUNT,
            "layer_depth_um": LAYER_DEPTH_UM,
            "well_depth_mm": WELL_DEPTH_UM / 1000.0,
            "well_area_mm2": WELL_AREA_UM2 / 1e6,
            "layer_volume_uL": LAYER_VOLUME_PL / 1e6,
            "diffusivity_um2_per_min": DIFFUSIVITY_UM2_PER_MIN,
            "cell_volume_um3": CELL_VOLUME_UM3,
        },
        "published_parameters": {
            "max_rate_fmol_per_cell_min": MONOLAYER_MAX,
            "half_saturation_mM": MONOLAYER_KM_MM,
            "bulk_prediction_4h_mM": published,
            "top_layer_prediction_4h_mM": top,
        },
        "observed_4h_mM": OBSERVED_4H_MM,
        "low_supply_4h": {
            "digitized_mean_mM": LOW_SUPPLY_4H_MM,
            "digitized_sd_mM": LOW_SUPPLY_4H_SD_MM,
            "published_prediction_mM": published[HELD_OUT_POINT],
            "direct_fit_prediction_mM": fits["direct"]["held_out_prediction"],
            "membrane_fit_prediction_mM": fits["membrane"]["held_out_prediction"],
            "direct_fit_residual_mM": fits["direct"]["held_out_prediction"] - LOW_SUPPLY_4H_MM,
            "membrane_fit_residual_mM": fits["membrane"]["held_out_prediction"] - LOW_SUPPLY_4H_MM,
            "resolved_within_3sd": abs(
                fits["membrane"]["held_out_prediction"] - LOW_SUPPLY_4H_MM
            ) <= 3.0 * LOW_SUPPLY_4H_SD_MM and abs(
                fits["direct"]["held_out_prediction"] - LOW_SUPPLY_4H_MM
            ) <= 3.0 * LOW_SUPPLY_4H_SD_MM,
        },
        "fits_bulk_observable": fits,
        "limitations": [
            "Original replicate trajectories are not distributed; figure means and one digitized SD are approximate.",
            "Plate brand, lateral area, meniscus, evaporation and sampling depth/mixing are not reported.",
            "Bulk-observable reproduction favors mixed sampling; top-layer reading over-predicts 0.50/1.32 mM.",
            "The 0.10 mM low-supply residual persists with either direct or membrane exchange.",
        ],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/mao2018-layered.json"))
    args = parser.parse_args()
    result = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
