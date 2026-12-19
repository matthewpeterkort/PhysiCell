"""Compare uniform and regional glucose diffusion in two HCT116 spheroids."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

# Rousset et al. Figs. 3b and 5. Use the approximate volume at flow stop
# in the example trace, keeping it fixed for the transport comparison.
INITIAL_GLUCOSE = 0.150  # mM
DROP_VOLUME = 6.1  # µL
DIAMETERS = (285, 453)  # µm
SENSOR_RATE = 0.00155  # per min, estimated from the two blank-drop decays in Table 1

# Mao et al. Table 1. The tissue diffusivity was estimated in multilayers.
MEDIUM_DIFFUSIVITY = 0.05244  # mm²/min
TISSUE_DIFFUSIVITY = 0.001248  # mm²/min
CELLS_PER_UL = 0.5 / 1.2e-6  # transferred volume fraction and cell volume

# Frozen first-order fit to the seven higher-glucose Mao Fig. 2B time courses.
UPTAKE_SLOPE = 4.780093  # pL/cell/min


@dataclass(frozen=True)
class Assay:
    diameter_um: int
    tissue_diffusivity: float
    shells: int = 64  # number per region
    drop_volume_ul: float = DROP_VOLUME
    uptake_slope: float = UPTAKE_SLOPE
    sensor_rate: float = SENSOR_RATE


def simulate(assay):
    """Return the closed-drop time course after equilibration under flow."""
    n = assay.shells
    radius = assay.diameter_um / 2000
    outer_radius = np.cbrt(3 * assay.drop_volume_ul / (4 * np.pi))
    if not 0 < radius < outer_radius or n < 4 or n % 2:
        raise ValueError("The spheroid must fit in the drop with an even number of shells ≥ 4 per region")
    if not np.isfinite(assay.tissue_diffusivity) or assay.tissue_diffusivity <= 0:
        raise ValueError("Tissue diffusivity must be finite and positive")
    if not all(np.isfinite(rate) and rate >= 0 for rate in (assay.uptake_slope, assay.sensor_rate)):
        raise ValueError("Uptake and sensor rates must be finite and nonnegative")
    # Keep exact faces at half-radius and at the tissue boundary. Concentrations
    # change fastest near the boundary, particularly at high uptake rates.
    core_edges = np.linspace(0, radius / 2, n // 2 + 1)
    rim_edges = radius * (1 - 0.5 * np.linspace(1, 0, n // 2 + 1)[1:] ** 2)
    medium_edges = radius + (outer_radius - radius) * np.linspace(0, 1, n + 1)[1:] ** 1.5
    edges = np.r_[core_edges, rim_edges, medium_edges]
    centers = (edges[:-1] + edges[1:]) / 2
    volume = (4 * np.pi / 3) * np.diff(edges**3)  # µL
    area = 4 * np.pi * edges**2
    diffusivity = np.repeat([assay.tissue_diffusivity, MEDIUM_DIFFUSIVITY], n)
    # Resistances of the two halves of each shell add across a shared face.
    inner_resistance = (edges[1:-1] - centers[:-1]) / diffusivity[:-1]
    outer_resistance = (centers[1:] - edges[1:-1]) / diffusivity[1:]
    face_conductance = area[1:-1] / (inner_resistance + outer_resistance)
    bath_conductance = area[-1] * diffusivity[-1] / (edges[-1] - centers[-1])

    # mM × µL = nmol. The per-cell uptake slope times cell density is a decay rate.
    cell_rate = assay.uptake_slope * CELLS_PER_UL * 1e-6
    sinks = np.repeat([cell_rate, assay.sensor_rate], n)

    sparsity = lil_matrix((2 * n + 2, 2 * n + 2), dtype=bool)
    for offset in (-1, 0, 1):
        sparsity.setdiag(True, offset)
    sparsity[-2, :n] = True
    sparsity[-1, n:2*n] = True
    sparsity = sparsity.tocsr()

    def advance(initial, times, *, flowing):
        def rates(_, state):
            amount = state[:-2]
            concentration = amount / volume
            flux = face_conductance * (concentration[:-1] - concentration[1:])
            loss = sinks * amount
            change = -loss
            change[:-1] -= flux
            change[1:] += flux
            if flowing:
                change[-1] += bath_conductance * (INITIAL_GLUCOSE - concentration[-1])
            return np.r_[change, loss[:n].sum(), loss[n:].sum()]

        solution = solve_ivp(
            rates, (0, times[-1]), initial, t_eval=times, method="BDF",
            atol=1e-11, rtol=1e-8, jac_sparsity=sparsity,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        return solution.y.T

    perfused = advance(np.r_[INITIAL_GLUCOSE * volume, 0, 0], [90, 120], flowing=True)
    np.testing.assert_allclose(perfused[0, :-2], perfused[1, :-2], rtol=1e-5, atol=1e-11)

    times = np.arange(0, 121, 5)
    state = advance(np.r_[perfused[-1, :-2], 0, 0], times, flowing=False)
    initial_total = state[0].sum()
    np.testing.assert_allclose(state.sum(axis=1), initial_total, atol=1e-9, rtol=1e-8)
    concentration = state[:, :-2] / volume
    interface_flux = face_conductance[n - 1] * (concentration[:, n - 1] - concentration[:, n])
    surface = concentration[:, n - 1] - interface_flux * inner_resistance[n - 1] / area[n]
    core = centers[:n] <= radius / 2
    core_mean = np.average(concentration[:, :n][:, core], weights=volume[:n][core], axis=1)
    rim_mean = np.average(concentration[:, :n][:, ~core], weights=volume[:n][~core], axis=1)
    bulk = np.average(concentration[:, n:], weights=volume[n:], axis=1)
    tissue_amount = state[:, :n].sum(axis=1)
    uptake = cell_rate * tissue_amount
    tissue_activity = tissue_amount / (surface * volume[:n].sum())
    return [
        {
            "time_min": time,
            "medium_glucose_mM": bulk[i],
            "surface_glucose_mM": surface[i],
            "core_glucose_mM": core_mean[i],
            "rim_glucose_mM": rim_mean[i],
            "tissue_uptake_nmol_per_min": uptake[i],
            "cumulative_tissue_uptake_nmol": state[i, -2],
            "cumulative_sensor_uptake_nmol": state[i, -1],
            "remaining_glucose_nmol": state[i, :-2].sum(),
            "tissue_activity_fraction": tissue_activity[i],
        }
        for i, time in enumerate(times)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/spheroid-glucose.csv"))
    args = parser.parse_args()
    rows = []
    for diameter in DIAMETERS:
        for transport, diffusivity in (("uniform", MEDIUM_DIFFUSIVITY), ("regional", TISSUE_DIFFUSIVITY)):
            rows.extend(
                {"diameter_um": diameter, "transport": transport, "tissue_diffusivity_mm2_per_min": diffusivity,
                 **row}
                for row in simulate(Assay(diameter, diffusivity))
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
