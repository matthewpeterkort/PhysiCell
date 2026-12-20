"""Mesh-independent cell-sized support exchange reference and weight calculations.

This module fixes the physical support for an opt-in exchange mode to the cell's
own volume (axis-aligned box with equal volume, centered at the cell position)
and coarsens that support over the transport mesh by exact overlap fractions.
It also compares the simpler smooth cell-radius Gaussian footprint evaluated at
voxel centers. The support is independent of the mesh spacing; no uptake rate
is tuned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FMOL_MM_PER_UM3 = 1.0e-3


@dataclass(frozen=True)
class SupportWeights:
    voxels: tuple[tuple[int, int, int], ...]
    weights: tuple[float, ...]
    voxel_volume: float

    def effective_volume(self) -> float:
        return 1.0 / sum(w * w / self.voxel_volume for w in self.weights)


def overlap_length(left: float, right: float, a: float, b: float) -> float:
    return max(0.0, min(right, b) - max(left, a))


def cube_support_weights(position, volume: float, bounds, spacing) -> SupportWeights:
    if not (volume > 0.0):
        raise ValueError("Cell support volume must be positive")
    side = volume ** (1.0 / 3.0)
    half = 0.5 * side
    counts = tuple(int(round((bounds[2 * axis + 1] - bounds[2 * axis]) / spacing[axis])) for axis in range(3))
    axes = []
    for axis in range(3):
        start = bounds[2 * axis]
        width = spacing[axis]
        center = float(position[axis])
        values = []
        for index in range(counts[axis]):
            left = start + index * width
            right = left + width
            overlap = overlap_length(center - half, center + half, left, right)
            if overlap > 0.0:
                values.append((index, overlap / side))
        if not values:
            raise ValueError("Cell support does not overlap the mesh")
        axes.append(values)
    total = sum(wa for _, wa in axes[0]) * sum(wb for _, wb in axes[1]) * sum(wc for _, wc in axes[2])
    voxels = []
    weights = []
    for ix, wx in axes[0]:
        for iy, wy in axes[1]:
            for iz, wz in axes[2]:
                weight = wx * wy * wz / total
                if weight > 0.0:
                    voxels.append((ix, iy, iz))
                    weights.append(weight)
    return SupportWeights(tuple(voxels), tuple(weights), float(np.prod(spacing)))


def gaussian_footprint_weights(position, radius: float, bounds, spacing,
                               sigma_scale: float = 1.0, cutoff_sigma: float = 3.0) -> SupportWeights:
    sigma = radius * sigma_scale
    counts = tuple(int(round((bounds[2 * axis + 1] - bounds[2 * axis]) / spacing[axis])) for axis in range(3))
    raw = []
    for ix in range(counts[0]):
        x = bounds[0] + (ix + 0.5) * spacing[0] - position[0]
        for iy in range(counts[1]):
            y = bounds[2] + (iy + 0.5) * spacing[1] - position[1]
            for iz in range(counts[2]):
                z = bounds[4] + (iz + 0.5) * spacing[2] - position[2]
                r2 = x * x + y * y + z * z
                if r2 <= (cutoff_sigma * sigma) ** 2:
                    raw.append(((ix, iy, iz), math.exp(-0.5 * r2 / (sigma * sigma))))
    total = sum(value for _, value in raw)
    if total <= 0.0:
        raise ValueError("Footprint does not overlap the mesh")
    return SupportWeights(tuple(item[0] for item in raw), tuple(item[1] / total for item in raw),
                          float(np.prod(spacing)))


def allocate_support_requests(concentrations, voxel_volumes, supports: list[SupportWeights],
                              requested_flux_fmol_per_min, dt: float,
                              units_scale: float = 1000.0):
    """Match native local positive-demand withdrawal and outward export semantics."""
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    concentrations = np.asarray(concentrations, dtype=float)
    volumes = np.asarray(voxel_volumes, dtype=float)
    demand = np.zeros_like(concentrations)
    for support, rate in zip(supports, requested_flux_fmol_per_min):
        if rate > 0.0:
            for voxel, weight in zip(support.voxels, support.weights):
                demand[voxel] += rate * weight
    new_concentrations = concentrations.copy()
    scale = np.ones_like(concentrations)
    for index in np.ndindex(concentrations.shape):
        total = demand[index]
        if total <= 0.0:
            continue
        concentration = new_concentrations[index]
        if concentration <= 0.0:
            scale[index] = 0.0
            continue
        removed = total * dt * units_scale / volumes[index]
        if removed >= concentration:
            scale[index] = min(1.0, max(0.0, concentration / removed))
            new_concentrations[index] = 0.0
        else:
            scale[index] = 1.0
            new_concentrations[index] = concentration - removed
    realized = []
    for support, rate in zip(supports, requested_flux_fmol_per_min):
        if rate > 0.0:
            realized_rate = rate * sum(scale[voxel] * weight for voxel, weight in
                                       zip(support.voxels, support.weights))
            realized.append(float(realized_rate))
        elif rate < 0.0:
            realized.append(float(rate))
            for voxel, weight in zip(support.voxels, support.weights):
                new_concentrations[voxel] += (-rate) * dt * units_scale / volumes[voxel] * weight
        else:
            realized.append(0.0)
    requested_amount = float(sum(rate * dt for rate in realized))
    actual_change = float(np.sum((new_concentrations - concentrations) * volumes / units_scale))
    residual = actual_change + requested_amount
    if not np.all(new_concentrations >= 0.0):
        raise AssertionError("Support allocation produced a negative concentration")
    if abs(residual) > 1e-10:
        raise AssertionError(f"Support mass residual {residual}")
    return new_concentrations, realized, residual


def conservative_support_step(concentrations, voxel_volumes, supports: list[SupportWeights],
                              desired_flux_fmol_per_min, dt: float,
                              units_scale: float = 1000.0):
    return allocate_support_requests(concentrations, voxel_volumes, supports,
                                     desired_flux_fmol_per_min, dt, units_scale)


def approach_comparison() -> dict:
    volume = 2494.0
    radius = (3.0 * volume / (4.0 * math.pi)) ** (1.0 / 3.0)
    bounds = (-30.0, 30.0, -30.0, 30.0, -30.0, 30.0)
    result = {}
    for dx in (20.0, 15.0, 10.0, 5.0, 2.5):
        spacing = (dx, dx, dx)
        cube = cube_support_weights((0.0, 0.0, 0.0), volume, bounds, spacing)
        gaussian = gaussian_footprint_weights((0.0, 0.0, 0.0), radius, bounds, spacing)
        result[str(dx)] = {
            "cube_overlap": {"voxels": len(cube.voxels), "effective_volume_um3": cube.effective_volume(),
                             "support_volume_um3": volume},
            "gaussian_center_quadrature": {"voxels": len(gaussian.voxels),
                                           "effective_volume_um3": gaussian.effective_volume(),
                                           "footprint_radius_um": radius},
        }
    return result
