#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

namespace BioFVM
{
// Plate-relative geometry of an upright ellipsoid. For a projected area A,
// volume = 4 A h / 3. Without a footprint the native sphere is unchanged.
struct axial_extent
{
    real center, half_height;

    PC_HOST_DEVICE static axial_extent from_plate(real gap, real volume, real radius, real area)
    {
        const auto h = area > 0 ? real(0.75) * (volume / area) : radius;
        return {gap + h, h};
    }

    // The sum of semi-axes gives exact tangency for equal aspect ratios.
    // Other pairs use that same ellipsoidal approximation.
    PC_HOST_DEVICE real scaled_separation(axial_extent other, real lateral_span) const
    {
        const auto span = half_height + other.half_height;
        const auto dz = center - other.center;
        return span > 0 ? dz * (lateral_span / span) : dz;
    }
};
}
