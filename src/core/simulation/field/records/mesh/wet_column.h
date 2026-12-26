#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

namespace BioFVM
{
// Relative to the mean wet depth and to the original Cartesian voxel volume.
struct wet_column
{
    double depth_scale;
    real capacity, inverse;
};

struct well_section
{
    const wet_column* columns{};
    unsigned int plane{};

    PC_HOST_DEVICE real volume_scale(unsigned int voxel) const
    {
        return columns ? columns[voxel % plane].capacity : real(1);
    }

    PC_HOST_DEVICE real inverse_scale(unsigned int voxel) const
    {
        return columns ? columns[voxel % plane].inverse : real(1);
    }

    PC_HOST_DEVICE real height_scale(unsigned int voxel) const
    {
        return columns ? real(columns[voxel % plane].depth_scale) : real(1);
    }
};
}
