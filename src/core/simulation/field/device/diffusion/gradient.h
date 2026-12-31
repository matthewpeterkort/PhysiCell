#pragma once

#include "gpu/host_device.h"

#include "simulation/field/records/mesh/spacing.h"

#include <cstddef>

namespace BioFVM
{
PC_HOST_DEVICE
static real axis_gradient(const real* field, unsigned int coordinate, unsigned int extent,
                          unsigned int stride, real spacing, well_section section, unsigned int voxel)
{
    const bool low = coordinate == 0 || !section.volume_scale(voxel - stride);
    const bool high = coordinate == extent - 1 || !section.volume_scale(voxel + stride);
    const real scale = real{1} / ((low || high) ? spacing : (real{2} * spacing));
    const auto before = low ? voxel : voxel - stride;
    const auto after = high ? voxel : voxel + stride;
    return (field[after] - field[before]) * scale;
}

PC_HOST_DEVICE
static void sample_gradient(const real* field, unsigned int nx, unsigned int ny, unsigned int nz,
                            unsigned int nv, unsigned int voxel, unsigned int substrate,
                            gpu_gradient_spacing spacing, real* values)
{
    const auto plane = nx * ny;
    const auto* density = field + static_cast<std::size_t>(substrate) * nv;
    values[0] = axis_gradient(density, voxel % nx, nx, 1, spacing.dx, spacing.section, voxel);
    values[1] = axis_gradient(density, (voxel / nx) % ny, ny, nx, spacing.dy, spacing.section, voxel);
    values[2] = axis_gradient(density, voxel / plane, nz, plane, spacing.dz * spacing.section.height_scale(voxel),
                              spacing.section, voxel);
}
} // namespace BioFVM
