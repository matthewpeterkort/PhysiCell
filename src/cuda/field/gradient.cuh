#pragma once

#include "../cell.h"

#include <cstddef>

namespace BioFVM
{
#if defined(__CUDACC__)
__host__ __device__
#endif
static double axis_gradient(const double* center, unsigned int coordinate, unsigned int extent,
                             std::ptrdiff_t stride, double spacing)
{
    const bool low = coordinate == 0;
    const bool high = coordinate == extent - 1;
    const double scale = 1.0 / ((low || high) ? spacing : (2.0 * spacing));
    return (center[high ? 0 : stride] - center[low ? 0 : -stride]) * scale;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
static void sample_gradient(const double* field, unsigned int nx, unsigned int ny, unsigned int nz,
                            unsigned int nv, unsigned int voxel, unsigned int substrate,
                            gpu_gradient_spacing spacing, double* values)
{
    const auto plane = static_cast<std::size_t>(nx) * ny;
    const auto* center = field + static_cast<std::size_t>(substrate) * nv + voxel;
    values[0] = axis_gradient(center, voxel % nx, nx, 1, spacing.dx);
    values[1] = axis_gradient(center, (voxel / nx) % ny, ny, nx, spacing.dy);
    values[2] = axis_gradient(center, voxel / plane, nz, plane, spacing.dz);
}
} // namespace BioFVM
