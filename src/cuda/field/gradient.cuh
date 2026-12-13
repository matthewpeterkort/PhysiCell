#pragma once

#include "../cell.h"

#include <cstddef>

namespace BioFVM
{
#if defined(__CUDACC__)
__host__ __device__
#endif
static real axis_gradient(const real* center, unsigned int coordinate, unsigned int extent,
                          std::ptrdiff_t stride, real spacing)
{
    const bool low = coordinate == 0;
    const bool high = coordinate == extent - 1;
    const real scale = real{1} / ((low || high) ? spacing : (real{2} * spacing));
    return (center[high ? 0 : stride] - center[low ? 0 : -stride]) * scale;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
static void sample_gradient(const real* field, unsigned int nx, unsigned int ny, unsigned int nz,
                            unsigned int nv, unsigned int voxel, unsigned int substrate,
                            gpu_gradient_spacing spacing, real* values)
{
    const auto plane = static_cast<std::size_t>(nx) * ny;
    const auto* center = field + static_cast<std::size_t>(substrate) * nv + voxel;
    values[0] = axis_gradient(center, voxel % nx, nx, 1, static_cast<real>(spacing.dx));
    values[1] = axis_gradient(center, (voxel / nx) % ny, ny, nx, static_cast<real>(spacing.dy));
    values[2] = axis_gradient(center, voxel / plane, nz, plane, static_cast<real>(spacing.dz));
}
} // namespace BioFVM
