#pragma once

#include "cell.h"

namespace BioFVM {

inline void set_grid_frame(gpu_motion_grid& grid, const double* bounds)
{
    grid.frame = centered_frame(bounds);
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto lower = bounds[axis] - grid.frame.origin[axis];
        const auto upper = bounds[axis + 3] - grid.frame.origin[axis];
        grid.minimum[axis] = local_um(coordinate(lower));
        grid.maximum[axis] = local_um(coordinate(upper));
#if PHYSICELL_FP32
        if (grid.minimum[axis] >= grid.maximum[axis])
            throw std::invalid_argument("Domain is smaller than the fixed-point position resolution");
        const double width = grid.spacing[axis] * fixed_coordinate::scale;
        if (width >= 1 && width <= UINT32_MAX && width == round(width))
            grid.bin_ticks[axis] = static_cast<unsigned int>(width);
        grid.first_tick[axis] = coordinate(lower).ticks();
#endif
    }
}

inline coordinate import_coordinate(double value, const double* bounds, const gpu_motion_grid& grid, int axis)
{
    coordinate point(value - grid.frame.origin[axis]);
#if PHYSICELL_FP32
    // A coordinate just outside a closed domain must remain outside after rounding.
    if (value < bounds[axis] && point.local() >= grid.minimum[axis])
        point.move(-1.0 / fixed_coordinate::scale);
    if (value > bounds[axis + 3] && point.local() <= grid.maximum[axis])
        point.move(1.0 / fixed_coordinate::scale);
    if (!point.valid())
        throw std::out_of_range("Imported cell exceeds the fixed-point coordinate range. Use PRECISION=fp64.");
#endif
    return point;
}

template<class T>
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int motion_voxel(const gpu_motion_grid& grid, const T (&position)[3])
{
    unsigned int coordinates[3];
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto x = local_um(position[axis]);
        if (!(x >= grid.minimum[axis] && x <= grid.maximum[axis]))
            return -1;
        unsigned int index;
        if constexpr (std::is_same_v<T, fixed_coordinate>)
        {
            if (grid.bin_ticks[axis])
            {
                const auto offset = static_cast<std::int64_t>(position[axis].ticks()) - grid.first_tick[axis];
                index = static_cast<unsigned int>(offset) / grid.bin_ticks[axis];
            }
            else
                index = static_cast<unsigned int>((x - grid.minimum[axis]) / grid.spacing[axis]);
        }
        else
            index = static_cast<unsigned int>((x - grid.minimum[axis]) / grid.spacing[axis]);
        coordinates[axis] = index < grid.extent[axis] ? index : grid.extent[axis] - 1;
    }
    return static_cast<int>((coordinates[2] * grid.extent[1] + coordinates[1]) *
                            grid.extent[0] + coordinates[0]);
}

} // namespace BioFVM
