#pragma once

#include "simulation/field/device/mesh/well_mesh.h"
#include "simulation/mechanics/motion/directions.h"

namespace BioFVM
{
KOKKOS_INLINE_FUNCTION gpu_cell_location generated_location(const gpu_motion_grid& bounds,
    const well_boundary& well, const position_frame& frame, unsigned seed, cell_slot slot)
{
    gpu_cell_location location{};
    for (unsigned int axis = 0; axis < 3; ++axis)
    {
        if (is_planar(bounds.dimension) && axis == 2)
        {
            location.position[axis] = coordinate{0.0};
            continue;
        }
#if PHYSICELL_FP32
        const auto draw = cell_random_bits(seed, 0, slot, 15, axis) >> 32;
        const std::int64_t first_tick = bounds.first_tick[axis];
        const auto span = static_cast<std::uint64_t>(bounds.last_tick[axis] - first_tick);
        const auto offset = static_cast<std::int64_t>((draw * span + (1ULL << 31)) >> 32);
        location.position[axis] = coordinate::from_ticks(static_cast<std::int32_t>(first_tick + offset));
#else
        location.position[axis] = bounds.minimum[axis] + (bounds.maximum[axis] - bounds.minimum[axis]) *
            cell_random(seed, 0, slot, 15, axis);
#endif
    }
    if (well.grid)
    {
        const auto& grid = *well.grid;
        const auto bin = static_cast<unsigned int>(cell_random_bits(seed, 0, slot, 15, 5) >> 32);
        const auto site = well.sites[(static_cast<std::uint64_t>(bin) * grid.wet_columns) >> 32];
        const auto x = grid.xmin + (site % grid.nx) * grid.dx;
        const auto y = grid.ymin + (site / grid.nx) * grid.dy;
        location.position[0] = coordinate(x + grid.dx * cell_random(seed, 0, slot, 15, 0) - frame.origin[0]);
        location.position[1] = coordinate(y + grid.dy * cell_random(seed, 0, slot, 15, 1) - frame.origin[1]);
        if (well.wet_column(frame.world(location.position[0], 0), frame.world(location.position[1], 1)) < 0)
        {
            location.position[0] = coordinate(x + 0.5 * grid.dx - frame.origin[0]);
            location.position[1] = coordinate(y + 0.5 * grid.dy - frame.origin[1]);
        }
    }
    return location;
}

KOKKOS_INLINE_FUNCTION gpu_cell_location inserted_location(const coordinate (&position)[3])
{
    return {{position[0], position[1], position[2]}, 0, 0};
}
} // namespace BioFVM
