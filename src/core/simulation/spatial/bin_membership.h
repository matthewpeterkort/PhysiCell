#pragma once

#include "simulation/motion_grid.h"
#include "simulation/population/state.h"

namespace BioFVM
{
static KOKKOS_FUNCTION void resident_rebin(const resident_view& view, gpu_cell_location& location,
                                      resident_cell_state& cell, const gpu_motion_step& grids)
{
    for (auto point : location.position)
        if (!valid_coordinate(point))
        {
            exchange_slot(&view.runtime.control->position_error, 1u, view.runtime.distributed);
        }
    location.mechanics_voxel = motion_voxel(grids.mechanics_grid, location.position);
    if (view.environment.well.grid)
    {
        const auto& frame = grids.diffusion_grid.frame;
        location.diffusion_voxel = view.environment.well.wet_column(frame.world(location.position[0], 0),
                                                        frame.world(location.position[1], 1));
        if (location.diffusion_voxel < 0)
            exchange_slot(&view.runtime.control->position_error, 1u, view.runtime.distributed);
    }
    else
        location.diffusion_voxel = motion_voxel(grids.diffusion_grid, location.position);
    cell.outside = location.mechanics_voxel < 0;
    cell.active &= location.diffusion_voxel >= 0 && !cell.outside;
    cell.movable &= !cell.outside;
}

static KOKKOS_FUNCTION void resident_commit_bin(const resident_view& view, cell_slot slot)
{
    const auto voxel = view.kinematics.location(slot).mechanics_voxel;
    if (!view.spatial.members || view.spatial.members[slot].voxel == voxel)
        return;
    view.spatial.remove_from_bin(slot);
    view.spatial.append_to_bin(slot, voxel);
}

static KOKKOS_FUNCTION int resident_secretion_voxel(const resident_view& view, cell_slot slot)
{
    const auto& cell = view.cells[slot];
    return cell.active && !cell.outside ? view.kinematics.location(slot).diffusion_voxel : -1;
}
} // namespace BioFVM
