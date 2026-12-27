#pragma once

#include "simulation/population/state.h"

namespace BioFVM
{
void resident_build_stencil(std::size_t work_items, gpu_motion_grid grid, unsigned int voxels,
    gpu_pair_voxel_center* centers, unsigned int* offsets, unsigned int* neighbors, unsigned int neighbor_count);
void resident_prepare_indices(gpu_resident_cells& p);
void resident_build_index(gpu_resident_cells& p, resident_bin_index& index,
    unsigned int voxels, unsigned int blocks);
void resident_commit_moved_bins(resident_view view, const cell_slot* rows, const cell_slot* count);

struct resident_moved_voxel
{
    resident_runtime runtime;
    resident_spatial_membership spatial;
    resident_kinematics kinematics;

    KOKKOS_FUNCTION resident_moved_voxel(const resident_view& view)
        : runtime(view.runtime), spatial(view.spatial), kinematics(view.kinematics)
    {
    }

    KOKKOS_FUNCTION bool operator()(cell_slot row) const
    {
        return row < runtime.control->count && spatial.members[row].voxel != kinematics.location(row).mechanics_voxel;
    }
};
} // namespace BioFVM
