#pragma once

#include "../population/mechanics.cuh"

namespace BioFVM
{
// Spatial rank owns the force calculation. Dense row owns the mutable state.
// Only the resulting force (and requested observations) crosses between them.
template<bool window = false, class Cell>
static __global__ void spatial_forces(unsigned int first, resident_view view,
    pair_geometry<Cell, spatial_xyz, float> pairs, resident_velocity* velocities,
    unsigned int* contact_counts, resident_slab_rows slab)
{
    auto rank = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (slab.center_end)
    {
        if (rank >= slab.center_end - slab.center)
            return;
        rank += slab.center;
        pairs.geometry_base = slab.first;
    }
    if (rank >= view.control->count || view.control->exhausted)
        return;
    const auto row = pairs.voxel_cells[rank];
    const auto evaluate = [&] {
        if constexpr (std::is_same_v<Cell, single_type_radius>)
            return view.cells[row].movable && !view.cells[row].outside;
        else
            return pairs.cells[rank - pairs.geometry_base].evaluate;
    }();
    if (!evaluate)
    {
        if (contact_counts)
            contact_counts[row] = 0;
        return;
    }
    gpu_pair_result result{};
    visit_pairs<false, true>(pairs, rank, result, nullptr);
    const auto destination = window ? rank - slab.center : row;
    velocities[destination] = {{result.velocity[0], result.velocity[1], result.velocity[2]}};
    if (view.pressure)
        view.pressure[row] = result.pressure;
    if (contact_counts)
        contact_counts[row] = result.contacts;
}

struct motion_window
{
    const unsigned int* slots = nullptr;
    unsigned int count = 0;
    slot_interval owned{};
};

static __global__ void integrate_rows(unsigned int first, resident_view view,
    const resident_velocity* velocities, const double* density, unsigned int nx, unsigned int ny,
    unsigned int nz, unsigned int voxels, gpu_gradient_spacing spacing, double dt,
    std::uint64_t epoch, gpu_motion_step motion, motion_window window = {})
{
    const auto rank = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (window.slots && rank >= window.count)
        return;
    const auto row = window.slots ? window.slots[rank] : rank;
    if (!window.owned.contains(row) || row >= view.control->count || view.control->exhausted ||
        !view.cells[row].movable || view.cells[row].outside)
        return;
    resident_update_motility(view, row, density, nx, ny, nz, voxels, spacing, dt, epoch);
    resident_integrate_motion(view, row, velocities[rank].axes, motion, false);
}
} // namespace BioFVM
