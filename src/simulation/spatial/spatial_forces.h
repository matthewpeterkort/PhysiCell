#pragma once

#include "simulation/mechanics/population/mechanics.h"
#include "simulation/mechanics/voronoi/polarity.h"

namespace BioFVM
{
// Spatial rank owns the force calculation. Dense row owns the mutable state.
// Only the resulting force (and requested observations) crosses between them.
template <bool observe_contacts, bool dynamic_parameters, class Cell>
static void spatial_forces(const ExecutionSpace& space, std::size_t work_items, unsigned int first, resident_view view,
                           pair_geometry<Cell, spatial_xyz, float> pairs, resident_velocity* velocities,
                           unsigned int* contact_counts)
{
    Kokkos::parallel_for("spatial_forces", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        if (rank >= view.control->count || view.control->exhausted)
            return;
        const auto row = pairs.voxel_cells[rank];
        const auto observe = begin_rule_contacts<observe_contacts, true>(view, row, pairs.voxel_cells);
        const auto evaluate = [&] {
            if constexpr (std::is_same_v<Cell, single_type_radius>)
                return view.cells[row].movable && !view.cells[row].outside;
            else
                return pairs.cells[rank].evaluate;
        }();
        if (!evaluate)
        {
            observe_stationary_contacts<true, dynamic_parameters>(view, row, rank, pairs, observe);
            if (contact_counts)
                contact_counts[row] = 0;
            return;
        }
        gpu_pair_result result{};
        visit_pairs<false, true, dynamic_parameters>(pairs, rank, result, nullptr, observe);
        velocities[row] = {{result.velocity[0], result.velocity[1], result.velocity[2]}};
        if (view.pressure)
            view.pressure[row] = result.pressure;
        if (contact_counts)
            contact_counts[row] = result.contacts;
    });
}

static KOKKOS_FUNCTION void prepare_spatial_drive(const resident_view& view, cell_slot row,
    const resident_velocity* velocities, const real* density, unsigned int nx, unsigned int ny,
    unsigned int nz, unsigned int voxels, gpu_gradient_spacing spacing, real dt,
    std::uint64_t epoch, real alignment_per_min)
{
    resident_update_motility(view, row, density, nx, ny, nz, voxels, spacing, dt, epoch);
    if (alignment_per_min > 0 && view.cells[row].death < 0 && (!view.plate || view.plate[row].attached))
        if (auto* direction = view.motility_at(row))
            voronoi::align(direction->axes, velocities[row].axes, dt * alignment_per_min);
}

template <spatial_dimension dimension>
static void integrate_rows(const ExecutionSpace& space, std::size_t work_items, unsigned int first, resident_view view,
                           const resident_velocity* velocities, const real* density, unsigned int nx, unsigned int ny,
                           unsigned int nz, unsigned int voxels, gpu_gradient_spacing spacing, real dt,
                           std::uint64_t epoch, gpu_motion_step motion, real alignment_per_min, bool drive_included)
{
    Kokkos::parallel_for("integrate_rows", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto row = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        if (row >= view.control->count || view.control->exhausted ||
            !view.cells[row].movable || view.cells[row].outside)
            return;
        if (!drive_included)
            prepare_spatial_drive(view, row, velocities, density, nx, ny, nz, voxels, spacing, dt,
                                  epoch, alignment_per_min);
        resident_integrate_motion(view, row, velocities[row].axes, motion, drive_included, dimension);
    });
}
} // namespace BioFVM
