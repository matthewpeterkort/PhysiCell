#include "simulation/population/transport/membrane/support.h"

#include "simulation/population/state.h"

#include <cmath>

namespace BioFVM
{
namespace
{
PC_HOST_DEVICE inline bool active_support_cell(const resident_view& view, cell_slot slot)
{
    const auto& cell = view.cells[slot];
    return cell.death < 0 && cell.volume.total_volume > 0 && cell.active && !cell.outside &&
           view.locations[slot].diffusion_voxel >= 0;
}

PC_HOST_DEVICE inline bool make_cell_support(const resident_view& view, cell_slot slot,
                                             const gpu_motion_grid& grid, support_box& box)
{
    double center[3];
    for (int axis = 0; axis < 3; ++axis)
        center[axis] = local_real(view.locations[slot].position[axis]);
    const double height = view.environment.axial_depth ? view.axial(slot).center : view.plate.gap(slot);
    if (is_planar(grid.dimension) && grid.extent[2] > 1)
        center[2] = grid.minimum[2] + height;
    const double side = support_box_side(view.cells[slot].volume.total_volume);
    if (!(side > 0.0))
        return false;
    if (view.environment.well.section.columns) center[2] = grid.minimum[2];
    if (!box.initialize(center, 0.5 * side, grid.minimum, grid.spacing, grid.extent)) return false;
    if (view.environment.well.section.columns)
    {
        box.section = view.environment.well.section;
        box.width = grid.extent[0];
        box.bottom = fmax(0., height - 0.5 * side);
        box.top = height + 0.5 * side;
        box.first[2] = 0;
        box.last[2] = static_cast<int>(grid.extent[2]) - 1;
        double sum{};
        for (int iz = 0; iz <= box.last[2]; ++iz)
            for (int iy = box.first[1]; iy <= box.last[1]; ++iy)
                for (int ix = box.first[0]; ix <= box.last[0]; ++ix)
                    sum += support_weight(box, ix, iy, iz);
        if (!(sum > 0)) return false;
        box.normalization = 1 / sum;
    }
    return true;
}

PC_HOST_DEVICE inline void support_sample(const resident_view& view, const support_box& box,
                                          const gpu_motion_grid& grid, const real* concentration,
                                          real per_fmol, real& average, real& response)
{
    average = 0;
    response = 0;
    for (int iz = box.first[2]; iz <= box.last[2]; ++iz)
        for (int iy = box.first[1]; iy <= box.last[1]; ++iy)
            for (int ix = box.first[0]; ix <= box.last[0]; ++ix)
            {
                const auto weight = support_weight(box, ix, iy, iz);
                if (!(weight > 0)) continue;
                const auto voxel = support_voxel(box, grid.extent, ix, iy, iz);
                average += weight * concentration[voxel];
                response += weight * weight * per_fmol * box.section.inverse_scale(voxel);
            }
}

PC_HOST_DEVICE inline void support_demand_scatter(const resident_view& view, const support_box& box,
                                                  const gpu_motion_grid& grid, real rate,
                                                  real* demand)
{
    for (int iz = box.first[2]; iz <= box.last[2]; ++iz)
        for (int iy = box.first[1]; iy <= box.last[1]; ++iy)
            for (int ix = box.first[0]; ix <= box.last[0]; ++ix)
            {
                const auto weight = support_weight(box, ix, iy, iz);
                if (!(weight > 0))
                    continue;
                const auto voxel = support_voxel(box, grid.extent, ix, iy, iz);
                Kokkos::atomic_add(&demand[voxel], rate * weight);
            }
}

PC_HOST_DEVICE inline real support_scale_sum(const support_box& box, const gpu_motion_grid& grid,
                                             const real* scale)
{
    real result = 0;
    for (int iz = box.first[2]; iz <= box.last[2]; ++iz)
        for (int iy = box.first[1]; iy <= box.last[1]; ++iy)
            for (int ix = box.first[0]; ix <= box.last[0]; ++ix)
            {
                const auto weight = support_weight(box, ix, iy, iz);
                if (!(weight > 0))
                    continue;
                const auto voxel = support_voxel(box, grid.extent, ix, iy, iz);
                result += scale[voxel] * weight;
            }
    return result;
}

PC_HOST_DEVICE inline void support_export_deposit(const support_box& box, const gpu_motion_grid& grid,
                                                   real* density, real rate, real per_fmol, real dt)
{
    for (int iz = box.first[2]; iz <= box.last[2]; ++iz)
        for (int iy = box.first[1]; iy <= box.last[1]; ++iy)
            for (int ix = box.first[0]; ix <= box.last[0]; ++ix)
            {
                const auto weight = support_weight(box, ix, iy, iz);
                if (!(weight > 0))
                    continue;
                const auto voxel = support_voxel(box, grid.extent, ix, iy, iz);
                Kokkos::atomic_add(&density[voxel], -rate * dt * per_fmol * weight * box.section.inverse_scale(voxel));
            }
}
}

void resident_support_exchange(gpu_resident_cells& p, real dt)
{
    if (!p.support_footprint || p.metabolic_columns.empty())
        return;
    auto& field = p.field;
    const auto voxels = field.p.nv;
    const auto types_count = p.types_count;
    auto grid = p.motion.diffusion_grid;
    if (field.column.layered() || field.mesh.active())
        grid.spacing[2] = real(field.liquid.capture().depth_um() / grid.extent[2]);
    const auto view = p.view;
    auto* demand = p.support_demand.data();
    const auto raw_kinetics = p.metabolic_kinetics.data();
    const auto work_rows = p.work_rows;
    const auto voxel_volume = field.liquid.voxel_volume(p.voxel_volume);

    for (unsigned int column = 0; column < p.metabolic_columns.size(); ++column)
    {
        const auto& nutrient = p.metabolic_columns[column];
        if (nutrient.direction != metabolic_direction::uptake)
            continue;
        const auto substrate = nutrient.substrate;
        const auto paired = nutrient.paired_column;
        const bool membrane = paired != no_metabolic_column;
        const auto per_fmol = nutrient.concentration_per_fmol * field.liquid.inverse_capacity_ratio();
        auto* density = field.concentrations.data() + static_cast<std::size_t>(substrate) * voxels;
        const auto* kinetics = raw_kinetics + static_cast<std::size_t>(column) * types_count;

        Kokkos::parallel_for("support_zero_demand", RowRange(ExecutionSpace{}, 0, voxels),
            KOKKOS_LAMBDA(std::size_t voxel) {
                demand[voxel] = 0;
            });

        Kokkos::parallel_for("support_request", RowRange(ExecutionSpace{}, 0, work_rows),
            KOKKOS_LAMBDA(std::size_t row) {
                const auto slot = static_cast<cell_slot>(row);
                if (slot >= view.control->count)
                    return;
                const auto clear = [&]() {
                    view.metabolism.at(slot, column) = 0;
                    if (membrane)
                        view.metabolism.at(slot, paired) = 0;
                };
                if (!active_support_cell(view, slot))
                {
                    clear();
                    return;
                }
                support_box box;
                if (!make_cell_support(view, slot, grid, box))
                {
                    clear();
                    return;
                }
                real average = 0, response = 0;
                support_sample(view, box, grid, density, per_fmol, average, response);
                if (!(response > 0))
                {
                    clear();
                    return;
                }
                const auto& cell = view.cells[slot];
                const auto& kinetic = kinetics[cell.type];
                const auto memory = view.hypoxia.value(slot);
                support_scalar_parameters parameters{};
                parameters.dt = dt;
                parameters.km = kinetic.half_saturation;
                parameters.vmax = kinetic.max_rate + memory * (kinetic.hypoxic_max_rate - kinetic.max_rate);
                if (membrane)
                {
                    const auto& attachment = view.intracellular.membrane(cell.type, substrate);
                    if (attachment.exchanges())
                    {
                        parameters.membrane = true;
                        parameters.amount = view.intracellular.available(slot, substrate);
                        parameters.volume = cell.volume.total_volume;
                        parameters.inward = attachment.inward;
                        parameters.outward = attachment.outward;
                        if (attachment.storage_only)
                            parameters.vmax = 0;
                    }
                }
                if (!(parameters.vmax > 0) && !parameters.membrane)
                {
                    clear();
                    return;
                }
                const auto value = solve_support_scalar(parameters, average, response);
                view.metabolism.at(slot, column) = value.flux;
                if (membrane && !parameters.membrane)
                    view.metabolism.at(slot, paired) = value.consumed;
                if (value.flux > 0)
                    support_demand_scatter(view, box, grid, value.flux, demand);
            });

        Kokkos::parallel_for("support_scale", RowRange(ExecutionSpace{}, 0, voxels),
            KOKKOS_LAMBDA(std::size_t voxel) {
                const auto total = demand[voxel];
                if (!(total > 0))
                {
                    demand[voxel] = 1;
                    return;
                }
                const auto concentration = density[voxel];
                if (!(concentration > 0))
                {
                    demand[voxel] = 0;
                    return;
                }
                const auto removed = total * dt * per_fmol * view.environment.well.section.inverse_scale(voxel);
                if (removed >= concentration)
                {
                    const auto ratio = concentration / removed;
                    demand[voxel] = ratio > 1 ? real(1) : (ratio > 0 ? ratio : real(0));
                    density[voxel] = 0;
                    return;
                }
                demand[voxel] = 1;
                density[voxel] = concentration - removed;
            });

        Kokkos::parallel_for("support_finalize", RowRange(ExecutionSpace{}, 0, work_rows),
            KOKKOS_LAMBDA(std::size_t row) {
                const auto slot = static_cast<cell_slot>(row);
                if (slot >= view.control->count)
                    return;
                const auto clear = [&]() {
                    view.metabolism.at(slot, column) = 0;
                    if (membrane)
                        view.metabolism.at(slot, paired) = 0;
                };
                if (!active_support_cell(view, slot))
                {
                    clear();
                    return;
                }
                support_box box;
                if (!make_cell_support(view, slot, grid, box))
                {
                    clear();
                    return;
                }
                const auto requested = view.metabolism.at(slot, column);
                real scale = 1;
                if (requested > 0)
                    scale = support_scale_sum(box, grid, demand);
                const auto actual = requested * scale;
                const auto& cell = view.cells[slot];
                bool membrane_cell = false;
                if (membrane)
                {
                    const auto& attachment = view.intracellular.membrane(cell.type, substrate);
                    membrane_cell = attachment.exchanges();
                    if (membrane_cell)
                    {
                        const auto& kinetic = kinetics[cell.type];
                        const auto memory = view.hypoxia.value(slot);
                        const auto vmax = attachment.storage_only ? real(0) :
                            kinetic.max_rate + memory * (kinetic.hypoxic_max_rate - kinetic.max_rate);
                        const auto value = membrane_internal_from_flux(
                            view.intracellular.available(slot, substrate), cell.volume.total_volume,
                            vmax, kinetic.half_saturation, dt, actual);
                        view.intracellular.commit_exchange(slot, substrate, cell.volume.total_volume,
                                                           value.x, actual - value.consumed, dt);
                        view.metabolism.at(slot, column) = actual;
                        view.metabolism.at(slot, paired) = value.consumed;
                    }
                }
                if (!membrane_cell)
                {
                    view.metabolism.at(slot, column) = actual;
                    if (membrane)
                        view.metabolism.at(slot, paired) = actual;
                }
                if (view.internalized_substrates)
                    view.internalized_at(slot)[substrate] += actual * dt * per_fmol * voxel_volume;
                if (requested < 0)
                    support_export_deposit(box, grid, density, requested, per_fmol, dt);
            });
    }
}
}
