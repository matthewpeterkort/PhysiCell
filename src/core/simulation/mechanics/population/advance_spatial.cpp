#include "simulation/mechanics/population/force_dispatch.h"
#include "simulation/spatial/spatial_forces.h"

#include <type_traits>

namespace BioFVM
{
void advance_spatial_mechanics(gpu_resident_cells& p, unsigned int blocks,
                               const gpu_motion_step& motion, real mechanics_dt)
{
    auto& field = p.execution.field;
    with_spatial_cells(p, [&](auto* cells) {
        if (!p.keys.mechanics_index.staged)
            field.devices.dispatch(p.execution.cell_scope, blocks,
                                   [&](const ExecutionSpace& space, auto first, auto count)
                                   {
                                       resident_pack_sorted_geometry(
                                           space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                           p.keys.mechanics_index.sorted_slots, cells, p.keys.sorted_positions);
                                   });
        const auto geometry = resident_fine_pairs(p, p.keys.sorted_positions, cells);
        with_pair_parameters(p.view, [&](auto parameters) {
            if (!p.kinematics.velocities.data())
                return launch_mechanics<true, decltype(parameters)::value>(p, blocks, geometry, motion, mechanics_dt);
            with_contact_observation(p.view,
                [&](auto observe)
                {
                    field.devices.dispatch(p.execution.cell_scope, blocks,
                                           [&](const ExecutionSpace& space, auto first, auto count)
                                           {
                                               spatial_forces<decltype(observe)::value, decltype(parameters)::value>(
                                                   space, static_cast<std::size_t>(count) * resident_block, first,
                                                   p.view, geometry, p.kinematics.velocities.data(), p.history.counts());
                                           });
                });
        });
    });
    if (p.kinematics.velocities.data())
    {
        if (p.sheet.law.enabled())
            add_sheet_forces(p, mechanics_dt);
        const auto launch_movement = [&](auto dimension)
        {
            field.devices.dispatch(p.execution.cell_scope, blocks,
                                   [&](const ExecutionSpace& space, auto first, auto count)
                                   {
                                       integrate_rows<decltype(dimension)::value>(
                                           space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                           p.kinematics.velocities.data(), field.concentrations.data(), field.p.nx, field.p.ny,
                                           field.p.nz, field.p.nv, p.execution.spacing, mechanics_dt, p.clocks.mechanics_epoch,
                                           motion, p.sheet.law.alignment_per_min,
                                           p.sheet.law.normal_drag_pN_min_per_um > 0 || p.sheet.law.prepares_drive());
                                   });
        };
        if (is_planar(motion.diffusion_grid.dimension))
            launch_movement(std::integral_constant<spatial_dimension, spatial_dimension::plane_xy>{});
        else
            launch_movement(std::integral_constant<spatial_dimension, spatial_dimension::space_xyz>{});
    }
}
} // namespace BioFVM
