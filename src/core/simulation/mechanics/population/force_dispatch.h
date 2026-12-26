#pragma once

#include "simulation/mechanics/population/mechanics.h"

#include <type_traits>

namespace BioFVM
{
void add_sheet_forces(gpu_resident_cells& p, real dt);
void advance_spatial_mechanics(gpu_resident_cells& p, unsigned int blocks,
                               const gpu_motion_step& motion, real mechanics_dt);
void advance_linked_mechanics(gpu_resident_cells& p, unsigned int blocks, const resident_pair_view& view,
                              const gpu_motion_step& motion, real mechanics_dt);

template<class Launch>
void with_contact_observation(const resident_view& view, Launch launch)
{
    if (view.rule_state.observes_contacts() || view.chemistry.persistent.membrane_contacts.enabled())
        launch(std::true_type{});
    else
        launch(std::false_type{});
}

template<class Launch>
void with_pair_parameters(const resident_view& view, Launch launch)
{
    if (view.adhesion.overrides() || view.rule_program.changes_pair_strengths)
        launch(std::true_type{});
    else
        launch(std::false_type{});
}

template<bool implicit, bool dynamic_parameters, class Geometry>
void launch_mechanics(gpu_resident_cells& p, unsigned int blocks, const Geometry& geometry,
                      const gpu_motion_step& motion, real mechanics_dt)
{
    auto& field = p.execution.field;
    with_contact_observation(p.view,
        [&](auto observe)
        {
            const auto launch = [&](auto attack)
            {
                field.devices.dispatch(
                    p.execution.cell_scope, blocks,
                    [&](const ExecutionSpace& space, auto first, auto count)
                    {
                        resident_mechanics<implicit,
                                           decltype(observe)::value, decltype(attack)::value, dynamic_parameters>(
                            space, static_cast<std::size_t>(count) * resident_block, first, p.view, geometry,
                            p.kinematics.velocities.data(), p.history.counts(), field.concentrations.data(), field.p.nx,
                            field.p.ny, field.p.nz, field.p.nv, p.execution.spacing, mechanics_dt, p.clocks.mechanics_epoch,
                            p.arbitration.events(), p.arbitration.claims(), p.arbitration.keys(),
                            p.keys.moved_slots, motion);
                    });
            };
            if constexpr (!implicit)
                if (p.arbitration.rule_driven())
                    return launch(std::true_type{});
            launch(std::false_type{});
        });
}
} // namespace BioFVM
