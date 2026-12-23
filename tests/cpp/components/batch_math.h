#pragma once

#include "simulation/cell/mechanics/motion/guidance.h"
#include "simulation/cell/mechanics/contact/claims.h"
#include "simulation/cell/mechanics/motion/volume.h"
#include "simulation/cell/fate/cycle/transformation.h"
#include "gpu/host_device.h"

#include "batches.h"
#include "simulation/cell/mechanics/contact/forces.h"
#include "simulation/cell/mechanics/motion/movement.h"
#include "simulation/cell/fate/cycle/transitions.h"
#include "simulation/cell/rules/evaluate.h"

namespace BioFVM
{
using pair_view = pair_geometry<gpu_pair_cell>;

PC_HOST_DEVICE
static void integrate_motion(const gpu_motion_step& step, gpu_motion_row& row)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        row.position[axis] += step.current_scale * row.velocity[axis];
        row.position[axis] += step.previous_scale * row.previous_velocity[axis];
    }
    row.mechanics_voxel = motion_voxel(step.mechanics_grid, row.position);
    row.diffusion_voxel = motion_voxel(step.diffusion_grid, row.position);
}

PC_HOST_DEVICE
static gpu_cell_location integrate_pair_motion(const gpu_motion_step& step, const gpu_pair_cell& cell,
                                                    const gpu_cell_location& position, const gpu_pair_result& pair,
                                                    const gpu_pair_motion_input& input, bool velocity_includes_motility)
{
    gpu_cell_location result = position;
    real velocity[3]{};
    for (int axis = 0; axis < 3; ++axis)
    {
        velocity[axis] = velocity_includes_motility ? pair.velocity[axis]
            : cell.evaluate ? pair.velocity[axis] + input.motility[axis] : cell.velocity[axis];
        move_coordinate(result.position[axis], step.current_scale * velocity[axis],
                        step.previous_scale * input.previous_velocity[axis]);
    }
    result.mechanics_voxel = motion_voxel(step.mechanics_grid, result.position);
    result.diffusion_voxel = motion_voxel(step.diffusion_grid, result.position);
    return result;
}

PC_HOST_DEVICE
static gpu_interaction_result propose_interactions(unsigned int slot, const gpu_interaction_cell* cells,
                                                   const gpu_interaction_rates* rates, unsigned int types,
                                                   const unsigned int* offsets, const unsigned int* contacts,
                                                   real dt, unsigned int seed, std::uint64_t step)
{
    const auto& actor = cells[slot];
    gpu_interaction_result result{gpu_no_contact, gpu_no_contact, gpu_no_contact, false};
    if (!actor.eligible || actor.death != gpu_contact_death::live)
        return result;
    result.attack = actor.attack_target;
    const auto first = offsets ? offsets[slot] : 0;
    const auto end = offsets ? offsets[slot + 1] : 0;
    for (auto edge = first; edge < end; ++edge)
    {
        const auto target_slot = contacts[edge];
        const auto& target = cells[target_slot];
        if (target.volume < 1e-15)
            break;
        const auto draw = edge - first;
        const auto& rate = rates[static_cast<std::size_t>(slot) * types + target.type];
        auto phagocytosis = rate.phagocytosis;
        if (target.death == gpu_contact_death::apoptotic)
            phagocytosis = actor.apoptotic_phagocytosis;
        else if (target.death == gpu_contact_death::necrotic)
            phagocytosis = actor.necrotic_phagocytosis;
        else if (target.death == gpu_contact_death::other)
            phagocytosis = actor.other_phagocytosis;
        if (result.ingest == gpu_no_contact && cell_random(seed, step, actor.id, 4, draw) < phagocytosis * dt)
            result.ingest = target_slot;
        if (target.death != gpu_contact_death::live)
            continue;

        const auto immunogenicity = rates[static_cast<std::size_t>(target_slot) * types + actor.type].immunogenicity;
        if (result.attack == gpu_no_contact &&
            cell_random(seed, step, actor.id, 5, draw) < rate.attack * immunogenicity * dt)
            result.attack = target_slot;
        if (result.fuse == gpu_no_contact && cell_random(seed, step, actor.id, 6, draw) < rate.fusion * dt)
            result.fuse = target_slot;
    }
    if (result.attack != gpu_no_contact)
        result.stop_attack = cells[result.attack].death != gpu_contact_death::live ||
            cell_random(seed, step, actor.id, 7, 0) < dt / (1e-15 + actor.attack_duration);
    return result;
}

PC_HOST_DEVICE
static void propose_attachments(const pair_view& view, unsigned int slot, const gpu_attachment_rates* rates,
                                const unsigned int* offsets, const unsigned int* contact_offsets,
                                const unsigned int* contacts, unsigned char* attach, unsigned char* detach,
                                real dt, unsigned int seed, std::uint64_t step)
{
    const auto& rate = rates[slot];
    const auto id = view.cells[slot].id;
    for (auto edge = offsets[slot]; edge < offsets[slot + 1]; ++edge)
        detach[edge] = rate.eligible && cell_random(seed, step, id, 9, edge - offsets[slot]) <= rate.detach * dt;
    const auto first = contact_offsets ? contact_offsets[slot] : 0;
    const auto end = contact_offsets ? contact_offsets[slot + 1] : 0;
    for (auto edge = first; edge < end; ++edge)
    {
        const auto affinity = pair_affinity(view, slot, view.cells[contacts[edge]].type);
        attach[edge] = rate.eligible && cell_random(seed, step, id, 10, edge - first) <= rate.attach * dt * affinity;
    }
}

PC_HOST_DEVICE
static gpu_spring_velocity apply_pair_springs(const pair_view& view, unsigned int slot, gpu_pair_result& pair,
                                               const gpu_pair_motion_input& motion, const real* elasticity,
                                               const unsigned int* offsets, const unsigned int* targets)
{
    const auto& cell = view.cells[slot];
    auto& velocity = pair.velocity;
    if (cell.evaluate)
        for (int axis = 0; axis < 3; ++axis)
            velocity[axis] += motion.motility[axis];

    for (auto edge = offsets[slot]; edge < offsets[slot + 1]; ++edge)
    {
        const auto other = targets[edge];
        const auto own = elasticity[slot] * pair_affinity(view, slot, view.cells[other].type);
        const auto their = elasticity[other] * pair_affinity(view, other, cell.type);
        const auto strength = sqrt(own * their);
        for (int axis = 0; axis < 3; ++axis)
        {
            const auto displacement = coordinate_delta(view.positions[other].position[axis],
                                                       view.positions[slot].position[axis]);
            velocity[axis] += strength * displacement;
        }
    }
    return {{velocity[0], velocity[1], velocity[2]}};
}
} // namespace BioFVM
