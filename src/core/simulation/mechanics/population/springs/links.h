#pragma once

#include "simulation/mechanics/motion/directions.h"
#include "simulation/population/state.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace BioFVM
{
static KOKKOS_FUNCTION bool resident_attach(const resident_view& view, cell_slot a, cell_slot b, spring_owner owner)
{
    if (view.springs.attach(a, b, owner)) return true;
    set_bits(&view.runtime.control->exhausted, 1u, view.runtime.distributed);
    return false;
}

static KOKKOS_FUNCTION void resident_stop_attack(const resident_view& view, cell_slot source)
{
    const auto target = view.attacks.stop(source);
    if (target != gpu_no_contact && view.attacks.target(target) != source)
        view.springs.detach(source, target, spring_owner::attack);
}

static KOKKOS_FUNCTION void resident_disconnect(const resident_view& view, cell_slot slot)
{
    view.attacks.disconnect(slot);
    view.springs.disconnect(slot);
}

static KOKKOS_FUNCTION void resident_relocate_edges(const resident_view& view, cell_slot from, cell_slot to)
{
    view.springs.relocate(from, to);
    view.attacks.relocate(from, to);
}

static void resident_propose_detachment(std::size_t work_items, resident_view view, cell_slot* candidates,
                                                    real dt, std::uint64_t epoch)
{
    Kokkos::parallel_for("resident_propose_detachment", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = static_cast<cell_slot>(flat);
        if (slot >= view.runtime.control->count)
            return;
        const auto& cell = view.cells[slot];
        const auto probability = view.rule_value(slot, resident_behavior::detachment_rate, 0,
                                                 view.cycle.types[cell.type].detach_rate) * dt;
        const auto* edges = view.springs.neighbors(slot);
        auto* targets = candidates + spring_row_offset(slot, view.springs.width());
        unsigned int count = 0;
        for (unsigned int edge = 0; !cell.outside && edge < view.springs.count(slot); ++edge)
            if (view.springs.owned_by(slot, edge, spring_owner::adhesion) &&
                event_occurs(probability, view.runtime.seed, epoch, cell.id, 9, edge, true))
                targets[count++] = edges[edge];
        if (count < view.springs.width())
            targets[count] = gpu_no_contact;
    });
}

struct resident_spring_contact
{
    resident_view view;
    resident_pair_view pairs;
    cell_slot slot;
    real dt;
    std::uint64_t epoch;

    KOKKOS_FUNCTION void operator()(cell_slot other, unsigned int draw) const
    {
        const auto& actor = view.cells[slot];
        const auto& type = view.cycle.types[actor.type];
        const auto& target = view.cells[other];
        if (view.springs.count(slot) < view.attachment_limit(slot) &&
            view.springs.count(other) < view.attachment_limit(other) &&
            event_occurs(view.rule_value(slot, resident_behavior::attachment_rate, 0, type.attach_rate) *
                         dt * pair_affinity(pairs, slot, target.type),
                         view.runtime.seed, epoch, actor.id, 10, draw, true))
            resident_attach(view, slot, other, spring_owner::adhesion);
    }
};

static void resident_commit_springs(resident_view view, resident_pair_view pairs,
                                              const cell_slot* detach,
                                              real dt, std::uint64_t epoch)
{
    Kokkos::parallel_for("resident_commit_springs", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        for (cell_slot slot = 0; slot < view.runtime.control->count; ++slot)
        {
            const auto* candidates = detach + spring_row_offset(slot, view.springs.width());
            for (unsigned int i = 0; i < view.springs.width() && candidates[i] != gpu_no_contact; ++i)
                view.springs.detach(slot, candidates[i], spring_owner::adhesion);
        }
        for (cell_slot slot = 0; slot < view.runtime.control->count; ++slot)
        {
            const auto& type = view.cycle.types[view.cells[slot].type];
            if (view.rule_value(slot, resident_behavior::attachment_rate, 0, type.attach_rate) > 0.0 &&
                view.springs.count(slot) < view.attachment_limit(slot))
            {
                gpu_pair_result result{};
                visit_pairs<true>(pairs, slot, result, nullptr, resident_spring_contact{view, pairs, slot, dt, epoch});
            }
        }
    });
}

static void resident_spring_forces(std::size_t work_items, resident_view view, resident_pair_view pairs, resident_velocity* velocities)
{
    Kokkos::parallel_for("resident_spring_forces", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = static_cast<cell_slot>(flat);
        if (slot >= view.runtime.control->count || !pairs.cells[slot].evaluate)
            return;
        auto& velocity = velocities[slot].axes;
        const auto type = view.cells[slot].type;
        const auto elasticity = view.rule_value(slot, resident_behavior::spring_elasticity, 0, view.cycle.types[type].elasticity);
        const auto motility = view.kinematics.motility(slot);
        for (int axis = 0; axis < 3; ++axis)
            velocity[axis] += motility.axes[axis];
        const auto* targets = view.springs.neighbors(slot);
        for (unsigned int i = 0; i < view.springs.count(slot); ++i)
        {
            if (!view.springs.owned_by(slot, i, spring_owner::generic_force))
                continue;
            const auto other = targets[i];
            const auto other_type = view.cells[other].type;
            const auto own = elasticity * pair_affinity(pairs, slot, other_type);
            const auto their = view.rule_value(other, resident_behavior::spring_elasticity, 0, view.cycle.types[other_type].elasticity) *
                pair_affinity(pairs, other, type);
            const auto strength = sqrt(own * their);
            for (int axis = 0; axis < 3; ++axis)
                velocity[axis] += strength * coordinate_delta(view.kinematics.location(other).position[axis],
                                                              view.kinematics.location(slot).position[axis]);
            if (pairs.axial)
                velocity[2] += strength * (pairs.axial[other].center - pairs.axial[slot].center);
        }
    });
}
} // namespace BioFVM
