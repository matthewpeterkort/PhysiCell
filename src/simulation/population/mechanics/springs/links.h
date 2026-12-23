#pragma once

#include "simulation/cell/mechanics/motion/directions.h"
#include "simulation/population/state.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace BioFVM
{
static KOKKOS_FUNCTION cell_slot* resident_springs(const resident_view& view, cell_slot slot)
{
    return view.spring_targets + spring_row_offset(slot, view.spring_degree);
}

enum class spring_owner : unsigned char
{
    adhesion = 1, attack = 2, docking = 4,
    generic_force = adhesion | attack,
    all = generic_force | docking,
};

static KOKKOS_FUNCTION unsigned char* resident_spring_owners(const resident_view& view, cell_slot slot)
{
    return view.spring_owners + spring_row_offset(slot, view.spring_degree);
}

static KOKKOS_FUNCTION bool resident_spring_owned_by(const resident_view& view, cell_slot slot,
                                                       unsigned int edge, spring_owner owner)
{
    return !view.spring_owners ||
        (resident_spring_owners(view, slot)[edge] & static_cast<unsigned char>(owner)) != 0;
}

static KOKKOS_FUNCTION cell_slot resident_first_owned_spring(const resident_view& view, cell_slot slot, spring_owner owner)
{
    const auto* edges = resident_springs(view, slot);
    for (unsigned int i = 0; i < view.spring_counts[slot]; ++i)
        if (resident_spring_owned_by(view, slot, i, owner))
            return edges[i];
    return gpu_no_contact;
}

static KOKKOS_FUNCTION void resident_detach_one(const resident_view& view, cell_slot source, cell_slot target,
                                                    spring_owner owner = spring_owner::all)
{
    auto* edges = resident_springs(view, source);
    auto& count = view.spring_counts[source];
    for (unsigned int i = 0; i < count; ++i)
        if (edges[i] == target)
        {
            if (view.spring_owners)
            {
                auto* owners = resident_spring_owners(view, source);
                owners[i] &= ~static_cast<unsigned char>(owner);
                if (owners[i])
                    return;
                owners[i] = owners[count - 1];
            }
            edges[i] = edges[--count];
            return;
        }
}

static KOKKOS_FUNCTION void resident_detach(const resident_view& view, cell_slot a, cell_slot b, spring_owner owner)
{
    resident_detach_one(view, a, b, owner);
    resident_detach_one(view, b, a, owner);
}

static KOKKOS_FUNCTION bool resident_attach(const resident_view& view, cell_slot a, cell_slot b, spring_owner owner)
{
    auto& degree_a = view.spring_counts[a];
    auto& degree_b = view.spring_counts[b];
    auto* edges_a = resident_springs(view, a);
    auto* edges_b = resident_springs(view, b);
    const auto flag = static_cast<unsigned char>(owner);
    for (unsigned int i = 0; i < degree_a; ++i)
        if (edges_a[i] == b)
        {
            if (view.spring_owners)
            {
                resident_spring_owners(view, a)[i] |= flag;
                for (unsigned int j = 0; j < degree_b; ++j)
                    if (edges_b[j] == a)
                    {
                        resident_spring_owners(view, b)[j] |= flag;
                        break;
                    }
            }
            return true;
        }
    if (degree_a == view.spring_degree || degree_b == view.spring_degree)
    {
        resident_set_bits(&view.control->exhausted, 1u, view.distributed);
        return false;
    }
    if (view.spring_owners)
    {
        resident_spring_owners(view, a)[degree_a] = flag;
        resident_spring_owners(view, b)[degree_b] = flag;
    }
    edges_a[degree_a++] = b;
    edges_b[degree_b++] = a;
    return true;
}

static KOKKOS_FUNCTION void resident_stop_attack(const resident_view& view, cell_slot source)
{
    const auto target = view.attacks.stop(source);
    if (target != gpu_no_contact && view.attacks[target].target != source)
        resident_detach(view, source, target, spring_owner::attack);
}

static KOKKOS_FUNCTION void resident_disconnect(const resident_view& view, cell_slot slot)
{
    if (view.attacks)
        view.attacks.disconnect(slot);
    if (!view.spring_counts)
        return;
    auto* edges = resident_springs(view, slot);
    auto& count = view.spring_counts[slot];
    while (count > 0)
        resident_detach_one(view, edges[--count], slot);
}

static KOKKOS_FUNCTION void resident_relocate_edges(const resident_view& view, cell_slot from, cell_slot to)
{
    if (view.spring_counts)
    {
        const auto count = view.spring_counts[from];
        const auto* old_edges = resident_springs(view, from);
        auto* new_edges = resident_springs(view, to);
        view.spring_counts[to] = count;
        for (unsigned int i = 0; i < count; ++i)
        {
            const auto other = new_edges[i] = old_edges[i];
            if (view.spring_owners)
                resident_spring_owners(view, to)[i] = resident_spring_owners(view, from)[i];
            auto* neighbors = resident_springs(view, other);
            for (unsigned int edge = 0; edge < view.spring_counts[other]; ++edge)
                if (neighbors[edge] == from)
                    neighbors[edge] = to;
        }
    }
    if (view.attacks)
        view.attacks.relocate(from, to);
}

static void resident_propose_detachment(std::size_t work_items, resident_view view, cell_slot* candidates,
                                                    real dt, std::uint64_t epoch)
{
    Kokkos::parallel_for("resident_propose_detachment", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = static_cast<cell_slot>(flat);
        if (slot >= view.control->count)
            return;
        const auto& cell = view.cells[slot];
        const auto probability = view.rule_value(slot, resident_behavior::detachment_rate, 0,
                                                 view.types[cell.type].detach_rate) * dt;
        const auto* edges = resident_springs(view, slot);
        auto* targets = candidates + spring_row_offset(slot, view.spring_degree);
        unsigned int count = 0;
        for (unsigned int edge = 0; !cell.outside && edge < view.spring_counts[slot]; ++edge)
            if (resident_spring_owned_by(view, slot, edge, spring_owner::adhesion) &&
                event_occurs(probability, view.seed, epoch, cell.id, 9, edge, true))
                targets[count++] = edges[edge];
        if (count < view.spring_degree)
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
        const auto& type = view.types[actor.type];
        const auto& target = view.cells[other];
        if (view.spring_counts[slot] < view.attachment_limit(slot) &&
            view.spring_counts[other] < view.attachment_limit(other) &&
            event_occurs(view.rule_value(slot, resident_behavior::attachment_rate, 0, type.attach_rate) *
                         dt * pair_affinity(pairs, slot, target.type),
                         view.seed, epoch, actor.id, 10, draw, true))
            resident_attach(view, slot, other, spring_owner::adhesion);
    }
};

static void resident_commit_springs(resident_view view, resident_pair_view pairs,
                                              const cell_slot* detach,
                                              real dt, std::uint64_t epoch)
{
    Kokkos::parallel_for("resident_commit_springs", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        for (cell_slot slot = 0; slot < view.control->count; ++slot)
        {
            const auto* candidates = detach + spring_row_offset(slot, view.spring_degree);
            for (unsigned int i = 0; i < view.spring_degree && candidates[i] != gpu_no_contact; ++i)
                resident_detach(view, slot, candidates[i], spring_owner::adhesion);
        }
        for (cell_slot slot = 0; slot < view.control->count; ++slot)
        {
            const auto& type = view.types[view.cells[slot].type];
            if (view.rule_value(slot, resident_behavior::attachment_rate, 0, type.attach_rate) > 0.0 &&
                view.spring_counts[slot] < view.attachment_limit(slot))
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
        if (slot >= view.control->count || !pairs.cells[slot].evaluate)
            return;
        auto& velocity = velocities[slot].axes;
        const auto type = view.cells[slot].type;
        const auto elasticity = view.rule_value(slot, resident_behavior::spring_elasticity, 0, view.types[type].elasticity);
        const auto motility = view.motility_or_zero(slot);
        for (int axis = 0; axis < 3; ++axis)
            velocity[axis] += motility.axes[axis];
        const auto* targets = resident_springs(view, slot);
        for (unsigned int i = 0; i < view.spring_counts[slot]; ++i)
        {
            if (!resident_spring_owned_by(view, slot, i, spring_owner::generic_force))
                continue;
            const auto other = targets[i];
            const auto other_type = view.cells[other].type;
            const auto own = elasticity * pair_affinity(pairs, slot, other_type);
            const auto their = view.rule_value(other, resident_behavior::spring_elasticity, 0, view.types[other_type].elasticity) *
                pair_affinity(pairs, other, type);
            const auto strength = sqrt(own * their);
            for (int axis = 0; axis < 3; ++axis)
                velocity[axis] += strength * coordinate_delta(view.locations[other].position[axis],
                                                              view.locations[slot].position[axis]);
            if (pairs.axial)
                velocity[2] += strength * (pairs.axial[other].center - pairs.axial[slot].center);
        }
    });
}
} // namespace BioFVM
