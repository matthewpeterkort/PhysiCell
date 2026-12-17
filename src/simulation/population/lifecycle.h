#pragma once

#include "phenotype.h"
#include "simulation/cell/motion.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace BioFVM
{
static KOKKOS_FUNCTION void resident_rebin(const resident_view& view, gpu_cell_location& location,
                                      resident_cell_state& cell, const gpu_motion_step& grids)
{
    for (auto point : location.position)
        if (!valid_coordinate(point))
        {
            exchange_slot(&view.control->position_error, 1u, view.distributed);
        }
    location.mechanics_voxel = motion_voxel(grids.mechanics_grid, location.position);
    location.diffusion_voxel = motion_voxel(grids.diffusion_grid, location.position);
    cell.outside = location.mechanics_voxel < 0;
    cell.active &= location.diffusion_voxel >= 0 && !cell.outside;
    cell.movable &= !cell.outside;
}

static KOKKOS_FUNCTION void resident_replace_bin_slot(const resident_view& view, cell_slot slot,
                                                 mechanics_membership_link link)
{
    if (link.voxel < 0)
        return;
    if (link.previous == gpu_no_contact)
        view.heads[link.voxel] = slot;
    else
        view.members[link.previous].next = slot;
    if (link.next == gpu_no_contact)
        view.tails[link.voxel] = slot;
    else
        view.members[link.next].previous = slot;
}

static KOKKOS_FUNCTION void resident_remove_from_bin(const resident_view& view, cell_slot slot)
{
    if (!view.members)
        return;
    auto& member = view.members[slot];
    if (member.voxel < 0)
        return;
    const auto tail = view.tails[member.voxel];
    const auto previous = view.members[tail].previous;
    view.tails[member.voxel] = previous;
    if (previous == gpu_no_contact)
        view.heads[member.voxel] = gpu_no_contact;
    else
        view.members[previous].next = gpu_no_contact;
    if (tail != slot)
    {
        view.members[tail] = member;
        resident_replace_bin_slot(view, tail, member);
    }
    member = {gpu_no_contact, gpu_no_contact, -1};
}

static KOKKOS_FUNCTION void resident_append_to_bin(const resident_view& view, cell_slot slot, int voxel)
{
    if (!view.members)
        return;
    if (voxel < 0)
    {
        view.members[slot] = {gpu_no_contact, gpu_no_contact, -1};
        return;
    }
    const auto previous = view.tails[voxel];
    view.members[slot] = {gpu_no_contact, previous, voxel};
    if (previous == gpu_no_contact)
        view.heads[voxel] = slot;
    else
        view.members[previous].next = slot;
    view.tails[voxel] = slot;
}

static KOKKOS_FUNCTION void resident_commit_bin(const resident_view& view, cell_slot slot)
{
    const auto voxel = view.locations[slot].mechanics_voxel;
    if (!view.members || view.members[slot].voxel == voxel)
        return;
    resident_remove_from_bin(view, slot);
    resident_append_to_bin(view, slot, voxel);
}

static KOKKOS_FUNCTION int resident_secretion_voxel(const resident_view& view, cell_slot slot)
{
    const auto& cell = view.cells[slot];
    return cell.active && !cell.outside ? view.locations[slot].diffusion_voxel : -1;
}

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

static KOKKOS_FUNCTION void resident_divide_cell(const resident_view& view, gpu_motion_step grids,
                                            std::uint64_t epoch, cell_slot slot,
                                            cell_slot daughter_slot, gpu_cell_id daughter_id)
{
    auto& parent = view.cells[slot];
    parent.divide = false;
    resident_disconnect(view, slot);
    auto& volume = view.volumes[slot];
    const auto orientation = view.orientation ? view.orientation[slot] : resident_direction{};
    const auto geometry = view.geometry_type ? view.geometry_type[slot] : parent.type;
    const gpu_division_input input{{orientation.axes[0], orientation.axes[1], orientation.axes[2]},
        parent.radius, view.types[geometry].polarity, parent.id};
    const auto dimension = grids.diffusion_grid.dimension;
    const auto split = compute_division_displacement(input, view.seed, epoch, dimension);
    parent.total_volume *= real(0.5);
    volume.nuclear *= real(0.5);
    volume.fluid *= real(0.5);
    volume.nuclear_solid *= real(0.5);
    volume.cytoplasmic_solid *= real(0.5);
    if (view.nuclear_target)
        view.nuclear_target[slot] *= real(0.5);
    if (view.rupture_volume)
        view.rupture_volume[slot] *= real(0.5);
    parent.radius = pow(parent.total_volume / real(4.188790204786391), real(0.333333333333333333333));
    auto& daughter = view.cells[daughter_slot];
    daughter = parent;
    if (view.cytoplasmic_target)
        view.cytoplasmic_target[slot] *= real(0.5);
    resident_copy_columns(view, slot, daughter_slot);
    view.rule_state.inherit(slot, daughter_slot);
    daughter.id = daughter_id;
    if (view.custom_width)
    {
        auto* parent_values = resident_custom(view, slot);
        auto* daughter_values = resident_custom(view, daughter_slot);
        for (unsigned int i = 0; i < view.custom_width; ++i)
        {
            if (view.conserved_custom[i])
                parent_values[i] *= real(0.5);
            daughter_values[i] = parent_values[i];
        }
    }
    if (view.spring_counts)
        view.spring_counts[daughter_slot] = 0;
    if (view.attacks)
    {
        view.attacks[slot].time = 0.0;
        view.attacks.seed(daughter_slot);
    }
    if (view.pressure)
        view.pressure[daughter_slot] = 0.0;
    if (view.nuclei)
        view.nuclei[daughter_slot] = 1;
    daughter.remove = false;
    if (view.types[parent.type].asymmetric)
    {
        auto random = cell_random(view.seed, epoch, daughter.id, 13, 0);
        const auto* probabilities = view.asymmetric_probabilities + parent.type * view.types_count;
        for (unsigned int type = 0; type < view.types_count; ++type)
        {
            if (random <= probabilities[type])
            {
                if (type != parent.type)
                {
                    resident_change_type(view, daughter_slot, type);
                }
                break;
            }
            random -= probabilities[type];
        }
    }
    for (auto& velocity : daughter.previous_velocity)
        velocity = 0.0;
    if (view.orientation)
        random_unit_direction(cell_random(view.seed, epoch, daughter.id, 12, 0),
                              cell_random(view.seed, epoch, daughter.id, 12, 1), is_planar(dimension),
                              view.orientation[daughter_slot].axes);
    auto& parent_location = view.locations[slot];
    auto& daughter_location = view.locations[daughter_slot];
    daughter_location = parent_location;
    for (int axis = 0; axis < 3; ++axis)
    {
        move_coordinate(daughter_location.position[axis], split.displacement[axis]);
        move_coordinate(parent_location.position[axis], -real(0.5) * split.displacement[axis]);
    }
    resident_rebin(view, daughter_location, daughter, grids);
    resident_rebin(view, parent_location, parent, grids);
    resident_append_to_bin(view, daughter_slot, daughter_location.mechanics_voxel);
    resident_commit_bin(view, slot);
}

struct resident_population_event
{
    resident_view view;
    unsigned int mask = division_event | removal_event | stop_attack_event;

    KOKKOS_FUNCTION bool operator()(cell_slot row) const
    {
        if (!(view.control->population_events & mask) || view.control->exhausted || row >= view.control->count)
            return false;
        return ((mask & division_event) && view.cells[row].divide) ||
               ((mask & removal_event) && view.cells[row].remove) ||
               ((mask & stop_attack_event) && view.cells[row].attack_stop_pending);
    }
};

// Selection is stable. Reserve the entire range once so daughter IDs, slots and
// random streams are independent of the order in which blocks execute.
static void resident_reserve_births(resident_view view, const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_reserve_births", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        if (!view.control->exhausted)
        {
            view.control->reserve_daughters(view.capacity, *selected_count);
            view.control->population_events &= ~division_event;
        }
    });
}

static void resident_apply_births(std::size_t work_items, resident_view view, gpu_motion_step grids, std::uint64_t epoch,
                                             const cell_slot* parents, const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_apply_births", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        const auto births = *selected_count;
        const auto& control = *view.control;
        if (rank >= births || control.exhausted)
            return;
        resident_divide_cell(view, grids, epoch, parents[rank],
                             control.count - births + rank, control.next_id - births + rank);
    });
}

// The radix keys are dead during commit. Use them as a reverse index for
// pending removals so a displaced tail can still be removed in event order.
struct resident_removals
{
    cell_slot* slots;
    cell_slot* indices;
};

static KOKKOS_FUNCTION void resident_move_tail(const resident_view& view, cell_slot tail, cell_slot slot)
{
    if (view.custom_width)
    {
        auto* values = resident_custom(view, slot);
        const auto* tail_values = resident_custom(view, tail);
        for (unsigned int i = 0; i < view.custom_width; ++i)
            values[i] = tail_values[i];
    }
    view.cells[slot] = view.cells[tail];
    resident_copy_columns(view, tail, slot);
    view.rule_state.relocate(tail, slot);
    if (view.nuclei)
        view.nuclei[slot] = view.nuclei[tail];
    if (view.pressure)
        view.pressure[slot] = view.pressure[tail];
    if (view.orientation)
        view.orientation[slot] = view.orientation[tail];
    view.locations[slot] = view.locations[tail];
}

// These removals are in ascending slot order. Rank i would normally take
// the cell at old_count - 1 - i. Store the inverse of that assignment.
static void resident_index_removals(std::size_t work_items, resident_view view, resident_removals pending,
                                               const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_index_removals", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        const auto removed = *selected_count;
        if (view.control->exhausted || rank >= removed)
            return;
        pending.indices[pending.slots[rank]] = rank;
        if (rank == 0)
        {
            view.control->count -= removed;
            view.control->population_events = 0;
        }
    });
}

static void resident_fill_vacancies(std::size_t work_items, resident_view view, resident_removals pending,
                                               const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_fill_vacancies", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        const auto removed = *selected_count;
        if (view.control->exhausted || rank >= removed)
            return;
        const auto slot = pending.slots[rank];
        const auto keep = view.control->count;
        if (slot >= keep)
            return;

        // Only the retained prefix is written. Each missing slot follows a
        // disjoint chain through the immutable tail until it finds a survivor.
        // This produces the same permutation as sequential swap removal.
        // The old tail stays mapped until every vacancy is filled. The new
        // count bounds destinations only. The old count bounds every source.
        const auto last = keep + removed - 1;
        auto source = last - rank;
        while (view.cells[source].remove)
            source = last - pending.indices[source];
        resident_move_tail(view, source, slot);
    });
}

// Linked mechanics and swap-removal mutate state shared by multiple events.
static void resident_commit_population(resident_view view, gpu_motion_step grids, std::uint64_t epoch,
                                                  bool divide, resident_removals pending,
                                                  const cell_slot* selected_count = nullptr)
{
    Kokkos::parallel_for("resident_commit_population", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        auto& control = *view.control;
        const bool ordered_removals = !divide && selected_count;
        auto removal_count = ordered_removals ? *selected_count : control.interaction_removals;
        if (control.exhausted || !(ordered_removals ? removal_count : control.population_events))
            return;
        control.population_events = 0;
        auto* removals = pending.slots;
        if (!divide)
            for (cell_slot i = 0; i < removal_count; ++i)
            {
                const auto slot = removals[i];
                view.cells[slot].remove = true;
                pending.indices[slot] = i;
            }
        if (divide)
        {
            const auto events = *selected_count;
            for (cell_slot event = 0; event < events; ++event)
            {
                const auto row = removals[event];
                if (view.cells[row].attack_stop_pending)
                {
                    resident_stop_attack(view, row);
                    view.cells[row].attack_stop_pending = false;
                }
                if (view.cells[row].divide)
                {
                    if (!control.reserve_daughters(view.capacity, 1))
                        return;
                    resident_divide_cell(view, grids, epoch, row, control.count - 1, control.next_id - 1);
                }
            }
            removal_count = 0;
            for (cell_slot event = 0; event < events; ++event)
            {
                const auto row = removals[event];
                if (view.cells[row].remove)
                {
                    pending.indices[row] = removal_count;
                    removals[removal_count++] = row;
                }
            }
        }

        for (cell_slot i = 0; i < removal_count; ++i)
        {
            const auto slot = removals[i];
            resident_disconnect(view, slot);
            resident_remove_from_bin(view, slot);
            const auto tail = --control.count;
            if (slot != tail)
            {
                if (view.cells[tail].remove)
                {
                    const auto tail_removal = pending.indices[tail];
                    removals[tail_removal] = slot;
                    pending.indices[slot] = tail_removal;
                }
                resident_relocate_edges(view, tail, slot);
                resident_move_tail(view, tail, slot);
                if (view.members)
                {
                    const auto member = view.members[tail];
                    view.members[slot] = member;
                    resident_replace_bin_slot(view, slot, member);
                }
            }
        }
    });
}
} // namespace BioFVM
