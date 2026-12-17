#pragma once

#include "interactions.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace BioFVM
{
template<class T>
void maximum_reach(const T* values, T* result, std::size_t count)
{
    Kokkos::View<T, DeviceSpace, Kokkos::MemoryUnmanaged> output(result);
    Kokkos::parallel_reduce("maximum_reach", RowRange(ExecutionSpace{}, 0, count),
        KOKKOS_LAMBDA(std::size_t i, T& maximum) { maximum = Kokkos::max(maximum, values[i]); },
        Kokkos::Max<T, DeviceSpace>(output));
}
struct resident_contact_geometry
{
    gpu_cell_location* locations;
    mechanics_membership_link* members;
    cell_slot* heads;
    cell_slot* population;
    gpu_cell_id* ids;
    unsigned int voxels;
};

struct pack_mechanics_row
{
    unsigned int total_blocks;
    resident_view view;
    resident_pair_cell* pairs;
    real* voxel_reach;
    resident_contact_geometry contacts;
    cell_slot* keys;
    cell_slot* slots;
    unsigned int* masks;

    KOKKOS_FUNCTION real operator()(cell_slot row) const
    {
        const auto active = view.control->count;
        const auto voxel = row >= active ? -1 :
            (view.members ? view.members[row].voxel : view.locations[row].mechanics_voxel);
        if (keys && row < view.capacity)
        {
            keys[row] = voxel < 0 ? contacts.voxels : static_cast<unsigned int>(voxel);
            if (slots)
                slots[row] = row;
            if (masks && voxel >= 0)
            {
                const auto bin = static_cast<unsigned int>(voxel);
                resident_set_bits(masks + bin / 32, 1u << (bin % 32), view.distributed);
            }
        }
        if (contacts.population)
        {
            if (row == 0)
                *contacts.population = active;
            if (contacts.heads)
                for (std::size_t voxel = row; voxel < contacts.voxels;
                     voxel += static_cast<std::size_t>(total_blocks) * resident_block)
                    contacts.heads[voxel] = view.heads[voxel];
            if (row < active)
            {
                contacts.ids[row] = view.cells[row].id;
                if (contacts.locations)
                    contacts.locations[row] = view.locations[row];
                if (contacts.members)
                    contacts.members[row] = view.members[row];
            }
        }
        real extent = 0.0;
        if (row < active)
        {
            const auto& cell = view.cells[row];
            const auto& type = view.types[cell.type];
            if (voxel >= 0)
                extent = fmax(cell.radius, cell.radius * type.relative_reach);
            if (pairs)
                pairs[row] = {cell.radius, cell.type, cell.movable && !cell.outside, type.wall};
        }
        if (voxel_reach && extent > 0.0)
        {
            // Nonnegative IEEE values sort in the same order as their unsigned bits.
            auto* reach = reinterpret_cast<real_bits*>(voxel_reach + voxel);
            const auto value = Kokkos::bit_cast<real_bits>(extent);
            raise_maximum(reach, value, view.distributed);
        }
        return extent;
    }
};

static void resident_pack_mechanics(const ExecutionSpace& space, unsigned int first, unsigned int blocks,
                                    pack_mechanics_row pack, float* block_reach)
{
    if (!block_reach)
    {
        const auto start = static_cast<std::size_t>(first) * resident_block;
        Kokkos::parallel_for("pack_mechanics", RowRange(space, start, start + std::size_t(blocks) * resident_block),
                             KOKKOS_LAMBDA(std::size_t row) { pack(static_cast<cell_slot>(row)); });
        return;
    }

    using Teams = Kokkos::TeamPolicy<ExecutionSpace>;
    Kokkos::parallel_for("pack_mechanics_reach", Teams(space, blocks, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Teams::member_type& team) {
            const auto block = first + team.league_rank();
            real maximum;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, resident_block),
                [&](unsigned int lane, real& reach) {
                    const auto row = static_cast<cell_slot>(block) * resident_block + lane;
                    reach = Kokkos::max(reach, pack(row));
                }, Kokkos::Max<real>(maximum));
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                // Narrow outward so the neighbor search never misses a candidate.
                auto rounded = static_cast<float>(maximum);
                if (rounded < maximum)
                    rounded = Kokkos::nextafter(rounded, std::numeric_limits<float>::infinity());
                block_reach[block] = rounded;
            });
        });
}

template <class Cell>
static void resident_pack_sorted_geometry(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                          resident_view view, const cell_slot* rows, Cell* pairs,
                                          spatial_xyz* positions)
{
    Kokkos::parallel_for("resident_pack_sorted_geometry", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        if (rank >= view.control->count)
            return;
        const auto row = rows[rank];
        const auto& xyz = view.locations[row].position;
        positions[rank] = {{xyz[0], xyz[1], xyz[2]}};
        auto& pair = pairs[rank];
        if constexpr (std::is_same_v<Cell, single_type_radius>)
            pair = {view.cells[row].radius};
        else
            pair = resident_force_input(view, row);
    });
}

static KOKKOS_FUNCTION void resident_integrate_motion(const resident_view& view, cell_slot row,
    const real* force, gpu_motion_step motion, bool springs, spatial_dimension dimension)
{
    auto& cell = view.cells[row];
    if (cell.outside || !cell.movable)
        return;
    auto& location = view.locations[row];
    const auto motility = springs ? resident_direction{} : view.motility_or_zero(row);
    for (int axis = 0; axis < active_axes(dimension); ++axis)
    {
        const auto velocity = springs ? force[axis] : force[axis] + motility.axes[axis];
        move_coordinate(location.position[axis], motion.current_scale * velocity,
                        motion.previous_scale * cell.previous_velocity[axis]);
        cell.previous_velocity[axis] = velocity;
    }
    if (is_planar(dimension))
        cell.previous_velocity[2] = 0;
    resident_rebin(view, location, cell, motion);
}

template<class Position, class Cell>
static pair_geometry<Cell, Position, float> resident_fine_pairs(
    const gpu_resident_cells& p, const Position* positions, const Cell* cells)
{
    return {p.motion.mechanics_grid, cells, positions, nullptr, nullptr,
        p.mechanics_index.ranges, p.mechanics_index.sorted_slots, nullptr, nullptr,
        p.affinities.data(), nullptr, p.types_count, nullptr, nullptr, p.compact_maximum_extent.data(),
        p.view.types, p.type_pair_strengths.data(), p.mechanics_index.occupied()};
}

template<class Operation>
static void with_spatial_cells(gpu_resident_cells& p, Operation operation)
{
    if (p.radii)
        operation(p.radii);
    else
        operation(p.pairs.data());
}

static KOKKOS_FUNCTION void resident_update_motility(const resident_view& view, cell_slot row,
    const real* density, unsigned int nx, unsigned int ny, unsigned int nz, unsigned int voxels,
    gpu_gradient_spacing spacing, real dt, std::uint64_t epoch,
    direction_distribution distribution = direction_distribution::uniform_sphere)
{
    const auto& cell = view.cells[row];
    const auto& type = view.types[cell.type];
    const auto voxel = view.locations[row].diffusion_voxel;
    if (type.motile && cell.death < 0 && voxel >= 0)
    {
        auto input = type.motility;
        input.voxel = static_cast<unsigned int>(voxel);
        if (view.migration_speed)
            input.speed = view.migration_speed[row];
        input.draw.cell_id = cell.id;
        if (input.mode == gpu_motility_bias::none && view.bias_direction)
            for (int axis = 0; axis < 3; ++axis)
                input.bias_direction[axis] = view.bias_direction[row].axes[axis];
        gpu_motility_output motility;
        compute_motility(density, nx, ny, nz, voxels, spacing, input, view.chemotaxis, motility,
                         {epoch, view.seed, dt, true, distribution});
        if (motility.redrawn)
        {
            auto& direction = *view.motility_at(row);
            for (int axis = 0; axis < 3; ++axis)
            {
                if (view.bias_direction)
                    view.bias_direction[row].axes[axis] = motility.bias_direction[axis];
                direction.axes[axis] = motility.velocity[axis];
            }
        }
    }
}

template<bool sorted, bool rule_driven_attack>
struct resident_mechanics_contact
{
    resident_rule_contacts<sorted> observe;
    resident_contact_event<rule_driven_attack> propose;

    KOKKOS_FUNCTION void operator()(cell_slot other, unsigned int draw)
    {
        observe(other, draw);
        propose(other, draw);
    }
};

template <bool implicit_bins, bool custom_motion, bool observe_contacts, bool rule_driven_attack, class Cell,
          class Position, class Reach>
static void resident_mechanics(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                               resident_view view, pair_geometry<Cell, Position, Reach> pairs,
                               resident_velocity* velocities, unsigned int* contact_counts, const real* density,
                               unsigned int nx, unsigned int ny, unsigned int nz, unsigned int voxels,
                               gpu_gradient_spacing spacing, real dt, std::uint64_t epoch,
                               gpu_interaction_result* events, unsigned long long* claims, gpu_cell_id* order,
                               cell_slot* ordered_slots, gpu_motion_step motion)
{
    Kokkos::parallel_for("resident_mechanics", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        auto rank = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        constexpr bool spatial_geometry = std::is_same_v<Position, spatial_xyz>;
        if (rank >= view.capacity || (spatial_geometry && rank >= view.control->count))
            return;
        const auto row = spatial_geometry ? pairs.voxel_cells[rank] : rank;
        if (!implicit_bins && order && row < view.capacity)
        {
            order[row] = gpu_no_cell;
            ordered_slots[row] = row;
        }
        if (row >= view.control->count || view.control->exhausted)
            return;
        const auto observe = begin_rule_contacts<observe_contacts, spatial_geometry>(view, row, pairs.voxel_cells);
        const auto geometry_row = spatial_geometry ? rank : row;
        if (!view.cells[row].movable || view.cells[row].outside)
        {
            if constexpr (observe_contacts)
                observe_stationary_contacts<implicit_bins>(view, row, geometry_row, pairs, observe);
            if (!spatial_geometry)
                velocities[row] = {};
            if (contact_counts)
                contact_counts[row] = 0;
            const auto& cell = view.cells[row];
            if (!implicit_bins && view.attacks && !cell.outside && cell.death < 0 && view.attacks[row].target != gpu_no_contact)
            {
                events[row] = {gpu_no_contact, gpu_no_contact, view.attacks[row].target, false};
                order[row] = cell.id;
            }
            return;
        }
        auto& cell = view.cells[row];
        if (!custom_motion || !view.types[cell.type].deferred_motility)
            resident_update_motility(view, row, density, nx, ny, nz, voxels, spacing, dt, epoch);
        gpu_pair_result result{};
        if (!implicit_bins && events && cell.death < 0)
        {
            events[row] = {gpu_no_contact, gpu_no_contact, view.attacks ? view.attacks[row].target : gpu_no_contact, false};
            bool blocked = false;
            resident_contact_event<rule_driven_attack> contact{view, row, cell, dt, epoch, events[row], blocked};
            if constexpr (observe_contacts)
                visit_pairs<false, implicit_bins>(pairs, geometry_row, result, nullptr,
                    resident_mechanics_contact<spatial_geometry, rule_driven_attack>{observe, contact});
            else
                visit_pairs<false, implicit_bins>(pairs, geometry_row, result, nullptr, contact);
            const auto submit = [&](cell_slot target) {
                if (target == gpu_no_contact)
                    return;
                const auto key = static_cast<unsigned long long>(cell.id);
                claim_minimum(claims + target, key, view.distributed);
            };
            submit(contact.event.ingest);
            submit(contact.event.fuse);
            if (contact.event.ingest != gpu_no_contact || contact.event.fuse != gpu_no_contact ||
                contact.event.attack != gpu_no_contact)
                order[row] = cell.id;
        }
        else
            visit_pairs<false, implicit_bins>(pairs, geometry_row, result, nullptr, observe);
        if (view.pressure)
            view.pressure[row] = result.pressure;
        if (spatial_geometry)
            resident_integrate_motion(view, row, result.velocity, motion, false, motion.diffusion_grid.dimension);
        else
            velocities[row] = {{result.velocity[0], result.velocity[1], result.velocity[2]}};
        if (contact_counts)
            contact_counts[row] = result.contacts;
    });
}

static void resident_propose_detachment(std::size_t work_items, resident_view view, cell_slot* candidates,
                                                    real dt, std::uint64_t epoch)
{
    Kokkos::parallel_for("resident_propose_detachment", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = static_cast<cell_slot>(flat);
        if (slot >= view.control->count)
            return;
        const auto& cell = view.cells[slot];
        const auto probability = view.types[cell.type].detach_rate * dt;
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
        if (view.spring_counts[slot] < type.attachment_limit &&
            view.spring_counts[other] < view.types[target.type].attachment_limit &&
            event_occurs(type.attach_rate * dt * pair_affinity(pairs, slot, target.type),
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
            if (type.attach_rate > 0.0 && view.spring_counts[slot] < type.attachment_limit)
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
        const auto elasticity = view.types[type].elasticity;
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
            const auto their = view.types[other_type].elasticity * pair_affinity(pairs, other, type);
            const auto strength = sqrt(own * their);
            for (int axis = 0; axis < 3; ++axis)
                velocity[axis] += strength * coordinate_delta(view.locations[other].position[axis],
                                                              view.locations[slot].position[axis]);
        }
    });
}

static void resident_move(const ExecutionSpace& space, std::size_t work_items, unsigned int first, resident_view view,
                          const resident_velocity* velocities, gpu_motion_step motion, bool springs)
{
    Kokkos::parallel_for("resident_move", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto row = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        if (row < view.control->count && !view.control->exhausted)
            resident_integrate_motion(view, row, velocities[row].axes, motion, springs, motion.diffusion_grid.dimension);
    });
}
} // namespace BioFVM
