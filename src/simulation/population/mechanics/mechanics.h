#pragma once

#include "simulation/cell/mechanics/motion/guidance.h"
#include "simulation/cell/fate/cycle/response.h"
#include "simulation/population/mechanics/contacts/interactions.h"
#include "simulation/population/mechanics/contacts/rule_contacts.h"
#include "simulation/population/mechanics/contacts/pair_geometry.h"
#include "simulation/cell/mechanics/motion/movement.h"
#include "simulation/spatial/bin_membership.h"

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
    real* reach;
    axial_extent* axial;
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
            const auto relative = view.rule_value(row, resident_behavior::adhesion_distance, 0, type.relative_reach);
            const auto radius = view.mechanical_radius(row);
            const auto reach = gpu::rounded_product(radius, relative);
            if (contacts.axial)
                contacts.axial[row] = view.axial(row);
            if (contacts.reach)
                contacts.reach[row] = reach;
            if (voxel >= 0)
                extent = fmax(radius, reach);
            if (pairs)
                pairs[row] = {radius, cell.type, cell.movable && !cell.outside, type.wall};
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
            pair = {view.mechanical_radius(row)};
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
    const auto original = location;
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
    if (view.well.grid && !view.well.permits_move(view.frame, original.position, location.position))
    {
        location = original;
        for (auto& rate : cell.previous_velocity) rate = 0;
        return;
    }
    resident_rebin(view, location, cell, motion);
    if (view.axial_depth)
    {
        const auto voxel = location.diffusion_voxel;
        const auto scale = voxel < 0 ? real(1) : view.well.section.height_scale(voxel);
        view.plate[row].move(view.plate_types[cell.type], force[2], motion.current_scale + motion.previous_scale,
                             view.axial_depth * scale, view.axial(row).half_height);
    }
}

struct chemotaxis_weights
{
    const resident_view& view;
    cell_slot row;
    std::size_t first;

    KOKKOS_FUNCTION real operator[](std::size_t index) const
    {
        const auto base = view.chemotaxis[index];
        return view.rule_program.changes_chemotaxis ?
            view.rule_value(row, resident_behavior::chemotaxis, static_cast<unsigned int>(index - first), base) : base;
    }
};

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
        input.bias = view.rule_value(row, resident_behavior::migration_bias, 0, input.bias);
        input.draw.persistence_time = view.rule_value(
            row, resident_behavior::persistence_time, 0, input.draw.persistence_time);
        input.draw.cell_id = cell.id;
        if (input.mode == gpu_motility_bias::none && view.bias_direction)
            for (int axis = 0; axis < 3; ++axis)
                input.bias_direction[axis] = view.bias_direction[row].axes[axis];
        gpu_motility_output motility;
        const chemotaxis_weights sensitivities{view, row, input.weight_offset};
        compute_motility(density, nx, ny, nz, voxels, spacing, input, sensitivities, motility,
                         {epoch, view.seed, dt, true, distribution});
        if (motility.redrawn)
        {
            if (type.matrix_guidance > 0)
                guide_along_fibers(motility.velocity, view.fibers[voxel], type.matrix_guidance, input.draw.restrict_to_2D);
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

    KOKKOS_FUNCTION void touch(cell_slot other) const { observe.touch(other); }

    KOKKOS_FUNCTION void operator()(cell_slot other, unsigned int draw)
    {
        observe(other, draw);
        propose(other, draw);
    }
};

template <bool implicit_bins, bool custom_motion, bool observe_contacts, bool rule_driven_attack, bool dynamic_parameters, class Cell,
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
            observe_stationary_contacts<implicit_bins, dynamic_parameters>(view, row, geometry_row, pairs, observe);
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
                visit_pairs<false, implicit_bins, dynamic_parameters>(pairs, geometry_row, result, nullptr,
                    resident_mechanics_contact<spatial_geometry, rule_driven_attack>{observe, contact});
            else
                visit_pairs<false, implicit_bins, dynamic_parameters>(pairs, geometry_row, result, nullptr, contact);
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
            visit_pairs<false, implicit_bins, dynamic_parameters>(pairs, geometry_row, result, nullptr, observe);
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
