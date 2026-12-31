#pragma once

#include "simulation/mechanics/motion/guidance.h"
#include "simulation/cell/fate/cycle/response.h"
#include "simulation/mechanics/population/contacts/interactions.h"
#include "simulation/mechanics/population/contacts/rule_contacts.h"
#include "simulation/mechanics/population/contacts/pair_geometry.h"
#include "simulation/mechanics/motion/movement.h"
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
struct pack_mechanics_row
{
    unsigned int total_blocks;
    resident_runtime runtime;
    resident_spatial_membership spatial;
    resident_kinematics kinematics;
    resident_cell_rows cells;
    resident_cycle cycle;
    resident_rule_program_view rule_program;
    resident_rule_state rule_state;
    resident_footprints footprints;
    resident_plate_attachment plate;
    resident_pair_cell* pairs;
    real* voxel_reach;
    resident_contact_geometry contacts;
    cell_slot* keys;
    cell_slot* slots;
    unsigned int* masks;

    pack_mechanics_row(unsigned int blocks, const resident_view& view, resident_pair_cell* pair_cells, real* reach,
                        resident_contact_geometry geometry, cell_slot* row_keys, cell_slot* row_slots, unsigned int* row_masks)
        : total_blocks(blocks), runtime(view.runtime), spatial(view.spatial), kinematics(view.kinematics),
          cells(view.cells), cycle(view.cycle), rule_program(view.rule_program), rule_state(view.rule_state),
          footprints(view.footprints), plate(view.plate), pairs(pair_cells), voxel_reach(reach), contacts(geometry),
          keys(row_keys), slots(row_slots), masks(row_masks)
    {
    }

    KOKKOS_FUNCTION real operator()(cell_slot row) const
    {
        const auto active = runtime.control->count;
        const auto voxel = row >= active ? -1 :
            (spatial.members ? spatial.members[row].voxel : kinematics.location(row).mechanics_voxel);
        if (keys && row < runtime.capacity)
        {
            keys[row] = voxel < 0 ? contacts.voxels : static_cast<unsigned int>(voxel);
            if (slots)
                slots[row] = row;
            if (masks && voxel >= 0)
            {
                const auto bin = static_cast<unsigned int>(voxel);
                set_bits(masks + bin / 32, 1u << (bin % 32), runtime.distributed);
            }
        }
        if (contacts.population)
        {
            if (row == 0)
                *contacts.population = active;
            if (contacts.heads)
                for (std::size_t voxel_index = row; voxel_index < contacts.voxels;
                     voxel_index += static_cast<std::size_t>(total_blocks) * resident_block)
                    contacts.heads[voxel_index] = spatial.heads[voxel_index];
            if (row < active)
            {
                contacts.ids[row] = cells[row].id;
                if (contacts.locations)
                    contacts.locations[row] = kinematics.location(row);
                if (contacts.members)
                    contacts.members[row] = spatial.members[row];
            }
        }
        real extent = 0.0;
        if (row < active)
        {
            const auto& cell = cells[row];
            const auto& type = cycle.types[cell.type];
            const auto base = type.relative_reach;
            const auto& rate_cache = rule_program.rates;
            const auto relative = rate_cache.offsets
                ? rate_cache.resolve(cell.type, {resident_behavior::adhesion_distance, 0}, rule_state.rates_at(row), base)
                : base;
            const auto radius = footprints.radius(row, cell.volume.radius);
            const auto reach_value = gpu::rounded_product(radius, relative);
            if (contacts.axial)
                contacts.axial[row] = axial_extent::from_plate(plate.at(row).gap_um, cell.volume.total_volume,
                                                               cell.volume.radius, footprints.area(row));
            if (contacts.reach)
                contacts.reach[row] = reach_value;
            if (voxel >= 0)
                extent = fmax(radius, reach_value);
            if (pairs)
                pairs[row] = {radius, cell.type, cell.movable && !cell.outside, type.wall};
        }
        if (voxel_reach && extent > 0.0)
        {
            auto* reach = reinterpret_cast<real_bits*>(voxel_reach + voxel);
            const auto value = Kokkos::bit_cast<real_bits>(extent);
            raise_maximum(reach, value, runtime.distributed);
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

    Kokkos::parallel_for("pack_mechanics_reach", RowRange(space, 0, blocks), KOKKOS_LAMBDA(std::size_t offset) {
        const auto block = first + static_cast<unsigned int>(offset);
        real maximum = real(0);
        const auto base = static_cast<cell_slot>(block) * resident_block;
        for (unsigned int lane = 0; lane < resident_block; ++lane)
            maximum = Kokkos::max(maximum, pack(base + lane));
        auto rounded = static_cast<float>(maximum);
        if (rounded < maximum)
            rounded = Kokkos::nextafter(rounded, std::numeric_limits<float>::infinity());
        block_reach[block] = rounded;
    });
}

template <class Cell>
static void resident_pack_sorted_geometry(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                          resident_view view, const cell_slot* rows, Cell* pairs,
                                          spatial_xyz* positions)
{
    Kokkos::parallel_for("resident_pack_sorted_geometry", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        if (rank >= view.runtime.control->count)
            return;
        const auto row = rows[rank];
        const auto& xyz = view.kinematics.location(row).position;
        positions[rank] = {{xyz[0], xyz[1], xyz[2]}};
        auto& pair = pairs[rank];
        if constexpr (std::is_same_v<Cell, single_type_radius>)
            pair = {view.mechanical_radius(row)};
        else
            pair = resident_force_input(view, row);
    });
}

static KOKKOS_FUNCTION void resident_integrate_motion(const resident_view& view, cell_slot row,
    const real* force, gpu_motion_step motion, bool includes_motility, spatial_dimension dimension)
{
    auto& cell = view.cells[row];
    if (cell.outside || !cell.movable)
        return;
    auto& location = view.kinematics.location(row);
    if (!view.kinematics.integrate(row, cell.kinematics, location, force, motion, includes_motility,
                                   dimension, view.environment.well))
        return;
    resident_rebin(view, location, cell, motion);
    if (view.environment.axial_depth)
    {
        const auto voxel = location.diffusion_voxel;
        const auto scale = voxel < 0 ? real(1) : view.environment.well.section.height_scale(voxel);
        view.plate.move(row, view.environment.types[cell.type], force[2], motion.current_scale + motion.previous_scale,
                        view.environment.axial_depth * scale, view.axial(row).half_height);
    }
}

struct chemotaxis_weights
{
    const resident_view& view;
    cell_slot row;
    std::size_t first;

    KOKKOS_FUNCTION real operator[](std::size_t index) const
    {
        const auto base = view.kinematics.chemotaxis(index);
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
    const auto& type = view.cycle.types[cell.type];
    const auto voxel = view.kinematics.location(row).diffusion_voxel;
    if (type.motile && cell.death < 0 && voxel >= 0)
    {
        auto input = type.motility;
        input.voxel = static_cast<unsigned int>(voxel);
        if (input.temporal)
        {
            input.adaptation = view.temporal_adaptation.value(row);
            input.twiddle_remaining = view.temporal_twiddle.value(row);
            input.memory = view.temporal_memory.value(row);
            input.run_persistence = view.temporal_persistence.value(row);
        }
        view.kinematics.prepare(row, input);
        input.bias = view.rule_value(row, resident_behavior::migration_bias, 0, input.bias);
        input.draw.persistence_time = view.rule_value(
            row, resident_behavior::persistence_time, 0, input.draw.persistence_time);
        input.draw.cell_id = cell.id;
        gpu_motility_output motility{};
        const chemotaxis_weights sensitivities{view, row, input.weight_offset};
        compute_motility(density, nx, ny, nz, voxels, spacing, input, sensitivities, motility,
                         {epoch, view.runtime.seed, dt, true, distribution});
        if (input.temporal)
        {
            view.temporal_adaptation.assign(row, motility.adaptation);
            view.temporal_twiddle.assign(row, motility.twiddle_remaining);
            view.temporal_memory.assign(row, motility.memory);
            view.temporal_persistence.assign(row, motility.persistence);
        }
        if (motility.redrawn)
        {
            if (type.matrix_guidance > 0)
                guide_along_fibers(motility.velocity, view.environment.fibers[voxel], type.matrix_guidance, input.draw.restrict_to_2D);
            view.kinematics.redraw(row, motility);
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

template <bool implicit_bins, bool observe_contacts, bool rule_driven_attack, bool dynamic_parameters, class Cell,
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
        if (rank >= view.runtime.capacity || (spatial_geometry && rank >= view.runtime.control->count))
            return;
        const auto row = spatial_geometry ? pairs.voxel_cells[rank] : rank;
        if (!implicit_bins && order && row < view.runtime.capacity)
        {
            order[row] = gpu_no_cell;
            ordered_slots[row] = row;
        }
        if (row >= view.runtime.control->count || view.runtime.control->exhausted)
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
            if (!implicit_bins && view.attacks && !cell.outside && cell.death < 0 && view.attacks.target(row) != gpu_no_contact)
            {
                events[row] = {gpu_no_contact, gpu_no_contact, view.attacks.target(row), false};
                order[row] = cell.id;
            }
            return;
        }
        auto& cell = view.cells[row];
        resident_update_motility(view, row, density, nx, ny, nz, voxels, spacing, dt, epoch);
        gpu_pair_result result{};
        if (!implicit_bins && events && cell.death < 0)
        {
            events[row] = {gpu_no_contact, gpu_no_contact, view.attacks ? view.attacks.target(row) : gpu_no_contact, false};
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
                claim_minimum(claims + target, key, view.runtime.distributed);
            };
            submit(contact.event.ingest);
            submit(contact.event.fuse);
            if (contact.event.ingest != gpu_no_contact || contact.event.fuse != gpu_no_contact ||
                contact.event.attack != gpu_no_contact)
                order[row] = cell.id;
        }
        else
            visit_pairs<false, implicit_bins, dynamic_parameters>(pairs, geometry_row, result, nullptr, observe);
        view.kinematics.record_pressure(row, result.pressure);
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
        if (row < view.runtime.control->count && !view.runtime.control->exhausted)
            resident_integrate_motion(view, row, velocities[row].axes, motion, springs, motion.diffusion_grid.dimension);
    });
}
} // namespace BioFVM
