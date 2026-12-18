#pragma once

#include "field_exchange.h"
#include "lifecycle.h"
#include "mechanics/attack_commit.h"
#include "mechanics/mechanics.h"
#include "mechanics/springs.h"
#include "phenotype/phenotype_dispatch.h"
#include "simulation/extensions/dispatch.h"
#include "simulation/spatial/spatial_forces.h"
#include "simulation/spatial/spatial_index.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace BioFVM
{
static void advance_transport(gpu_resident_cells& p, real diffusion_dt, bool reuse_inputs)
{
    auto& field = p.field;
    enqueue_LOD(&field, fixed_face_finalization::after_exchange);
    const auto blocks = resident_blocks(p.work_rows);
    auto& diffusion = p.diffusion_index;
    auto* inputs = secretion_buffer(p);
    if (p.diffusion_index_dirty)
    {
        // Skip a one-use gather if this step will invalidate the index again.
        if (!reuse_inputs && !field.devices.multiple())
            inputs = nullptr;
        field.devices.dispatch(p.cell_scope, blocks,
                               [&](const ExecutionSpace& space, auto first, auto count)
                               {
                                   resident_pack_diffusion_keys(
                                       space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                       field.p.nv, p.moved_slots,
                                       p.partitions.active(p.work_rows) ? nullptr : diffusion.slots.front());
                               });
        resident_build_index(p, diffusion, field.p.nv, blocks);
        if (inputs && !diffusion.staged)
            field.devices.dispatch(p.cell_scope, blocks,
                                   [&](const ExecutionSpace& space, auto first, auto count)
                                   {
                                       gather_secretion(space, static_cast<std::size_t>(count) * resident_block, first,
                                                        p.view, diffusion.sorted_slots, inputs);
                                   });
        p.diffusion_index_dirty = false;
    }
    if (diffusion.layout == bin_layout::sorted_keys)
        enqueue_secretion<true>(p, diffusion_dt, inputs);
    else
        enqueue_secretion<false>(p, diffusion_dt, inputs);
    enqueue_fixed_field_faces(field);
}

static void advance_phenotype(gpu_resident_cells& p, real phenotype_dt)
{
    const auto blocks = resident_blocks(p.work_rows);
    p.diffusion_index_dirty = true;
    ++p.phenotype_epoch;
    update_phenotype_rows(p, phenotype_dt);
    const auto select_events = [&](unsigned int mask) {
        select_rows<cell_slot>(nullptr, p.moved_slots, p.moved_count.data(), p.work_rows,
                               resident_population_event{p.view, mask});
    };
    const resident_removals pending{p.moved_slots, p.bin_keys};
    if (p.independent_events)
    {
        const bool reserve_pages = p.can_divide && p.columns.paged();
        cell_slot reserved = 0;
        if (p.can_divide)
        {
            select_events(division_event);
            resident_reserve_births(p.view, p.moved_count.data());
            if (reserve_pages)
            {
                // Reserve IDs first. Back every daughter row before the first
                // write, even when a single step crosses several page batches.
                reserved = resident_cell_count(p);
                p.columns.resize(reserved, std::max(p.work_rows, p.contact_rows));
            }
            resident_apply_births(static_cast<std::size_t>(blocks) * resident_block, p.view, p.motion, p.phenotype_epoch,
                p.moved_slots, p.moved_count.data());
        }
        // New daughters cannot be marked for removal in their birth phase.
        // Scan the original prefix before updating the next launch size.
        select_events(removal_event);
        resident_index_removals(static_cast<std::size_t>(blocks) * resident_block, p.view, pending, p.moved_count.data());
        resident_fill_vacancies(static_cast<std::size_t>(blocks) * resident_block, p.view, pending, p.moved_count.data());
        if (p.refresh_work_rows)
        {
            // Reserve-before-birth and post-compaction counts both join prior
            // stream work. Reuse whichever barrier this model already needs.
            const auto rows = reserve_pages ? reserved : resident_cell_count(p);
            if (!reserve_pages && p.columns.paged())
                p.columns.resize(rows, p.contact_rows);
            schedule_population(p, rows, p.view.capacity);
        }
    }
    else
    {
        select_events(division_event | removal_event | stop_attack_event);
        resident_commit_population(p.view, p.motion, p.phenotype_epoch, true,
            pending, p.moved_count.data());
    }
}

static void advance_mechanics(gpu_resident_cells& p, real mechanics_dt, bool phenotype_due)
{
    const auto blocks = resident_blocks(p.work_rows);
    auto& field = p.field;
    p.diffusion_index_dirty = true;
    auto motion = p.motion;
    const auto weights = adams_bashforth_weights(mechanics_dt, p.previous_mechanics_dt);
    motion.current_scale = weights.current;
    motion.previous_scale = weights.previous;
    p.previous_mechanics_dt = mechanics_dt;
    ++p.mechanics_epoch;
    if (p.capture_contacts)
        p.contact_rows = p.work_rows;
    const resident_contact_geometry contacts{p.contact_locations.data(), p.contact_members.data(),
        p.contact_heads.data(), p.contact_population.data(), p.contact_ids, p.mechanics_voxels};
    const auto compact = !p.view.members;
    const auto& masks = p.mechanics_index.masks;
    if (masks.data())
        fill_bytes(masks.data(), 0, masks.capacity() * sizeof(*masks.data()));
    const pack_mechanics_row pack{blocks, p.view, p.implicit_mechanics_bins ? nullptr : p.pairs.data(),
        p.voxel_reach.data(), contacts, compact ? p.moved_slots : nullptr,
        p.partitions.active(p.work_rows) ? nullptr : p.mechanics_index.slots.front(), masks.data()};
    field.devices.dispatch(p.cell_scope, blocks, [&](const ExecutionSpace& space, auto first, auto count) {
        resident_pack_mechanics(space, first, count, pack, p.block_reach.data());
    });
    if (p.implicit_mechanics_bins)
    {
        maximum_reach(p.block_reach.data(), p.compact_maximum_extent.data(), blocks);
    }
    else
        maximum_reach(p.voxel_reach.data(), p.maximum_extent.data(), p.mechanics_voxels);
    if (compact)
        resident_build_index(p, p.mechanics_index, p.mechanics_voxels, blocks);
    const resident_pair_view view{p.motion.mechanics_grid, p.pairs.data(), p.view.locations, p.centers.data(), p.voxel_reach.data(),
        p.mechanics_index.ranges, p.mechanics_index.sorted_slots, p.neighbor_offsets.data(), p.neighbors.data(), p.affinities.data(), nullptr,
        p.types_count, p.heads.data(), p.members.data(), p.maximum_extent.data(), p.view.types, p.type_pair_strengths.data()};
    const bool interactions = p.interaction_events.data() != nullptr;
    if (p.interaction_claims.data())
        fill_bytes(p.interaction_claims.data(), 0xff,
            p.view.capacity * sizeof(unsigned long long));
    const auto with_contact_observation = [&](auto launch) {
        if (p.view.rule_state.observes_contacts())
            launch(std::true_type{});
        else
            launch(std::false_type{});
    };
    const auto launch_mechanics = [&](auto implicit, auto custom_motion, const auto& geometry)
    {
        with_contact_observation(
            [&](auto observe)
            {
                const auto launch = [&](auto attack)
                {
                    field.devices.dispatch(
                        p.cell_scope, blocks,
                        [&](const ExecutionSpace& space, auto first, auto count)
                        {
                            resident_mechanics<decltype(implicit)::value, decltype(custom_motion)::value,
                                               decltype(observe)::value, decltype(attack)::value>(
                                space, static_cast<std::size_t>(count) * resident_block, first, p.view, geometry,
                                p.velocities.data(), p.contact_counts, field.concentrations.data(), field.p.nx,
                                field.p.ny, field.p.nz, field.p.nv, p.spacing, mechanics_dt, p.mechanics_epoch,
                                p.interaction_events.data(), p.interaction_claims.data(), p.interaction_keys.data(),
                                p.moved_slots, motion);
                        });
                };
                if constexpr (!decltype(implicit)::value && !decltype(custom_motion)::value)
                    if (p.rule_driven_attacks)
                        return launch(std::true_type{});
                launch(std::false_type{});
            });
    };
    if (p.implicit_mechanics_bins)
    {
        with_spatial_cells(p, [&](auto* cells) {
            if (!p.mechanics_index.staged)
                field.devices.dispatch(p.cell_scope, blocks,
                                       [&](const ExecutionSpace& space, auto first, auto count)
                                       {
                                           resident_pack_sorted_geometry(
                                               space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                               p.mechanics_index.sorted_slots, cells, p.sorted_positions);
                                       });
            const auto geometry = resident_fine_pairs(p, p.sorted_positions, cells);
            if (!p.velocities.data())
                return launch_mechanics(std::true_type{}, std::false_type{}, geometry);
            with_contact_observation(
                [&](auto observe)
                {
                    field.devices.dispatch(p.cell_scope, blocks,
                                           [&](const ExecutionSpace& space, auto first, auto count)
                                           {
                                               spatial_forces<decltype(observe)::value>(
                                                   space, static_cast<std::size_t>(count) * resident_block, first,
                                                   p.view, geometry, p.velocities.data(), p.contact_counts);
                                           });
                });
        });
        if (p.velocities.data())
        {
            const auto launch_movement = [&](auto dimension)
            {
                field.devices.dispatch(p.cell_scope, blocks,
                                       [&](const ExecutionSpace& space, auto first, auto count)
                                       {
                                           integrate_rows<decltype(dimension)::value>(
                                               space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                               p.velocities.data(), field.concentrations.data(), field.p.nx, field.p.ny,
                                               field.p.nz, field.p.nv, p.spacing, mechanics_dt, p.mechanics_epoch,
                                               motion);
                                       });
            };
            if (is_planar(motion.diffusion_grid.dimension))
                launch_movement(std::integral_constant<spatial_dimension, spatial_dimension::plane_xy>{});
            else
                launch_movement(std::integral_constant<spatial_dimension, spatial_dimension::space_xyz>{});
        }
    }
    else if (p.ordered_contacts)
        launch_mechanics(std::false_type{}, std::true_type{}, view);
    else
        launch_mechanics(std::false_type{}, std::false_type{}, view);
    if (p.ordered_contacts)
        p.extensions->contacts(extensions::ContactPhase(p, mechanics_dt, phenotype_due));
    if (p.detachments.data())
    {
        resident_propose_detachment(static_cast<std::size_t>(blocks) * resident_block, p.view, p.detachments.data(), mechanics_dt, p.mechanics_epoch);
        resident_commit_springs(p.view, view, p.detachments.data(),
            mechanics_dt, p.mechanics_epoch);
    }
    const bool spring_forces = p.generic_spring_forces && p.view.spring_degree;
    if (spring_forces)
    {
        resident_spring_forces(static_cast<std::size_t>(blocks) * resident_block, p.view, view, p.velocities.data());
    }
    if (interactions)
    {
        // Reuse the idle voxel key buffers for the slot permutation. IDs
        // stay intact and removals can overwrite the input slots after sorting.
        order_events(p.interaction_keys.data(), p.ordered_interaction_keys.data(),
                     p.moved_slots, p.bin_keys, p.view.capacity);
        if (p.batched_attacks)
            enqueue_attack_batch(p, mechanics_dt);
        else if (p.independent_interactions)
        {
            resident_apply_independent_interactions(static_cast<std::size_t>(blocks) * resident_block, p.view, p.ordered_interaction_keys.data(),
                p.bin_keys, p.interaction_claims.data(), p.interaction_events.data(),
                reinterpret_cast<cell_slot*>(p.interaction_keys.data()));
            select_interaction_removals(p);
        }
        else
        {
            resident_apply_interactions(p.view, p.ordered_interaction_keys.data(),
                p.bin_keys, p.interaction_claims.data(), p.interaction_events.data(), mechanics_dt, p.mechanics_epoch, p.moved_slots);
        }
    }
    if (!p.implicit_mechanics_bins)
    {
        field.devices.dispatch(p.cell_scope, blocks,
                               [&](const ExecutionSpace& space, auto first, auto count)
                               {
                                   resident_move(space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                                 p.velocities.data(), motion, spring_forces);
                               });
    }
    if (interactions && !p.batched_attacks)
    {
        resident_commit_population(p.view, p.motion, p.mechanics_epoch, false,
            resident_removals{p.moved_slots, p.bin_keys},
            p.independent_interactions ? p.moved_count.data() : nullptr);
    }
    if (p.view.members)
    {
        select_rows<cell_slot>(nullptr, p.moved_slots, p.moved_count.data(), p.view.capacity, resident_moved_voxel{p.view});
        resident_commit_moved_bins(p.view, p.moved_slots, p.moved_count.data());
    }
}

void advance_resident_cells(gpu_resident_cells& p, double diffusion_dt, double phenotype_dt, double mechanics_dt)
{
    p.projected_count = 0;
    advance_transport(p, diffusion_dt, !(phenotype_dt > 0.0 || mechanics_dt > 0.0));
    ++p.diffusion_epoch;
    if (phenotype_dt > 0.0)
        advance_phenotype(p, phenotype_dt);
    if (mechanics_dt > 0.0)
        advance_mechanics(p, mechanics_dt, phenotype_dt > 0.0);
}

cell_slot resident_cell_count(const gpu_resident_cells& population)
{
    resident_control state{};
    download_bytes(&state, population.control.data(), sizeof(state));
    if (state.position_error)
        throw std::overflow_error("Cell moved outside the fixed-point coordinate range. Use PRECISION=fp64.");
    if (state.ids_exhausted)
        throw std::runtime_error("Resident CUDA cell IDs exhausted");
    if (state.exhausted)
        throw std::runtime_error("Resident CUDA slot or spring degree capacity exhausted");
    return state.count;
}
} // namespace BioFVM
