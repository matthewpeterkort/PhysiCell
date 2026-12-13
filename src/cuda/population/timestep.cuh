#pragma once

#include "secretion.cuh"
#include "phenotype_transfer.cuh"
#include "../parallel/slab_motion.cuh"

#include <algorithm>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <stdexcept>
#include <thrust/iterator/counting_iterator.h>
#include <type_traits>
#include <utility>

namespace BioFVM
{
static void advance_transport(gpu_resident_cells& p, double diffusion_dt)
{
    auto& field = p.field;
    enqueue_3D_LOD(&field);
    const auto blocks = resident_blocks(p.work_rows);
    auto& diffusion = p.diffusion_index;
    if (p.diffusion_index_dirty)
    {
        field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto count) {
            resident_pack_diffusion_keys<<<count, resident_block>>>(
                first, p.view, field.p.nv, p.moved_slots,
                p.partitions.active(p.work_rows) ? nullptr : diffusion.slots.front());
        });
        resident_build_index(p, diffusion, field.p.nv, blocks);
        if (auto* inputs = secretion_buffer(p); inputs && !diffusion.staged)
            field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto count) {
                gather_secretion<<<count, resident_block>>>(first, p.view, diffusion.sorted_slots, inputs);
            });
        p.diffusion_index_dirty = false;
    }
    if (diffusion.layout == bin_layout::sorted_keys)
        enqueue_secretion<true>(p, diffusion_dt);
    else
        enqueue_secretion<false>(p, diffusion_dt);
}

static void advance_phenotype(gpu_resident_cells& p, double phenotype_dt)
{
    const auto blocks = resident_blocks(p.work_rows);
    p.diffusion_index_dirty = true;
    ++p.phenotype_epoch;
    update_phenotype_rows(p, phenotype_dt);
    const auto select_events = [&](unsigned int mask) {
        auto available = p.select_scratch.capacity();
        CUDA_CHECK(cub::DeviceSelect::If(p.select_scratch.data(), available,
            thrust::make_counting_iterator(0u), p.moved_slots, p.moved_count.data(), p.work_rows,
            resident_population_event{p.view, mask}));
    };
    const resident_removals pending{p.moved_slots, p.bin_keys};
    if (p.independent_events)
    {
        const bool reserve_pages = p.can_divide && p.columns.paged();
        unsigned int reserved = 0;
        if (p.can_divide)
        {
            select_events(division_event);
            resident_reserve_births<<<1, 1>>>(p.view, p.moved_count.data());
            CUDA_CHECK(cudaGetLastError());
            if (reserve_pages)
            {
                // Reserve IDs first. Back every daughter row before the first
                // write, even when a single step crosses several page batches.
                reserved = resident_cell_count(p);
                p.columns.resize(reserved, std::max(p.work_rows, p.contact_rows));
            }
            resident_apply_births<<<blocks, resident_block>>>(p.view, p.motion, p.phenotype_epoch,
                p.moved_slots, p.moved_count.data());
            CUDA_CHECK(cudaGetLastError());
        }
        // New daughters cannot be marked for removal in their birth phase.
        // Scan the original prefix before updating the next launch size.
        select_events(removal_event);
        resident_index_removals<<<blocks, resident_block>>>(p.view, pending, p.moved_count.data());
        CUDA_CHECK(cudaGetLastError());
        resident_fill_vacancies<<<blocks, resident_block>>>(p.view, pending, p.moved_count.data());
        CUDA_CHECK(cudaGetLastError());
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
        select_events(division_event | removal_event);
        resident_commit_population<<<1, 32>>>(p.view, p.motion, p.phenotype_epoch, true,
            pending, p.moved_count.data());
        CUDA_CHECK(cudaGetLastError());
    }
}

static void advance_mechanics(gpu_resident_cells& p, double mechanics_dt)
{
    const auto blocks = resident_blocks(p.work_rows);
    auto& field = p.field;
    p.diffusion_index_dirty = true;
    auto motion = p.motion;
    if (p.mechanics_epoch++ == 0)
    {
        p.motion.current_scale = 1.5 * mechanics_dt;
        p.motion.previous_scale = -0.5 * mechanics_dt;
        motion = p.motion;
    }
    if (p.capture_contacts)
        p.contact_rows = p.work_rows;
    const resident_contact_geometry contacts{p.contact_locations.data(), p.contact_members.data(),
        p.contact_heads.data(), p.contact_population.data(), p.contact_ids, p.mechanics_voxels};
    const auto compact = !p.view.members;
    const auto& masks = p.mechanics_index.masks;
    if (masks.data())
        CUDA_CHECK(cudaMemsetAsync(masks.data(), 0, masks.capacity() * sizeof(*masks.data())));
    field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto count) {
        resident_pack_mechanics<<<count, resident_block>>>(first, blocks, p.view,
            p.spatial_work ? nullptr : p.pairs.data(), p.voxel_reach.data(), p.block_reach.data(),
            contacts, compact ? p.moved_slots : nullptr,
            p.partitions.active(p.work_rows) ? nullptr : p.mechanics_index.slots.front(), masks.data());
    });
    if (p.implicit_mechanics_bins)
    {
        auto available = p.select_scratch.capacity();
        CUDA_CHECK(cub::DeviceReduce::Max(p.select_scratch.data(), available,
            p.block_reach.data(), p.compact_maximum_extent.data(), blocks));
    }
    else
        CUDA_CHECK(cub::DeviceReduce::Max(p.select_scratch.data(), p.maximum_extent_bytes, p.voxel_reach.data(),
            p.maximum_extent.data(), p.mechanics_voxels));
    if (compact)
        resident_build_index(p, p.mechanics_index, p.mechanics_voxels, blocks);
    const resident_pair_view view{p.motion.mechanics_grid, p.pairs.data(), p.view.locations, p.centers.data(), p.voxel_reach.data(),
        p.mechanics_index.ranges, p.mechanics_index.sorted_slots, p.neighbor_offsets.data(), p.neighbors.data(), p.affinities.data(), nullptr,
        p.types_count, p.heads.data(), p.members.data(), p.maximum_extent.data(), p.view.types, p.type_pair_strengths.data()};
    const bool interactions = p.interaction_events.data() != nullptr;
    if (interactions)
        CUDA_CHECK(cudaMemsetAsync(p.interaction_claims.data(), 0xff,
            p.view.capacity * sizeof(unsigned long long)));
    const auto launch_mechanics = [&](auto implicit, const auto& geometry, resident_slab_rows slab = {}) {
        const auto work = slab.center_end ? resident_blocks(slab.center_end - slab.center) : blocks;
        field.devices.dispatch(p.cell_scope, work, [&](auto first, auto count) {
            resident_mechanics<decltype(implicit)::value><<<count, resident_block>>>(
                first, p.view, geometry, p.velocities.data(), p.contact_counts,
                field.concentrations.data(), field.p.nx, field.p.ny, field.p.nz, field.p.nv, p.spacing,
                mechanics_dt, p.mechanics_epoch, p.interaction_events.data(), p.interaction_claims.data(),
                p.interaction_keys.data(), p.moved_slots, motion, slab);
        });
    };
    if (p.spatial_work)
    {
        const auto launch_spatial = [&](const auto& geometry, resident_slab_rows slab = {}) {
            if (!field.devices.multiple())
                return launch_mechanics(std::true_type{}, geometry, slab);
            const auto work = slab.center_end ? resident_blocks(slab.center_end - slab.center) : blocks;
            field.devices.dispatch(p.cell_scope, work, [&](auto first, auto count) {
                spatial_forces<<<count, resident_block>>>(first, p.view, geometry, p.velocities.data(),
                    p.contact_counts, slab);
            });
        };
        // Decide every window before any cell can move.
        auto buffers = p.slab_capacity ? prepare_slab_buffers(p) : slab_buffers{};
        // The immutable pre-move geometry also backs contact snapshots.
        if (!buffers.next)
        {
            with_spatial_cells(p, [&](auto* cells) {
                if (!p.mechanics_index.staged)
                    field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto count) {
                        resident_pack_sorted_geometry<<<count, resident_block>>>(first, p.view,
                            p.mechanics_index.sorted_slots, cells, p.sorted_positions);
                    });
                launch_spatial(resident_fine_pairs(p, p.sorted_positions, cells));
            });
        }
        else
        {
            unsigned int previous_first = 0;
            for (const auto slab : p.slab_plan)
            {
                stage_slab(p, buffers, slab, previous_first);
                if (slab.center_end > slab.center)
                {
                    if (buffers.forces)
                        move_slab(p, buffers, slab, motion, mechanics_dt);
                    else
                        launch_spatial(resident_fine_pairs(p, buffers.next, buffers.pairs), slab);
                }
                previous_first = slab.first;
                std::swap(buffers.next, buffers.previous);
            }
        }
        if (p.velocities.data())
            field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto count) {
                integrate_rows<<<count, resident_block>>>(first, p.view, p.velocities.data(), field.concentrations.data(),
                    field.p.nx, field.p.ny, field.p.nz, field.p.nv, p.spacing, mechanics_dt, p.mechanics_epoch, motion);
            });
    }
    else if (p.implicit_mechanics_bins)
        launch_mechanics(std::true_type{}, resident_fine_pairs(p, p.view.locations, p.pairs.data()));
    else
        launch_mechanics(std::false_type{}, view);
    CUDA_CHECK(cudaGetLastError());
    if (p.automated_springs && p.view.spring_degree)
    {
        resident_propose_detachment<<<blocks, resident_block>>>(p.view, p.detachments.data(), mechanics_dt, p.mechanics_epoch);
        CUDA_CHECK(cudaGetLastError());
        resident_commit_springs<<<1, 1>>>(p.view, view, p.detachments.data(),
            mechanics_dt, p.mechanics_epoch);
        CUDA_CHECK(cudaGetLastError());
        resident_spring_forces<<<blocks, resident_block>>>(p.view, view, p.velocities.data());
        CUDA_CHECK(cudaGetLastError());
    }
    if (interactions)
    {
        // Reuse the idle voxel key buffers for the slot permutation. IDs
        // stay intact and removals can overwrite the input slots after sorting.
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(p.select_scratch.data(), p.interaction_sort_bytes,
            p.interaction_keys.data(), p.ordered_interaction_keys.data(), p.moved_slots, p.bin_keys, p.view.capacity));
        if (p.interaction_select_bytes)
        {
            resident_apply_independent_interactions<<<blocks, resident_block>>>(p.view, p.ordered_interaction_keys.data(),
                p.bin_keys, p.interaction_claims.data(), p.interaction_events.data(), p.interaction_keys.data());
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(select_interaction_removals(p, p.select_scratch.data()));
        }
        else
        {
            resident_apply_interactions<<<1, 1>>>(p.view, p.ordered_interaction_keys.data(),
                p.bin_keys, p.interaction_claims.data(), p.interaction_events.data(), mechanics_dt, p.mechanics_epoch, p.moved_slots);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    if (!p.spatial_work)
    {
        field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto count) {
            resident_move<<<count, resident_block>>>(first, p.view, p.velocities.data(),
                motion, p.automated_springs && p.view.spring_degree);
        });
    }
    if (interactions)
    {
        resident_commit_population<<<1, 32>>>(p.view, p.motion, p.mechanics_epoch, false,
            resident_removals{p.moved_slots, p.bin_keys},
            p.interaction_select_bytes ? p.moved_count.data() : nullptr);
        CUDA_CHECK(cudaGetLastError());
    }
    if (p.view.members)
    {
        CUDA_CHECK(cub::DeviceSelect::If(p.select_scratch.data(), p.select_bytes, thrust::make_counting_iterator(0u),
            p.moved_slots, p.moved_count.data(), p.view.capacity, resident_moved_voxel{p.view}));
        resident_commit_moved_bins<<<1, 1>>>(p.view, p.moved_slots, p.moved_count.data());
        CUDA_CHECK(cudaGetLastError());
    }
}

void advance_resident_cells(gpu_resident_cells& p, double diffusion_dt, double phenotype_dt, double mechanics_dt)
{
    p.projected_count = 0;
    advance_transport(p, diffusion_dt);
    ++p.diffusion_epoch;
    if (phenotype_dt > 0.0)
        advance_phenotype(p, phenotype_dt);
    if (mechanics_dt > 0.0)
        advance_mechanics(p, mechanics_dt);
}

unsigned int resident_cell_count(const gpu_resident_cells& population)
{
    resident_control state{};
    CUDA_CHECK(cudaMemcpy(&state, population.control.data(), sizeof(state), cudaMemcpyDeviceToHost));
    if (state.ids_exhausted)
        throw std::runtime_error("Resident CUDA cell IDs exhausted");
    if (state.exhausted)
        throw std::runtime_error("Resident CUDA slot or spring degree capacity exhausted");
    if (population.capture_contacts && state.next_id > (gpu_cell_id{1} << 53) + 1)
        throw std::runtime_error("Snapshot cell IDs exceed the exact FP64 integer range");
    return state.count;
}
} // namespace BioFVM
