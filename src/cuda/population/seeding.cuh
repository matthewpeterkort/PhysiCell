#pragma once

#include "lifecycle.cuh"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
static __global__ void resident_load_cells(resident_view view, const resident_seed* input,
    cell_slot offset, cell_slot count, gpu_motion_grid mechanics_grid, bool reindex,
    const resident_type_index* imports = nullptr)
{
    const auto row = static_cast<cell_slot>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const auto slot = offset + row;
    const auto& seed = input[imports ? imports[row] : row];
    auto& cell = view.cells[slot];
    cell = seed.state;
    view.volumes[slot] = seed.volume;
    cell.id = slot;
    if (imports)
    {
        cell.outside = view.locations[slot].diffusion_voxel < 0;
        cell.active = !cell.outside;
        cell.movable &= !cell.outside;
    }
    resident_seed_columns(view, slot, seed);
    if (view.orientation && !imports)
        view.orientation[slot] = seed.orientation;
    if (view.attacks)
        view.attacks[slot] = {0.0, 0.0, gpu_no_contact};
    if (reindex)
    {
        auto& location = view.locations[slot];
        location.mechanics_voxel = motion_voxel(mechanics_grid, location.position);
    }
}

static __global__ void resident_generate_cells(cell_slot first, resident_view view, gpu_motion_step grids,
    const resident_seed* seeds, cell_slot per_type)
{
    const auto slot = (first + static_cast<cell_slot>(blockIdx.x)) * blockDim.x + threadIdx.x;
    if (slot >= view.control->count)
        return;
    const auto type = static_cast<unsigned int>(slot / per_type);
    auto& cell = view.cells[slot];
    cell = seeds[type].state;
    view.volumes[slot] = seeds[type].volume;
    resident_seed_columns(view, slot, seeds[type]);
    cell.id = slot;
    auto& location = view.locations[slot];
    const auto& bounds = grids.diffusion_grid;
    for (unsigned int axis = 0; axis < 3; ++axis)
    {
        if (is_planar(bounds.dimension) && axis == 2)
        {
            location.position[axis] = coordinate{0.0};
            continue;
        }
#if PHYSICELL_FP32
        const auto draw = cell_random_bits(view.seed, 0, slot, 15, axis) >> 32;
        const std::int64_t first_tick = bounds.first_tick[axis];
        const auto span = static_cast<std::uint64_t>(bounds.last_tick[axis] - first_tick);
        const auto offset = static_cast<std::int64_t>((draw * span + (1ULL << 31)) >> 32);
        location.position[axis] = coordinate::from_ticks(static_cast<std::int32_t>(first_tick + offset));
#else
        location.position[axis] = bounds.minimum[axis] + (bounds.maximum[axis] - bounds.minimum[axis]) *
            cell_random(view.seed, 0, slot, 15, axis);
#endif
    }
    if (view.orientation)
        random_unit_direction(cell_random(view.seed, 0, slot, 15, 3),
                              cell_random(view.seed, 0, slot, 15, 4), is_planar(bounds.dimension), view.orientation[slot].axes);
    resident_rebin(view, location, cell, grids);

    if (view.members)
    {
        const auto mechanics = location.mechanics_voxel;
        view.members[slot] = {gpu_no_contact, gpu_no_contact, mechanics};
        if (mechanics >= 0)
            view.members[slot].next = view.distributed ? atomicExch_system(view.heads + mechanics, slot) :
                                                        atomicExch(view.heads + mechanics, slot);
    }

    if (view.attacks)
        view.attacks[slot] = {0.0, 0.0, gpu_no_contact};
    if (view.custom_width)
    {
        const auto* defaults = view.custom_defaults + static_cast<std::size_t>(type) * view.custom_width;
        auto* custom = resident_custom(view, slot);
        for (unsigned int i = 0; i < view.custom_width; ++i)
            custom[i] = defaults[i];
    }
}

// Merge each voxel's unordered list in place. Row order controls the accumulation
// of forces and secretion, so atomic insertion order cannot leak into the timestep.
static __global__ void resident_order_initial_bins(unsigned int voxels, cell_slot* heads,
    cell_slot* tails, mechanics_membership_link* members)
{
    const auto voxel = static_cast<unsigned int>(static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x);
    if (voxel >= voxels || heads[voxel] == gpu_no_contact)
        return;
    auto head = heads[voxel];
    cell_slot tail = gpu_no_contact;
    for (std::size_t width = 1;; width *= 2)
    {
        auto left = head;
        head = gpu_no_contact;
        tail = gpu_no_contact;
        cell_slot merges = 0;
        while (left != gpu_no_contact)
        {
            ++merges;
            auto right = left;
            cell_slot left_count = 0;
            while (left_count < width && right != gpu_no_contact)
            {
                right = members[right].next;
                ++left_count;
            }
            auto right_count = static_cast<cell_slot>(width);
            while (left_count || (right_count && right != gpu_no_contact))
            {
                cell_slot slot;
                if (left_count && (!right_count || right == gpu_no_contact || left < right))
                {
                    slot = left;
                    left = members[left].next;
                    --left_count;
                }
                else
                {
                    slot = right;
                    right = members[right].next;
                    --right_count;
                }
                if (tail == gpu_no_contact)
                    head = slot;
                else
                    members[tail].next = slot;
                members[slot].previous = tail;
                tail = slot;
            }
            left = right;
        }
        members[tail].next = gpu_no_contact;
        if (merges == 1)
            break;
    }
    heads[voxel] = head;
    if (tails)
        tails[voxel] = tail;
}

static void load_imports(gpu_resident_cells& p, const resident_population& initial,
                         std::span<const resident_seed> seeds_by_type, resident_profile_tables& profiles)
{
    if constexpr (sizeof(cell_slot) < sizeof(std::size_t))
        if (initial.locations.size() > std::numeric_limits<cell_slot>::max())
            throw std::length_error("Initial cell count exceeds the configured slot range");
    const auto count = static_cast<cell_slot>(initial.locations.size());
    if (!initial.imports.empty())
    {
        device_buffer<resident_seed> seeds;
        const auto* templates = seeds.upload(seeds_by_type);
        if (initial.imports.size() != count)
            throw std::invalid_argument("Initial cell type count differs from the location count");
        if (p.view.orientation)
        {
            const auto& directions = initial.imports.orientations;
            if (directions.size() != count)
                throw std::invalid_argument("Initial cell orientation count differs from the location count");
            CUDA_CHECK(cudaMemcpy(p.view.orientation, directions.data(),
                                  directions.size() * sizeof(resident_direction), cudaMemcpyDefault));
        }
        device_buffer<resident_type_index> staging;
        staging.reserve(static_cast<std::size_t>(std::min<cell_slot>(count, resident_transfer_rows)));
        for (cell_slot offset = 0; offset < count; )
        {
            const auto rows = std::min<cell_slot>(resident_transfer_rows, count - offset);
            staging.upload(std::span{initial.imports.types}.subspan(offset, rows));
            resident_load_cells<<<resident_blocks(rows), resident_block>>>(p.view, templates, offset, rows,
                p.motion.mechanics_grid, p.implicit_mechanics_bins, staging.data());
            CUDA_CHECK(cudaGetLastError());
            offset += rows;
        }
    }
    else if (count)
    {
        std::vector<resident_seed> packed(static_cast<std::size_t>(std::min<cell_slot>(count, resident_transfer_rows)));
        device_buffer<resident_seed> staging;
        staging.reserve(packed.size());
        for (cell_slot offset = 0; offset < count; )
        {
            const auto rows = std::min<cell_slot>(resident_transfer_rows, count - offset);
            for (cell_slot row = 0; row < rows; ++row)
                packed[row] = profiles.pack(initial.cells[offset + row]);
            staging.upload(std::span{packed}.first(rows));
            resident_load_cells<<<resident_blocks(rows), resident_block>>>(p.view, staging.data(), offset, rows,
                p.motion.mechanics_grid, p.implicit_mechanics_bins);
            CUDA_CHECK(cudaGetLastError());
            offset += rows;
        }
    }
}

static void generate_population(gpu_resident_cells& p, cell_slot count, cell_slot per_type,
                                std::span<const resident_seed> seeds_by_type)
{
    device_buffer<resident_seed> seeds;
    const auto* templates = seeds.upload(seeds_by_type);
    p.field.devices.dispatch(resident_blocks(count), [&](auto first, auto blocks) {
        resident_generate_cells<<<blocks, resident_block>>>(first, p.view, p.motion, templates, per_type);
    });
    if (p.view.members)
    {
        resident_order_initial_bins<<<resident_blocks(p.mechanics_voxels), resident_block>>>(
            p.mechanics_voxels, p.heads.data(), p.tails.data(), p.members.data());
        CUDA_CHECK(cudaGetLastError());
    }
}

static __global__ void seed_insertions(resident_view view, gpu_motion_step grids,
    const resident_seed* templates, const scheduled_cell* input, cell_slot first, gpu_cell_id first_id, cell_slot count)
{
    const auto row = static_cast<cell_slot>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const auto slot = first + row;
    const auto& inserted = input[row];
    const auto& seed = templates[inserted.type];
    auto& cell = view.cells[slot];
    cell = seed.state;
    cell.id = first_id + row;
    view.volumes[slot] = seed.volume;
    resident_seed_columns(view, slot, seed);
    auto& location = view.locations[slot];
    for (int axis = 0; axis < 3; ++axis)
        location.position[axis] = inserted.position[axis];
    resident_rebin(view, location, cell, grids);
    if (view.orientation)
        random_unit_direction(cell_random(view.seed, 0, cell.id, 15, 3),
                              cell_random(view.seed, 0, cell.id, 15, 4), is_planar(grids.diffusion_grid.dimension),
                              view.orientation[slot].axes);
    if (view.spring_counts)
        view.spring_counts[slot] = 0;
    if (view.attacks)
        view.attacks[slot] = {0.0, 0.0, gpu_no_contact};
    if (view.custom_width)
    {
        auto* values = resident_custom(view, slot);
        const auto first_value = static_cast<std::size_t>(inserted.type) * view.custom_width;
        for (unsigned int i = 0; i < view.custom_width; ++i)
            values[i] = view.custom_defaults[first_value + i];
    }
}

static __global__ void link_insertions(resident_view view, cell_slot first, cell_slot end)
{
    for (auto slot = first; slot < end; ++slot)
        resident_append_to_bin(view, slot, view.locations[slot].mechanics_voxel);
}

void insert_resident_cells(gpu_resident_cells& p, std::span<const scheduled_cell> batch)
{
    if (batch.empty())
        return;
    if (!p.insertion_seeds.data())
        throw std::logic_error("Scheduled cell templates are missing");
    const auto started = std::chrono::steady_clock::now();
    resident_control next{};
    CUDA_CHECK(cudaMemcpy(&next, p.control.data(), sizeof(next), cudaMemcpyDeviceToHost));
    if (next.position_error || next.exhausted)
        throw std::runtime_error("Invalid resident state before scheduled insertion");
    const auto first = next.count;
    const auto first_id = next.next_id;
    if (batch.size() > p.view.capacity || !next.reserve_daughters(p.view.capacity, static_cast<cell_slot>(batch.size())))
        throw std::runtime_error("Scheduled cell batch exceeds available slots or stable IDs");
    if (p.columns.paged())
        p.columns.resize(next.count, p.contact_rows);
    device_buffer<scheduled_cell> staging;
    staging.reserve(std::min<std::size_t>(batch.size(), resident_transfer_rows));
    for (std::size_t offset = 0; offset < batch.size();)
    {
        const auto rows = std::min(staging.capacity(), batch.size() - offset);
        staging.upload(batch.subspan(offset, rows));
        p.field.devices.dispatch(device_scope::primary, resident_blocks(rows), [&](auto, auto blocks) {
            seed_insertions<<<blocks, resident_block>>>(p.view, p.motion, p.insertion_seeds.data(),
                staging.data(), first + static_cast<cell_slot>(offset), first_id + offset, static_cast<cell_slot>(rows));
        });
        offset += rows;
    }
    if (p.view.members)
    {
        // Linked mechanics observes stable insertion order inside each voxel.
        p.field.devices.dispatch(device_scope::primary, 1, [&](auto, auto blocks) {
            link_insertions<<<blocks, 1>>>(p.view, first, next.count);
        });
    }
    CUDA_CHECK(cudaMemcpy(p.control.data(), &next, sizeof(next), cudaMemcpyHostToDevice));
    if (p.refresh_work_rows)
        schedule_population(p, next.count, p.view.capacity);
    p.diffusion_index_dirty = true;
    p.projected_count = 0;
    if (p.report_phase_times)
        std::clog << "CUDA insertion rows " << batch.size() << " staged_bytes "
                  << staging.capacity() * sizeof(scheduled_cell) << " upload_bytes " << batch.size_bytes()
                  << " seconds " << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << '\n';
}
} // namespace BioFVM
