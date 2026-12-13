#pragma once

#include "spatial_index.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cub/device/device_reduce.cuh>
#include <iostream>
#include <vector>

namespace BioFVM
{
static void prepare_force_strengths(gpu_resident_cells& p, const resident_population& initial)
{
    p.affinities.upload(initial.affinities);
    // Ordered contact models also have fixed type affinities. Their target
    // selection still follows the original membership links.
    if (!p.implicit_mechanics_bins && !p.ordered_contacts)
        return;
    std::vector<type_pair_strength> table(initial.affinities.size());
    for (std::size_t source = 0; source < initial.types.size(); ++source)
        for (std::size_t target = 0; target < initial.types.size(); ++target)
        {
            const auto row = source * initial.types.size() + target;
            const auto opposite = target * initial.types.size() + source;
            const auto& a = initial.types[source];
            const auto& b = initial.types[target];
            const auto repulsion = a.repulsion * b.repulsion;
            const auto adhesion = (a.adhesion * initial.affinities[row]) *
                                  (b.adhesion * initial.affinities[opposite]);
            if (!std::isfinite(repulsion) || !std::isfinite(adhesion) || repulsion < 0 || adhesion < 0)
                return;
            table[row] = {std::sqrt(repulsion), std::sqrt(adhesion)};
        }
    p.type_pair_strengths.upload(table);
}

static void prepare_interaction_reach(gpu_resident_cells& p, const resident_population& initial)
{
    const auto capacity = p.view.capacity;
    if (p.implicit_mechanics_bins)
    {
        const auto blocks = resident_blocks(capacity);
        p.block_reach.reserve(blocks);
        p.compact_maximum_extent.reserve(1);
        CUDA_CHECK(cub::DeviceReduce::Max(nullptr, p.maximum_extent_bytes, p.block_reach.data(),
            p.compact_maximum_extent.data(), blocks));
    }
    else
    {
        p.voxel_reach.reserve(p.mechanics_voxels);
        if (initial.voxel_reach.empty())
            CUDA_CHECK(cudaMemsetAsync(p.voxel_reach.data(), 0, p.mechanics_voxels * sizeof(real)));
        else
            p.voxel_reach.upload(initial.voxel_reach);
        p.maximum_extent.reserve(1);
        CUDA_CHECK(cub::DeviceReduce::Max(nullptr, p.maximum_extent_bytes, p.voxel_reach.data(),
            p.maximum_extent.data(), p.mechanics_voxels));
        const auto stencil_size = initial.stencil_size;
        p.centers.reserve(p.mechanics_voxels);
        p.neighbor_offsets.reserve(static_cast<std::size_t>(p.mechanics_voxels) + 1);
        p.neighbors.reserve(stencil_size);
        resident_build_stencil<<<resident_blocks(p.mechanics_voxels), resident_block>>>(p.motion.mechanics_grid,
            p.mechanics_voxels, p.centers.data(), p.neighbor_offsets.data(), p.neighbors.data(), stencil_size);
        CUDA_CHECK(cudaGetLastError());
    }
}

// On one GPU, staging lets the movement kernel update consecutive rows.
// Keep the fused path when the buffer would use over half the spare memory.
static void try_stage_motion(gpu_resident_cells& p)
{
    if constexpr (sizeof(real) != 4)
        return;
    if (!p.implicit_mechanics_bins || p.field.devices.multiple())
        return;

    if (p.view.capacity <= p.columns.free_after_growth() / (2 * sizeof(resident_velocity)))
    {
        const auto status = p.velocities.try_reserve(p.view.capacity);
        if (status != cudaErrorMemoryAllocation)
        {
            CUDA_CHECK(status);
            return;
        }
        (void)cudaGetLastError();
    }
    std::cerr << "Warning: using fused movement to preserve GPU memory for growth and output. "
                 "Scattered cell updates may be slower.\n";
}

static void reserve_mechanics_scratch(gpu_resident_cells& p)
{
    const auto capacity = p.view.capacity;
    const auto occupied = p.columns.occupied_rows();
    p.moved_count.reserve(1);
    if (p.implicit_mechanics_bins)
    {
        // Contact capture keeps the previous geometry alive across compaction.
        if (p.capture_contacts && p.columns.paged())
            p.sorted_positions = p.columns.allocate<spatial_xyz>(capacity);
        else
        {
            const auto stride = !p.capture_contacts && !p.field.devices.multiple()
                                  ? std::max(sizeof(spatial_xyz), 2 * sizeof(cell_slot)) : sizeof(spatial_xyz);
            p.spatial_scratch.reserve(capacity * stride, occupied * stride);
            p.sorted_positions = reinterpret_cast<spatial_xyz*>(p.spatial_scratch.data());
        }
    }
    if (!p.implicit_mechanics_bins || p.field.devices.multiple())
        p.velocities.reserve(capacity, occupied);
    if (p.implicit_mechanics_bins && p.types_count == 1)
        p.radii = p.columns.allocate<single_type_radius>(capacity);
    else
        p.pairs.reserve(capacity, occupied);

    if (p.implicit_mechanics_bins && !p.capture_contacts && !p.field.devices.multiple())
    {
        // On one GPU the sort finishes before positions replace both key arrays.
        p.moved_slots = reinterpret_cast<cell_slot*>(p.spatial_scratch.data());
        p.bin_keys = p.moved_slots + capacity;
    }
    else
    {
        for (auto& keys : p.key_storage)
            keys.reserve(static_cast<std::size_t>(capacity) + 1, occupied);
        p.moved_slots = p.key_storage[0].data();
        p.bin_keys = p.key_storage[1].data();
    }
}
} // namespace BioFVM
