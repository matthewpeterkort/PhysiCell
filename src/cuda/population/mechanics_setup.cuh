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
static void resident_bind_shared_spatial_scratch(gpu_resident_cells& population)
{
    auto* bytes = population.spatial_scratch.data();
    population.sorted_positions = reinterpret_cast<spatial_xyz*>(bytes);
    population.moved_slots = reinterpret_cast<unsigned int*>(bytes);
    population.bin_keys = reinterpret_cast<unsigned int*>(bytes +
        static_cast<std::size_t>(population.view.capacity) * sizeof(unsigned int));
}

static void prepare_force_strengths(gpu_resident_cells& p, const resident_population& initial)
{
    p.affinities.upload(initial.affinities);
    if (!p.spatial_work)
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
            CUDA_CHECK(cudaMemsetAsync(p.voxel_reach.data(), 0, p.mechanics_voxels * sizeof(double)));
        else
            p.voxel_reach.upload(initial.voxel_reach);
        p.maximum_extent.reserve(1);
        CUDA_CHECK(cub::DeviceReduce::Max(nullptr, p.maximum_extent_bytes, p.voxel_reach.data(),
            p.maximum_extent.data(), p.mechanics_voxels));
        const auto stencil_size = resident_grid_size(p.motion.mechanics_grid, true);
        p.centers.reserve(p.mechanics_voxels);
        p.neighbor_offsets.reserve(static_cast<std::size_t>(p.mechanics_voxels) + 1);
        p.neighbors.reserve(stencil_size);
        resident_build_stencil<<<resident_blocks(p.mechanics_voxels), resident_block>>>(p.motion.mechanics_grid,
            p.mechanics_voxels, p.centers.data(), p.neighbor_offsets.data(), p.neighbors.data(), stencil_size);
        CUDA_CHECK(cudaGetLastError());
    }
}

inline constexpr auto slab_row_bytes = 2 * sizeof(spatial_xyz) + sizeof(resident_pair_cell);

static void reserve_mechanics_scratch(gpu_resident_cells& p, const resident_population& initial)
{
    const auto capacity = p.view.capacity;
    const auto occupied = p.columns.occupied_rows();
    p.moved_count.reserve(1);
    if (p.spatial_work)
    {
        if (initial.mechanics_work == mechanics_work_mode::slab && !p.capture_contacts)
        {
            p.slab_capacity = std::max(64u, capacity / 8 + (capacity % 8 != 0));
            const auto layers = p.motion.mechanics_grid.extent[2];
            p.slab_boundaries.reserve(static_cast<std::size_t>(layers) + 2);
            p.host_slab_boundaries.resize(static_cast<std::size_t>(layers) + 2);
        }
        const auto slots = static_cast<std::size_t>(capacity);
        const auto scratch_bytes = p.slab_capacity ?
            std::max(p.slab_capacity * slab_row_bytes, slots * 2 * sizeof(unsigned int)) :
            slots * sizeof(spatial_xyz);
        // Captured positions have separate radix buffers and follow the
        // retained contact rows across population changes.
        if (p.capture_contacts && p.columns.paged())
            p.sorted_positions = p.columns.allocate<spatial_xyz>(capacity);
        else
        {
            p.spatial_scratch.reserve(scratch_bytes, p.slab_capacity ? 0 : occupied * sizeof(spatial_xyz));
            p.sorted_positions = reinterpret_cast<spatial_xyz*>(p.spatial_scratch.data());
        }
    }
    if (!p.spatial_work || (p.field.devices.multiple() && !p.slab_capacity))
        p.velocities.reserve(capacity, occupied);
    if (!p.slab_capacity)
    {
        if (p.spatial_work && p.types_count == 1)
            p.radii = p.columns.allocate<single_type_radius>(capacity);
        else
            p.pairs.reserve(capacity, occupied);
    }
    if (p.spatial_work && !p.capture_contacts && (!p.field.devices.multiple() || p.slab_capacity))
    {
        // The index consumes the keys before the first geometry window.
        // All devices join before the next index can overwrite it.
        static_assert(sizeof(spatial_xyz) >= 2 * sizeof(unsigned int));
        resident_bind_shared_spatial_scratch(p);
    }
    else
    {
        for (auto& keys : p.key_storage)
            keys.reserve(static_cast<std::size_t>(capacity) + 1, occupied);
        p.moved_slots = p.key_storage[0].data();
        p.bin_keys = p.key_storage[1].data();
    }
}

// Keep movement local to a cell's owner. Use a full velocity column
// when it fits, otherwise reserve space for forces inside each slab.
static void reserve_peer_slab_scratch(gpu_resident_cells& p)
{
    if (!p.slab_capacity || !p.field.devices.multiple())
        return;
    const auto slots = static_cast<std::size_t>(p.view.capacity);
    const auto status = p.velocities.try_reserve(slots);
    if (status == cudaErrorMemoryAllocation)
    {
        std::cerr << "Warning: multi-GPU mechanics cannot reserve " << slots * sizeof(resident_velocity)
                  << " bytes for all velocities. Using force windows in "
                  << p.spatial_scratch.capacity() << " bytes of shared scratch. "
                  << "Each layer and its neighbors must fit before movement.\n";
    }
    else
    {
        CUDA_CHECK(status);
        for (auto& keys : p.key_storage)
        {
            const auto result = keys.try_reserve(slots + 1);
            if (result == cudaErrorMemoryAllocation)
            {
                p.key_storage = {};
                break;
            }
            CUDA_CHECK(result);
        }
        if (p.key_storage.front().data())
        {
            p.moved_slots = p.key_storage.front().data();
            p.bin_keys = p.key_storage.back().data();
        }
    }
    if (p.report_phase_times)
        std::clog << "CUDA slab movement " << (p.velocities.data() ? "separate" : "window")
                  << " keys " << (p.key_storage.front().data() ? "separate" : "shared") << '\n';
}
} // namespace BioFVM
