#pragma once

#include "mechanics.cuh"
#include "mechanics_setup.cuh"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>

namespace BioFVM
{
template<class Position, class Cell>
static pair_geometry<Cell, Position, float> resident_fine_pairs(
    const gpu_resident_cells& p, const Position* positions, const Cell* cells)
{
    return {p.motion.mechanics_grid, cells, positions, nullptr, nullptr,
        p.mechanics_index.ranges, p.mechanics_index.sorted_slots, nullptr, nullptr,
        p.affinities.data(), nullptr, p.types_count, nullptr, nullptr, p.compact_maximum_extent.data(),
        p.view.types, p.type_pair_strengths.data(), 0, p.mechanics_index.occupied()};
}

template<class Operation>
static void with_spatial_cells(gpu_resident_cells& p, Operation operation)
{
    if (p.radii)
        operation(p.radii);
    else
        operation(p.pairs.data());
}

struct slab_buffers
{
    spatial_xyz* next;
    spatial_xyz* previous;
    resident_pair_cell* pairs;
    resident_velocity* forces;
};

// The sort has finished using the keys. Use the largest actual window
// to size both copies of geometry, then fit forces in the remaining space.
static slab_buffers partition_slab_buffers(gpu_resident_cells& p)
{
    static_assert(2 * sizeof(spatial_xyz) % alignof(resident_pair_cell) == 0);
    static_assert(sizeof(resident_pair_cell) % alignof(resident_velocity) == 0);
    unsigned int span = 0, centers = 0;
    for (const auto& slab : p.slab_plan)
    {
        span = std::max(span, slab.end - slab.first);
        centers = std::max(centers, slab.center_end - slab.center);
    }
    constexpr auto geometry_bytes = 2 * sizeof(spatial_xyz) + sizeof(resident_pair_cell);
    const auto required = span * geometry_bytes + centers * sizeof(resident_velocity);
    const bool split = centers && p.field.devices.multiple() && !p.velocities.data() &&
                       required <= p.spatial_scratch.capacity();
    // Keep the original page placement for full velocity and fused paths.
    if (!split)
        span = p.slab_capacity;
    auto* next = p.sorted_positions;
    auto* previous = next + span;
    auto* pairs = reinterpret_cast<resident_pair_cell*>(previous + span);
    auto* forces = split ? reinterpret_cast<resident_velocity*>(pairs + span) : nullptr;
    if (p.report_phase_times && split)
        std::clog << "CUDA window forces " << centers << " rows, scratch bytes " << required << '\n';
    return {next, previous, pairs, forces};
}

static void resident_preflight_slab_plan(gpu_resident_cells& population,
    const fine_pair_view<spatial_xyz>& geometry)
{
    const auto layers = geometry.domain.extent[2];
    resident_read_slab_boundaries<<<resident_blocks(static_cast<std::size_t>(layers) + 1), resident_block>>>(
        geometry, population.slab_boundaries.data());
    CUDA_CHECK(cudaGetLastError());
    population.slab_boundaries.download(population.host_slab_boundaries);

    const auto halo = population.host_slab_boundaries.front();
    const auto* offsets = population.host_slab_boundaries.data() + 1;
    auto& plan = population.slab_plan;
    plan.clear();
    for (unsigned int start = 0; start < layers;)
    {
        const auto first = offsets[start > halo ? start - halo : 0u];
        const auto center = offsets[start];
        auto end = std::min(start + resident_slab_width, layers);
        auto last = offsets[std::min(end + halo, layers)];
        while (end > start + 1 && last - first > population.slab_capacity)
        {
            --end;
            last = offsets[std::min(end + halo, layers)];
        }
        if (last - first > population.slab_capacity)
        {
            // The index has consumed the radix keys. No mechanics pass has
            // started, so its scratch can be replaced without losing state.
            plan.clear();
            const auto slots = static_cast<std::size_t>(population.view.capacity);
            const auto position_bytes = slots * sizeof(spatial_xyz);
            const auto pair_bytes = slots * sizeof(resident_pair_cell);
            population.spatial_scratch = {};
            population.spatial_scratch.distribute(population.field.devices);
            auto status = population.spatial_scratch.try_reserve(position_bytes);
            if (status == cudaSuccess)
                status = population.pairs.try_reserve(slots);
            if (status == cudaErrorMemoryAllocation)
                throw std::runtime_error("Mechanics slab needs " + std::to_string(last - first) +
                    " rows, above its " + std::to_string(population.slab_capacity) +
                    " row limit. Full geometry fallback needs " +
                    std::to_string(position_bytes + pair_bytes) + " device bytes.");
            CUDA_CHECK(status);
            if (population.key_storage.front().data())
                population.sorted_positions = reinterpret_cast<spatial_xyz*>(population.spatial_scratch.data());
            else
                resident_bind_shared_spatial_scratch(population);
            population.slab_capacity = 0;
            if (population.report_phase_times)
                std::clog << "Mechanics slab plan fell back to full position view\n";
            return;
        }
        plan.push_back({first, center, offsets[end], last});
        start = end;
    }
    if (population.report_phase_times)
        std::clog << "Mechanics slab plan uses " << plan.size() << " windows for " << layers << " layers\n";
}
} // namespace BioFVM
