#pragma once

#include "mechanics.cuh"
#include "mechanics_setup.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <span>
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

static void reserve_full_geometry(gpu_resident_cells& population, unsigned int required_rows)
{
    // The index has consumed the radix keys. No mechanics pass has
    // started, so its scratch can be replaced without losing state.
    const auto slots = static_cast<std::size_t>(population.view.capacity);
    const auto position_bytes = slots * sizeof(spatial_xyz);
    const auto pair_bytes = slots * sizeof(resident_pair_cell);
    population.spatial_scratch = {};
    population.spatial_scratch.distribute(population.field.devices);
    auto status = population.spatial_scratch.try_reserve(position_bytes);
    if (status == cudaSuccess)
        status = population.pairs.try_reserve(slots);
    if (status == cudaErrorMemoryAllocation)
        throw std::runtime_error("Mechanics slab needs " + std::to_string(required_rows) +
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
}

static slab_buffers prepare_slab_buffers(gpu_resident_cells& p)
{
    static_assert(2 * sizeof(spatial_xyz) % alignof(resident_pair_cell) == 0);
    static_assert(sizeof(resident_pair_cell) % alignof(resident_velocity) == 0);
    const auto geometry = resident_fine_pairs(p, p.sorted_positions, p.pairs.data());
    const auto layers = geometry.domain.extent[2];
    resident_read_slab_boundaries<<<resident_blocks(static_cast<std::size_t>(layers) + 1), resident_block>>>(
        geometry, p.slab_boundaries.data());
    CUDA_CHECK(cudaGetLastError());
    p.slab_boundaries.download(p.host_slab_boundaries);

    const auto boundaries = std::span{p.host_slab_boundaries};
    const bool windowed = p.field.devices.multiple() && !p.velocities.data();
    const auto& devices = p.field.devices;
    const auto bytes = p.spatial_scratch.capacity();
    const auto unit = devices.page_size() * devices.size();
    const bool distribute = devices.multiple() && bytes >= (windowed ? 4 : 3) * unit;
    const slab_storage layout{sizeof(spatial_xyz), sizeof(resident_pair_cell),
                              windowed ? sizeof(resident_velocity) : 0, distribute ? unit : 1};
    const auto shape = plan_slabs(boundaries.subspan(1), boundaries.front(), bytes, layout, p.slab_plan);
    if (p.slab_plan.empty())
    {
        reserve_full_geometry(p, shape.geometry);
        return {};
    }
    if (p.report_phase_times)
        std::clog << "Mechanics slab plan uses " << p.slab_plan.size() << " windows for " << layers << " layers\n";

    // A single stripe over the whole allocation concentrates a small
    // window on the first card. Split each array across the active devices.
    if (distribute && shape.geometry)
    {
        const auto pos = shape.geometry * sizeof(spatial_xyz);
        const auto pairs = shape.geometry * sizeof(resident_pair_cell);
        const auto split = [&]<std::size_t N>(const std::array<std::size_t, N>& sizes) {
            const auto columns = p.spatial_scratch.partition(sizes);
            if (!p.key_storage.front().data())
                resident_bind_shared_spatial_scratch(p);
            else
                p.sorted_positions = reinterpret_cast<spatial_xyz*>(columns[0]);
            slab_buffers buffers{p.sorted_positions, reinterpret_cast<spatial_xyz*>(columns[1]),
                                 reinterpret_cast<resident_pair_cell*>(columns[2]), nullptr};
            if constexpr (N == 4)
                buffers.forces = reinterpret_cast<resident_velocity*>(columns[3]);
            return buffers;
        };
        if (windowed)
            return split(std::array{pos, pos, pairs, shape.forces * sizeof(resident_velocity)});
        return split(std::array{pos, pos, pairs});
    }
    const auto span = windowed ? shape.geometry : p.slab_capacity;
    auto* next = p.sorted_positions;
    auto* previous = next + span;
    auto* pairs = reinterpret_cast<resident_pair_cell*>(previous + span);
    auto* forces = windowed ? reinterpret_cast<resident_velocity*>(pairs + span) : nullptr;
    return {next, previous, pairs, forces};
}
} // namespace BioFVM
