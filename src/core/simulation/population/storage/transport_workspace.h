#pragma once

#include "gpu/execution.h"
#include "simulation/contracts/binding.h"
#include "simulation/population/transport/diagnostics.h"
#include "simulation/cell/types.h"

#include <optional>

namespace BioFVM
{
struct hybrid_metabolism_workspace
{
    cell_slot* group_row{};
    real* shared_x{};
    real* group_slope{};
    hybrid_metabolism_diagnostics* stats{};

    PC_HOST_DEVICE bool enabled() const
    {
        return group_row && shared_x && group_slope;
    }
};

template<class T> class device_buffer;

template<template<class> class Buffer = device_buffer>
class transport_workspace_storage
{
    Buffer<cell_slot> group_rows;
    Buffer<real> group_x, group_slope, demand;

  public:
    using host_lifetime = population_workspace;

    void distribute(auto spread) { spread(group_rows, group_x, group_slope); }

    hybrid_metabolism_workspace groups(hybrid_metabolism_diagnostics* stats)
    {
        return {group_rows.data(), group_x.data(), group_slope.data(), stats};
    }

    void reserve(std::size_t capacity, std::size_t voxels)
    {
        if (capacity)
        {
            group_rows.reserve(capacity);
            group_x.reserve(capacity);
            group_slope.reserve(capacity);
        }
        if (voxels) demand.reserve(voxels);
    }

    // Group entries are assigned before use. Demand is accumulated per pass.
    real* reset()
    {
        auto* values = demand.data();
        if (values)
            Kokkos::parallel_for("support_zero_demand", RowRange(ExecutionSpace{}, 0, demand.capacity()),
                KOKKOS_LAMBDA(std::size_t voxel) { values[voxel] = 0; });
        return values;
    }
};

template<template<class> class Buffer = device_buffer>
class transport_diagnostics_storage
{
    Buffer<hybrid_metabolism_diagnostics> hybrid;
    Buffer<buffer_shared_diagnostics> shared;

  public:
    using host_lifetime = population_workspace;

    void distribute(auto spread) { spread(hybrid, shared); }
    auto* metabolism_counters() { return hybrid.data(); }
    auto* buffer_counters() { return shared.data(); }
    auto metabolism_totals() const { return read(hybrid); }
    auto buffer_totals() const { return read(shared); }

    void reserve(bool metabolism, bool buffer)
    {
        if (metabolism) hybrid.reserve(1);
        if (buffer) shared.reserve(1);
        reset();
    }

    void reset()
    {
        if (hybrid.capacity()) hybrid.zero_bytes();
        if (shared.capacity()) shared.zero_bytes();
    }

  private:
    template<class T> static std::optional<T> read(const Buffer<T>& source)
    {
        if (!source.capacity()) return {};
        T stats{};
        source.download(std::span{&stats, 1});
        return stats;
    }
};
}
