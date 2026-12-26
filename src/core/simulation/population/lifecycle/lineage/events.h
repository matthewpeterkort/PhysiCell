#pragma once

#include "simulation/lineage/records.h"
#ifdef PHYSICELL_KOKKOS
#include <Kokkos_Core.hpp>
#else
#include <atomic>
#endif
#include "simulation/cell/types.h"

#include <cstddef>
#include <vector>

namespace BioFVM
{
class lineage_writer
{
    template<template<class> class> friend class lineage_event_storage;
    friend class resident_lineage;
    lineage_event* events{};
    unsigned long long* count{};
    std::size_t capacity{};

    PC_HOST_DEVICE void record(lineage_event event) const
    {
#ifdef PHYSICELL_KOKKOS
        const auto index = Kokkos::atomic_fetch_add(count, 1ULL);
#else
        const auto index = std::atomic_ref(*count).fetch_add(1ULL, std::memory_order_relaxed);
#endif
        if (index < capacity) events[index] = event;
    }
};

class resident_lineage
{
    template<template<class> class> friend struct lineage_binding;
    lineage_entry* ancestry{};
    lineage_writer writer{};

  public:
    using snapshot_type = resident_lineage_snapshot;
    static constexpr bool changes_type = false;

    PC_HOST_DEVICE bool enabled() const { return ancestry != nullptr; }
    PC_HOST_DEVICE std::uint64_t generation(cell_slot slot) const { return ancestry[slot].generation; }

    explicit operator bool() const { return enabled(); }

    PC_HOST_DEVICE void seed(cell_slot slot, gpu_cell_id id) const
    {
        if (ancestry)
            ancestry[slot] = {id, gpu_no_cell, 0};
    }

    PC_HOST_DEVICE void divide(cell_slot parent, cell_slot daughter, gpu_cell_id parent_id,
                                gpu_cell_id daughter_id) const
    {
        if (!ancestry)
            return;
        auto& ancestor = ancestry[parent];
        ++ancestor.generation;
        ancestry[daughter] = {ancestor.founder, parent_id, ancestor.generation};
        writer.record({parent_id, daughter_id, lineage_event_kind::division});
    }

    PC_HOST_DEVICE void record_loss(gpu_cell_id id) const
    {
        if (ancestry)
            writer.record({id, gpu_no_cell, lineage_event_kind::loss});
    }

    PC_HOST_DEVICE void record_fate(gpu_cell_id id, lineage_event_kind kind, unsigned int index) const
    {
        if (ancestry)
            writer.record({id, index, kind});
    }

    PC_HOST_DEVICE void record_timed(gpu_cell_id id, lineage_event_kind kind, double time) const
    {
        if (ancestry)
            writer.record({id, gpu_no_cell, kind, time});
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (ancestry)
            ancestry[to] = ancestry[from];
    }

    template <class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (ancestry)
            stream.column(ancestry, rows);
    }

    template<class Download>
    void capture(snapshot_type& output, cell_slot rows, Download download) const
    {
        output.enabled = enabled();
        output.ancestry.resize(enabled() ? rows : 0);
        if (!output.ancestry.empty()) download(output.ancestry.data(), ancestry, rows * sizeof(lineage_entry));
    }
};
} // namespace BioFVM
