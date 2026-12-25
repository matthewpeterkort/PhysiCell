#pragma once

#include "simulation/lineage/records.h"
#include "gpu/device_buffer.h"
#include "simulation/cell/types.h"

#include <cstddef>
#include <vector>

namespace BioFVM
{
class column_storage;

struct resident_lineage
{
    lineage_entry* ancestry{};
    lineage_event* events{};
    unsigned long long* count{};
    std::size_t capacity{};

    explicit operator bool() const
    {
        return ancestry != nullptr;
    }

    KOKKOS_FUNCTION void seed(cell_slot slot, gpu_cell_id id) const
    {
        if (ancestry)
            ancestry[slot] = {id, gpu_no_cell, 0};
    }

    KOKKOS_FUNCTION void divide(cell_slot parent, cell_slot daughter, gpu_cell_id parent_id,
                                gpu_cell_id daughter_id) const
    {
        if (!ancestry)
            return;
        auto& ancestor = ancestry[parent];
        ++ancestor.generation;
        ancestry[daughter] = {ancestor.founder, parent_id, ancestor.generation};
        record({parent_id, daughter_id, lineage_event_kind::division});
    }

    KOKKOS_FUNCTION void record_loss(gpu_cell_id id) const
    {
        if (ancestry)
            record({id, gpu_no_cell, lineage_event_kind::loss});
    }

    KOKKOS_FUNCTION void record_fate(gpu_cell_id id, lineage_event_kind kind, unsigned int index) const
    {
        if (ancestry)
            record({id, index, kind});
    }

    KOKKOS_FUNCTION void record_timed(gpu_cell_id id, lineage_event_kind kind, double time) const
    {
        if (ancestry)
            record({id, gpu_no_cell, kind, time});
    }

    KOKKOS_FUNCTION void relocate(cell_slot from, cell_slot to) const
    {
        if (ancestry)
            ancestry[to] = ancestry[from];
    }

    template <class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (ancestry)
            stream.column(ancestry, rows);
    }

  private:
    KOKKOS_FUNCTION void record(lineage_event event) const
    {
        const auto index = Kokkos::atomic_fetch_add(count, 1ULL);
        if (index < capacity)
            events[index] = event;
    }
};

class lineage_storage
{
    device_buffer<lineage_event> events;
    device_buffer<unsigned long long> count;

  public:
    resident_lineage allocate(column_storage& columns, cell_slot slots, bool extrusion);
    std::vector<lineage_event> drain();
};
} // namespace BioFVM
