#pragma once

#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"

namespace BioFVM
{
class resident_membrane_contacts
{
    friend struct membrane_contacts_binding;
    unsigned int* rows{};

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_membrane_contacts_snapshot;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE unsigned int& at(cell_slot slot) const { return rows[slot]; }

    PC_HOST_DEVICE unsigned* begin(cell_slot slot) const
    {
        if (!rows) return nullptr;
        rows[slot] = 0;
        return rows + slot;
    }

    PC_HOST_DEVICE void seed(cell_slot slot) const { begin(slot); }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const
    {
        begin(from);
        begin(to);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (rows) rows[to] = rows[from];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (rows) stream.column(rows, count);
    }

    template<class Download> void capture(snapshot_type& snapshot, cell_slot count, Download download) const
    {
        snapshot.enabled = enabled();
        auto& values = snapshot.values;
        values.resize(enabled() ? count : 0);
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(unsigned int));
    }
};
}
