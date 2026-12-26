#pragma once

#include "simulation/population/metabolic_snapshot.h"

#include "simulation/cell/types.h"
#include "simulation/cell/fate/cycle/growth.h"

namespace BioFVM
{
class resident_hypoxia_memory
{
    real* values{};

  public:
    using snapshot_type = hypoxia_snapshot;
    resident_hypoxia_memory() = default;
    resident_hypoxia_memory(real* memory) : values(memory) {}

    PC_HOST_DEVICE bool enabled() const { return values != nullptr; }
    PC_HOST_DEVICE void seed(cell_slot slot, const hypoxia_response& response) const { reset(slot, response); }
    PC_HOST_DEVICE void change_type(cell_slot slot, const hypoxia_response& response) const { reset(slot, response); }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    template<class Download> void capture(snapshot_type& output, std::size_t rows, Download download) const
    {
        output.capture(values, rows, download);
    }

    explicit operator bool() const
    {
        return values != nullptr;
    }

    PC_HOST_DEVICE real value(cell_slot slot) const
    {
        return values ? values[slot] : real(0);
    }

    PC_HOST_DEVICE void reset(cell_slot slot, const hypoxia_response& response) const
    {
        if (values)
            values[slot] = response.initial;
    }

    // Exposure is intensive. Division and compaction both preserve it.
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (values)
            values[to] = values[from];
    }

    PC_HOST_DEVICE inline void advance(cell_slot slot, const hypoxia_response& response, real oxygen, real dt) const;

    template <class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (values)
            stream.column(values, rows);
    }
};
} // namespace BioFVM
