#pragma once

#include "simulation/cell.h"
#include "simulation/cell/biology.h"

namespace BioFVM
{
struct hypoxia_memory
{
    real* values{};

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
    PC_HOST_DEVICE void copy(cell_slot from, cell_slot to) const
    {
        if (values)
            values[to] = values[from];
    }

    PC_HOST_DEVICE void advance(cell_slot slot, const hypoxia_response& response, real oxygen, real dt) const
    {
        values[slot] = response.advance(values[slot], oxygen, dt);
    }

    template <class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (values)
            stream.column(values, rows);
    }
};
} // namespace BioFVM
