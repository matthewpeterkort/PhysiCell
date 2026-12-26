#pragma once

#include "simulation/population/metabolic_snapshot.h"

#include "simulation/contracts/slot_column.h"
#include "simulation/cell/fate/cycle/response.h"

namespace BioFVM
{
class resident_hypoxia_memory final : public slot_column<real>
{
  public:
    using snapshot_type = hypoxia_snapshot;

    PC_HOST_DEVICE constexpr real value(cell_slot slot) const noexcept { return enabled() ? at(slot) : real(0); }
    PC_HOST_DEVICE void seed(cell_slot slot, const hypoxia_response& response) const
    {
        if (enabled()) write(slot) = response.initial;
    }
    PC_HOST_DEVICE void change_type(cell_slot slot, const hypoxia_response& response) const { seed(slot, response); }
    // Exposure is intensive. Division and compaction both preserve it.
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }
    PC_HOST_DEVICE void advance(cell_slot slot, const hypoxia_response& response, real oxygen, real dt) const
    {
        write(slot) = response.advance(at(slot), oxygen, dt);
    }

    template<class Download> void capture(snapshot_type& output, std::size_t rows, Download download) const
    {
        output.capture(data(), rows, download);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (enabled()) stream.column(data(), rows);
    }
};
}
