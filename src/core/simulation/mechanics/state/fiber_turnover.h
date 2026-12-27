#pragma once

#include "simulation/contracts/slot_column.h"
#include "simulation/mechanics/plate/records.h"

namespace BioFVM
{
class resident_fiber_turnover final : public slot_column<basal_fiber_state>
{
  public:
    using snapshot_type = fiber_turnover_snapshot;
    static constexpr auto initialization = plate_initialization::attachment;
    static constexpr bool changes_type = true;

    PC_HOST_DEVICE void seed(cell_slot slot, const plate_parameters* types, unsigned type, bool attached) const
    {
        if (enabled()) write(slot) = basal_fiber_state::seed(types[type].spreading.turnover, attached);
    }

    PC_HOST_DEVICE void measure(cell_slot slot, const plate_parameters* types, unsigned type, bool attached) const
    {
        seed(slot, types, type, attached);
    }

    PC_HOST_DEVICE void change_type(cell_slot slot, const plate_parameters* types, unsigned type, bool attached) const
    {
        seed(slot, types, type, attached);
    }

    PC_HOST_DEVICE void release(cell_slot slot) const
    {
        if (enabled()) write(slot) = {};
    }

    PC_HOST_DEVICE void divide(cell_slot parent, cell_slot daughter, const plate_parameters* types,
                               unsigned type, bool attached) const
    {
        if (!enabled()) return;
        if (!attached || types[type].spreading.division == footprint_division::round) release(parent);
        relocate(parent, daughter);
    }

    PC_HOST_DEVICE void advance(cell_slot slot, spreading_parameters& p, real dt, unsigned seed,
                                std::uint64_t epoch, gpu_cell_id id) const
    {
        if (!enabled()) return;
        auto& fibers = write(slot);
        p.traction_pN_per_um2 *= fibers.fraction(p.turnover);
        fibers.advance(p.turnover, dt, seed, epoch, id);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (enabled()) stream.tagged_column(0x46494201u, "basal fiber format", data(), count);
    }

    template<class Download> void capture(snapshot_type& out, cell_slot count, Download download) const
    {
        out.capture(data(), count, download);
    }
};
}
