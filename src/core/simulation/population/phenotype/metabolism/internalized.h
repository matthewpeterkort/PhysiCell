#pragma once

#include "simulation/population/metabolic_snapshot.h"

namespace BioFVM
{
// Field exchange accounting in substrate units. These are separate from membrane pools in fmol.
class resident_internalized
{
    real* amounts{};
    unsigned int width{};

    PC_HOST_DEVICE real& amount(cell_slot slot, unsigned int s) const
    {
        return amounts[static_cast<std::size_t>(slot) * width + s];
    }

  public:
    using snapshot_type = internalized_snapshot;
    static constexpr bool changes_type = false;
    resident_internalized() = default;
    resident_internalized(real* data, unsigned int fields) : amounts(data), width(fields) {}

    PC_HOST_DEVICE bool enabled() const { return width != 0; }
    PC_HOST_DEVICE real read(cell_slot slot, unsigned int s) const { return enabled() ? amount(slot, s) : real(0); }
    PC_HOST_DEVICE void add(cell_slot slot, unsigned int s, real delta) const
    {
        if (enabled()) amount(slot, s) += delta;
    }

    PC_HOST_DEVICE void seed(cell_slot slot) const
    {
        for (unsigned int s = 0; s < width; ++s) amount(slot, s) = 0;
    }

    PC_HOST_DEVICE void divide(cell_slot parent, cell_slot daughter) const
    {
        for (unsigned int s = 0; s < width; ++s)
        {
            amount(parent, s) *= real(0.5);
            amount(daughter, s) = amount(parent, s);
        }
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int s = 0; s < width; ++s) amount(to, s) = amount(from, s);
    }

    PC_HOST_DEVICE void ingest(cell_slot source, cell_slot target) const
    {
        for (unsigned int s = 0; s < width; ++s)
        {
            amount(source, s) += amount(target, s);
            amount(target, s) = 0;
        }
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (enabled()) stream.column(amounts, static_cast<std::size_t>(count) * width);
    }

    template<class Download> void capture(snapshot_type& output, std::size_t count, Download download) const
    {
        output.amounts.resize(count * width);
        if (!output.amounts.empty()) download(output.amounts.data(), amounts, output.amounts.size() * sizeof(real));
    }
};
}
