#pragma once

#include "simulation/population/metabolic_snapshot.h"

#include "simulation/cell/types.h"
#include "simulation/cell/metabolism/parameters.h"

#include <cstddef>

namespace BioFVM
{
class resident_metabolic_fluxes
{
    real* values{};
    unsigned int width{};

  public:
    using snapshot_type = metabolism_snapshot;
    resident_metabolic_fluxes() = default;
    resident_metabolic_fluxes(real* data, unsigned int columns) : values(data), width(columns) {}

    PC_HOST_DEVICE constexpr bool enabled() const noexcept { return width != 0; }
    PC_HOST_DEVICE constexpr unsigned int columns() const noexcept { return width; }
    PC_HOST_DEVICE void seed(cell_slot slot) const { clear(slot); }
    PC_HOST_DEVICE void change_type(cell_slot slot) const { clear(slot); }
    PC_HOST_DEVICE void inherit(cell_slot, cell_slot daughter) const { clear(daughter); }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (enabled()) stream.column(values, static_cast<std::size_t>(count) * width);
    }

    template<class Download>
    void capture(snapshot_type& output, std::size_t count, const std::vector<metabolic_column>& layout,
                 Download download) const
    {
        output.columns = layout;
        output.values.resize(count * width);
        if (!output.values.empty()) download(output.values.data(), values, output.values.size() * sizeof(real));
    }

    PC_HOST_DEVICE metabolic_flux_row row(cell_slot slot) const
    {
        return metabolic_flux_row{row_start(slot)};
    }

    PC_HOST_DEVICE constexpr real at(cell_slot slot, unsigned int column) const noexcept
    {
        return row_start(slot)[column];
    }

    PC_HOST_DEVICE void set(cell_slot slot, unsigned int column, real rate) const
    {
        row_start(slot)[column] = rate;
    }

    PC_HOST_DEVICE real limit(cell_slot slot, unsigned int column, real fraction) const
    {
        return row_start(slot)[column] *= fraction;
    }

    PC_HOST_DEVICE void clear(cell_slot slot) const
    {
        for (unsigned int column = 0; column < width; ++column)
            set(slot, column, 0);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int column = 0; column < width; ++column)
            set(to, column, at(from, column));
    }

  private:
    PC_HOST_DEVICE constexpr real* row_start(cell_slot slot) const noexcept
    {
        return enabled() ? values + static_cast<std::size_t>(slot) * width : nullptr;
    }
};
} // namespace BioFVM
