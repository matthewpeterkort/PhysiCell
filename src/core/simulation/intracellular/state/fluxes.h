#pragma once

#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/primitives/inheritance/partition.h"

namespace BioFVM
{
class resident_fluxes
{
    friend struct fluxes_binding;
    chemical_flux* rows{};
    unsigned int width{};

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_fluxes_snapshot;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE unsigned columns() const { return width; }
    PC_HOST_DEVICE chemical_flux* row(cell_slot slot) const
    {
        return width ? rows + static_cast<std::size_t>(slot) * width : nullptr;
    }

    PC_HOST_DEVICE bool record_extent(cell_slot slot, unsigned int column, real amount, real inverse_step) const
    {
        auto& value = flux(slot, column);
        value.rate += amount * inverse_step;
        value.extent += amount;
        return std::isfinite(value.rate) && std::isfinite(value.extent);
    }

    PC_HOST_DEVICE chemical_flux& flux(cell_slot slot, unsigned column) const { return row(slot)[column]; }

    PC_HOST_DEVICE void clear_rates(cell_slot slot) const
    {
        for (unsigned int i = 0; i < width; ++i)
            flux(slot, i).rate = 0;
    }

    PC_HOST_DEVICE void seed(cell_slot slot) const
    {
        for (unsigned int col = 0; col < width; ++col)
            flux(slot, col) = {};
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const
    {
        for (unsigned int col = 0; col < width; ++col)
        {
            auto& original = flux(from, col);
            flux(to, col) = {0, primitives::split_equally(original.extent)};
        }
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned i = 0; i < width; ++i)
            row(to)[i] = row(from)[i];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (rows) stream.column(rows, static_cast<std::size_t>(count) * width);
    }

    template<class Download> void capture(snapshot_type& snapshot, cell_slot count, Download download) const
    {
        auto& values = snapshot.values;
        values.resize(enabled() ? static_cast<std::size_t>(count) * width : 0);
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(chemical_flux));
    }
};
}
