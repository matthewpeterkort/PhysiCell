#pragma once

#include "simulation/intracellular/state/column.h"
#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/primitives/inheritance/partition.h"

namespace BioFVM
{
class resident_fluxes final : public column_matrix<chemical_flux, resident_fluxes_snapshot>
{
    PC_HOST_DEVICE constexpr chemical_flux& writable_flux(cell_slot slot, unsigned column) const noexcept
    {
        return write_row(slot)[column];
    }

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_fluxes_snapshot;

    PC_HOST_DEVICE bool record_extent(cell_slot slot, unsigned int column, real amount, real inverse_step) const
    {
        auto& value = writable_flux(slot, column);
        value.rate += amount * inverse_step;
        value.extent += amount;
        return std::isfinite(value.rate) && std::isfinite(value.extent);
    }

    PC_HOST_DEVICE constexpr const chemical_flux& flux(cell_slot slot, unsigned column) const noexcept { return row(slot)[column]; }

    PC_HOST_DEVICE void clear_rates(cell_slot slot) const
    {
        for (unsigned int i = 0; i < columns(); ++i)
            writable_flux(slot, i).rate = 0;
    }

    PC_HOST_DEVICE void seed(cell_slot slot) const
    {
        for (unsigned int col = 0; col < columns(); ++col)
            writable_flux(slot, col) = {};
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const
    {
        for (unsigned int col = 0; col < columns(); ++col)
        {
            auto& original = writable_flux(from, col);
            writable_flux(to, col) = {0, primitives::split_equally(original.extent)};
        }
    }
};
}
