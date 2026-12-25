#pragma once

#include "simulation/cell/types.h"
#include "simulation/cell/metabolism/parameters.h"

#include <cstddef>

namespace BioFVM
{
struct metabolic_fluxes
{
    real* values{};
    unsigned int width{};

    PC_HOST_DEVICE metabolic_flux_row row(cell_slot slot) const
    {
        return metabolic_flux_row{row_start(slot)};
    }

    PC_HOST_DEVICE real& at(cell_slot slot, unsigned int column) const
    {
        return row_start(slot)[column];
    }

    PC_HOST_DEVICE void clear(cell_slot slot) const
    {
        for (unsigned int column = 0; column < width; ++column)
            at(slot, column) = 0;
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int column = 0; column < width; ++column)
            at(to, column) = at(from, column);
    }

  private:
    PC_HOST_DEVICE real* row_start(cell_slot slot) const
    {
        return values + static_cast<std::size_t>(slot) * width;
    }
};
} // namespace BioFVM
