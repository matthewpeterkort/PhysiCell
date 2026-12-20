#pragma once

#include "simulation/cell.h"

namespace BioFVM
{
PC_HOST_DEVICE inline void write_resident_rate(real* const* columns, cell_slot slot, unsigned int index, real value)
{
    if (auto* column = columns[index])
        column[slot] = value;
}
} // namespace BioFVM
