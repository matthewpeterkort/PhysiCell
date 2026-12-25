#pragma once

#include "simulation/population/phenotype/metabolism/biosynthesis.h"
#include "simulation/cell/metabolism/biosynthesis.h"

namespace BioFVM
{
PC_HOST_DEVICE inline void resident_biosynthesis_view::update(cell_slot slot, const resident_cell_attributes& cell,
                            metabolic_flux_row fluxes) const
{
    if (cell.death >= 0 || cell.outside || !cell.active)
    {
        clear(slot);
        return;
    }
    const auto& config = types[cell.type];
    const auto out = allocate_biosynthesis(config, terms, fluxes);
    const auto offset = static_cast<std::size_t>(slot) * resident_biosynthesis_columns;
    values[offset] = out.biomass_produced;
    values[offset + 1] = out.maintenance_satisfied;
    values[offset + 2] = out.maintenance_shortfall;
}
}
