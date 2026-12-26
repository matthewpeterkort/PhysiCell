#pragma once

#include "simulation/population/phenotype/metabolism/fluxes.h"
#include "simulation/cell/types.h"
#include "simulation/cell/metabolism/parameters.h"

namespace BioFVM
{
struct oxidation_step_values;

// Borrowed per-type oxidation parameters. Oxidation consumes the existing
// intracellular pool and writes the existing membrane consumption/product
// release flux columns; those owners retain their lifecycle transitions.
struct resident_oxidation_view
{
    const resident_oxidation_type* parameters = nullptr;

    PC_HOST_DEVICE bool enabled() const
    {
        return parameters != nullptr;
    }

    PC_HOST_DEVICE const resident_oxidation_type& parameter(unsigned int type) const
    {
        return parameters[type];
    }

    PC_HOST_DEVICE inline void commit(cell_slot slot, unsigned int type,
                               const oxidation_step_values& values, resident_metabolic_fluxes fluxes) const;
};
} // namespace BioFVM
