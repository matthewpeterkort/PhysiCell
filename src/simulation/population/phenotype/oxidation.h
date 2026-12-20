#pragma once

#include "metabolic_fluxes.h"
#include "simulation/cell.h"
#include "simulation/cell/metabolism.h"

namespace BioFVM
{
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

    PC_HOST_DEVICE void commit(cell_slot slot, unsigned int type,
                               const oxidation_step_values& values, metabolic_fluxes fluxes) const
    {
        const auto& pathway = parameters[type];
        fluxes.at(slot, pathway.consumption_column) = values.oxidation_rate;
        fluxes.at(slot, pathway.release_column) = values.product_release_rate;
    }
};
} // namespace BioFVM
