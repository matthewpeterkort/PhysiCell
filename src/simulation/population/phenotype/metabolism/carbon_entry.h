#pragma once

#include "simulation/cell.h"
#include "simulation/cell/metabolism/parameters.h"
#include "simulation/population/storage/chemistry/membrane.h"

namespace BioFVM
{
// Borrowed per-type carbon-entry network parameters. Each ordered reaction
// transforms existing intracellular membrane pools in place and conserves
// carbon by configuration validation; the pools retain their lifecycle owner.
struct resident_carbon_entry_view
{
    const resident_carbon_entry_type* types = nullptr;
    const resident_carbon_entry_reaction* reactions = nullptr;
    const resident_carbon_entry_term* terms = nullptr;

    PC_HOST_DEVICE bool enabled() const
    {
        return types != nullptr && reactions != nullptr && terms != nullptr;
    }

    PC_HOST_DEVICE const resident_carbon_entry_type& parameter(unsigned int type) const
    {
        return types[type];
    }

    PC_HOST_DEVICE inline void apply(unsigned int type, intracellular_pool_row pools, real dt) const;
};
} // namespace BioFVM
