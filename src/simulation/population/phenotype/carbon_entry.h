#pragma once

#include "simulation/cell.h"
#include "simulation/cell/metabolism.h"
#include "../storage/intracellular.h"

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

    PC_HOST_DEVICE void apply(unsigned int type, intracellular_pool_row pools, real dt) const
    {
        const auto& network = types[type];
        if (!network.active || !(dt > real(0)) || !pools.data())
            return;
        for (unsigned int i = 0; i < network.count; ++i)
            (void)carbon_entry_reaction_step(reactions[network.first + i], terms, pools.data(), dt);
    }
};
} // namespace BioFVM
