#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"
#include "simulation/primitives/quantities/compartment.h"
#include "simulation/primitives/reactions/term.h"

#include <limits>

namespace BioFVM::primitives
{
template<class Reaction>
PC_HOST_DEVICE inline real reaction_rate(const Reaction& reaction, real rate, const StoichiometricTerm* terms,
                                         const real* pools, Concentrations scales)
{
    switch (reaction.law)
    {
    case chemical_rate::constant: break;
    case chemical_rate::first_order: rate *= pools[reaction.driver]; break;
    case chemical_rate::permeation:
        rate *= pools[reaction.driver] * scales.scale(reaction.measure);
        break;
    case chemical_rate::enzyme:
        rate *= pools[reaction.catalyst];
        [[fallthrough]];
    case chemical_rate::saturation:
    {
        const auto concentration = pools[reaction.driver] * scales.scale(reaction.measure);
        rate *= concentration > 0 ? real(1) / (real(1) + reaction.half / concentration) : real(0);
        break;
    }
    case chemical_rate::mass_action:
        rate *= pools[terms[reaction.first].species.value] * (pools[terms[reaction.first + 1].species.value] * scales.scale(reaction.measure));
        break;
    }
    if (reaction.inhibitor != std::numeric_limits<unsigned int>::max())
        rate /= 1 + pools[reaction.inhibitor] * scales.scale(reaction.inhibition_measure) / reaction.inhibition_half;
    return rate;
}
}
