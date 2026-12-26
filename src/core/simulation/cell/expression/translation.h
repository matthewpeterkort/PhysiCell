#pragma once

#include "simulation/intracellular/records/reaction_inputs.h"
#include "simulation/cell/metabolism/budget.h"
#include "simulation/primitives/stochastic/molecule_events.h"

namespace BioFVM
{
// Requests use whole-protein fmol. Only the priority reservation uses residues.
PC_HOST_DEVICE inline bool reserve_translation(const chemical_reaction* reactions, unsigned int count, real* requests,
                                               real capacity)
{
    if (!std::isfinite(capacity) || capacity < 0)
        return false;
    for (unsigned int first = 0; first < count;)
    {
        if (reactions[first].action != production_action::synthesis)
        {
            ++first;
            continue;
        }
        unsigned int end = first;
        real demand = 0;
        while (end < count && reactions[end].action == production_action::synthesis &&
               reactions[end].priority == reactions[first].priority)
        {
            demand += requests[end] * reactions[end].residues;
            ++end;
        }
        if (!std::isfinite(demand))
            return false;
        if (demand > capacity)
        {
            const auto scale = capacity / demand;
            for (auto r = first; r < end; ++r)
                requests[r] *= scale;
        }
        capacity = fmax(real(0), capacity - demand);
        first = end;
    }
    return true;
}

PC_HOST_DEVICE inline real production_request(const chemical_reaction& reaction, const reaction_inputs& inputs,
                                              const chemical_term* terms, const chemical_regulator* regulators, real dt,
                                              real size)
{
    if (reaction.action == production_action::maturation || reaction.action == production_action::turnover)
    {
        const auto rate = reaction.rate * inputs.modulation(regulators, reaction.regulators);
        return inputs.pools[reaction.driver] * -expm1(-rate * dt);
    }
    const auto amount = inputs.request(reaction, terms, regulators, dt);
    return reaction.action == production_action::synthesis ? amount * size : amount;
}
} // namespace BioFVM
