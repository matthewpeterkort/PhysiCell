#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"
#include "simulation/primitives/allocation/workspace.h"
#include "simulation/primitives/reactions/term.h"

#include <cmath>
#include <limits>

namespace BioFVM::primitives
{
template<class Reaction>
struct Requests
{
    const Reaction* reactions;
    const StoichiometricTerm* terms;
    unsigned int count, species;

    PC_HOST_DEVICE bool total_demand(chemical_workspace w) const
    {
        for (unsigned int s = 0; s < species; ++s)
            w.demand[s] = 0;
        for (unsigned int r = 0; r < count; ++r)
        {
            if (w.requests[r] <= 0)
                continue;
            const auto& reaction = reactions[r];
            for (auto i = reaction.first; i < reaction.products; ++i)
                w.demand[terms[i].species.value] += w.requests[r] * terms[i].coefficient;
        }
        for (unsigned int s = 0; s < species; ++s)
            if (!std::isfinite(w.demand[s]))
                return false;
        return true;
    }

    // Positive slots are active requests. Negative slots hold the final extent
    // of a frozen reaction. All active reactions have the same fulfillment.
    PC_HOST_DEVICE bool share(chemical_workspace w) const
    {
        real filled = 0;
        for (unsigned int round = 0; round <= count && round <= species; ++round)
        {
            if (!total_demand(w))
                return false;
            const real left = 1 - filled;
            real step = left;
            for (unsigned int s = 0; s < species; ++s)
                if (w.demand[s] > 0)
                    step = fmin(step, w.remaining[s] / w.demand[s]);
            filled += step;
            for (unsigned int s = 0; s < species; ++s)
            {
                if (w.demand[s] <= 0)
                    continue;
                const auto before = w.remaining[s];
                const auto debit = step * w.demand[s];
                if (!std::isfinite(debit) || debit - before > 8 * std::numeric_limits<real>::epsilon() * before)
                    return false;
                w.remaining[s] = before / w.demand[s] <= step ? real(0) : fmax(real(0), before - debit);
            }
            if (step == left)
            {
                for (unsigned int r = 0; r < count; ++r)
                    w.requests[r] = fabs(w.requests[r]);
                return true;
            }
            bool froze = false;
            for (unsigned int r = 0; r < count; ++r)
            {
                if (w.requests[r] <= 0)
                    continue;
                const auto& reaction = reactions[r];
                for (auto i = reaction.first; i < reaction.products; ++i)
                    if (w.remaining[terms[i].species.value] == 0)
                    {
                        w.requests[r] *= -filled;
                        froze = true;
                        break;
                    }
            }
            if (!froze)
                return false;
        }
        return false;
    }

    // Preserve the original one-pass rule and arithmetic for existing profiles.
    template<bool FreezeSubset = false>
    PC_HOST_DEVICE bool legacy(chemical_workspace w) const
    {
        if (!total_demand(w))
            return false;
        for (unsigned int r = 0; r < count; ++r)
        {
            const auto& reaction = reactions[r];
            if constexpr (FreezeSubset)
                if (reaction.redistribute)
                    continue;
            real fraction = 1;
            for (auto i = reaction.first; i < reaction.products; ++i)
            {
                const auto s = terms[i].species.value;
                if (w.demand[s] > w.opening[s])
                    fraction = fmin(fraction, w.opening[s] / w.demand[s]);
            }
            w.requests[r] *= fraction;
            for (auto i = reaction.first; i < reaction.products; ++i)
                w.remaining[terms[i].species.value] -= w.requests[r] * terms[i].coefficient;
            if constexpr (FreezeSubset)
                w.requests[r] = -w.requests[r];
        }
        return true;
    }
};
}
