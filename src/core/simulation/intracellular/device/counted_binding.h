#pragma once

#include "simulation/cell/types.h"

#include "simulation/intracellular/records/reaction.h"

#include "simulation/primitives/stochastic/molecule_events.h"

namespace BioFVM
{
// Hybrid mass action. The precursor pools are continuous, but a complex
// forms or dissociates only in whole units, before shared resource allocation.
struct counted_binding
{
    PC_HOST_DEVICE static bool sample(const chemical_reaction& reaction, const chemical_term* terms,
                                       const real* opening, real& request, unsigned int seed,
                                       std::uint64_t event, gpu_cell_id cell, std::uint64_t& count)
    {
        if (reaction.law == chemical_rate::first_order)
        {
            const auto pool = opening[reaction.driver];
            const auto exposure = pool > 0 ? request / pool : real(0);
            return molecule_events::degradation(pool, exposure, seed, event, cell, reaction.count_key, count, request);
        }
        const auto a = terms[reaction.first].species.value;
        const auto b = terms[reaction.first + 1].species.value;
        if (a == b)
        {
            // Exclude self-pairs. The supplied association constant uses
            // the same ordered-pair convention as continuous mass action.
            const double n = double(opening[a]) * molecules_per_fmol;
            request = n > 1 ? real(request * ((n - 1) / n)) : real(0);
        }
        return molecule_events::production(request, seed, event, cell, reaction.count_key, count, request);
    }
};
}
