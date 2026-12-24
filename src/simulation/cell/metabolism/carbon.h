#pragma once

#include "simulation/cell/metabolism/parameters.h"

namespace BioFVM
{
// One ordered reaction consumes available intracellular pools over dt, capped
// by its requested rate and available inputs, then produces outputs in place.
// Amounts are fmol, rates are fmol/cell/min and carbon balance is validated at
// configuration. Returns the allocated reaction rate in fmol/cell/min.
PC_HOST_DEVICE inline real carbon_entry_reaction_step(
    const resident_carbon_entry_reaction& reaction, const resident_carbon_entry_term* terms,
    real* amounts, real dt)
{
    if (!(dt > real(0)) || !(reaction.requested_rate > real(0)) || reaction.input_count == 0 ||
        reaction.output_count == 0)
        return real(0);
    real amount_limit = reaction.requested_rate * dt;
    for (unsigned int i = 0; i < reaction.input_count; ++i)
    {
        const auto& term = terms[reaction.input_first + i];
        const auto available = amounts[term.substrate] > real(0) ? amounts[term.substrate] : real(0);
        const auto input_limit = available / term.coefficient;
        if (input_limit < amount_limit)
            amount_limit = input_limit;
    }
    if (!(amount_limit > real(0)))
        return real(0);
    const auto rate = amount_limit / dt;
    for (unsigned int i = 0; i < reaction.input_count; ++i)
    {
        const auto& term = terms[reaction.input_first + i];
        const auto consumed = rate * dt * term.coefficient;
        auto& amount = amounts[term.substrate];
        amount = amount > consumed ? amount - consumed : real(0);
    }
    for (unsigned int i = 0; i < reaction.output_count; ++i)
    {
        const auto& term = terms[reaction.output_first + i];
        amounts[term.substrate] += rate * dt * term.coefficient;
    }
    return rate;
}
}
