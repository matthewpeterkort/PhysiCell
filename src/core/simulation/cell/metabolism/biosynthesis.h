#pragma once

#include "simulation/cell/metabolism/parameters.h"

#include <limits>

namespace BioFVM
{
struct biosynthesis_values
{
    real biomass_produced, maintenance_satisfied, maintenance_shortfall;
};

// Conserved allocation of realized substrate supply to maintenance first and
// then biomass synthesis limited by the least-supplied precursor. Column 0 is
// biomass produced (fmol/cell/min), column 1 is maintenance satisfied (0/1),
// column 2 is summed maintenance shortfall (fmol/cell/min).
PC_HOST_DEVICE inline biosynthesis_values allocate_biosynthesis(
    const resident_biosynthesis_type& config, const resident_biosynthesis_term* terms,
    metabolic_flux_row fluxes)
{
    if (config.count == 0)
        return {real(0), real(0), real(0)};
    const auto eps = real(64) * std::numeric_limits<real>::epsilon();
    real shortfall = 0;
    bool satisfied = true;
    for (unsigned int i = 0; i < config.count; ++i)
    {
        const auto& term = terms[config.first + i];
        const auto supply = fluxes[term.flux_column];
        const auto available = supply > real(0) ? supply : real(0);
        const auto consumed = available < term.maintenance ? available : term.maintenance;
        const auto missing = term.maintenance - consumed;
        shortfall += missing;
        if (missing > eps * (term.maintenance > real(1) ? term.maintenance : real(1)))
            satisfied = false;
    }
    if (!satisfied || !(config.requested_rate > real(0)))
        return {real(0), satisfied ? real(1) : real(0), shortfall};
    real maximum = 0;
    bool has_precursor = false;
    for (unsigned int i = 0; i < config.count; ++i)
    {
        const auto& term = terms[config.first + i];
        if (!(term.coefficient > real(0)))
            continue;
        const auto supply = fluxes[term.flux_column];
        const auto available = supply > real(0) ? supply : real(0);
        const auto remaining = available > term.maintenance ? available - term.maintenance : real(0);
        const auto capacity = remaining / term.coefficient;
        if (!has_precursor || capacity < maximum)
            maximum = capacity;
        has_precursor = true;
    }
    if (!has_precursor)
        return {real(0), real(1), shortfall};
    const auto produced = config.requested_rate < maximum ? config.requested_rate : maximum;
    return {produced, real(1), shortfall};
}
}
