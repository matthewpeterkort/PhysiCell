#pragma once

#include "simulation/cell/metabolism/parameters.h"
#include <cmath>

namespace BioFVM
{
struct oxidation_step_values
{
    real oxidation_rate, oxygen_used_rate, product_release_rate, unassigned_rate;
    real remaining_internal_amount, remaining_oxygen_amount, product_amount;
};

// Explicit oxygen- and pool-limited intracellular oxidation allocation.
// Rates are fmol/cell/min; amounts are fmol and stoichiometry is caller-supplied.
PC_HOST_DEVICE inline oxidation_step_values allocate_oxidation(
    real internal_amount, real cell_volume, real max_rate, real half_saturation,
    real oxygen_amount, real oxygen_per_substrate, real product_per_substrate, real dt)
{
    if (!(cell_volume > real(0)) || !(dt > real(0)) || !(half_saturation > real(0)) ||
        !(oxygen_per_substrate > real(0)))
        return {0, 0, 0, 0, 0, 0, 0};
    const auto internal = internal_amount > real(0) ? internal_amount : real(0);
    const auto oxygen = oxygen_amount > real(0) ? oxygen_amount : real(0);
    const auto concentration = internal / (cell_volume * real(1e-3));
    const auto requested = max_rate > real(0) && concentration > real(0) ?
        max_rate * concentration / (half_saturation + concentration) : real(0);
    real rate = requested;
    const auto pool_limit = internal / dt;
    if (pool_limit < rate)
        rate = pool_limit;
    const auto oxygen_limit = oxygen / (oxygen_per_substrate * dt);
    if (oxygen_limit < rate)
        rate = oxygen_limit;
    if (!(rate > real(0)))
        rate = 0;
    const auto oxidized = rate * dt;
    const auto oxygen_used = oxidized * oxygen_per_substrate;
    const auto product = oxidized * product_per_substrate;
    return {rate, oxygen_used / dt, product / dt,
            requested > rate ? requested - rate : real(0),
            internal > oxidized ? internal - oxidized : real(0),
            oxygen > oxygen_used ? oxygen - oxygen_used : real(0), product};
}
}
