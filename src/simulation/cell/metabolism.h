#pragma once

#include "metabolic_parameters.h"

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

// Net product release follows the substrate actually allocated to this cell.

struct membrane_flux_eval
{
    real x, flux, consumed, slope;
};

PC_HOST_DEVICE inline membrane_flux_eval membrane_exchange_step(
    real amount, real volume, real inward, real outward, real vmax, real km, real dt, real external)
{
    const real cap = volume * real(1e-3);
    const real surface = pow(volume, real(2.0 / 3.0));
    const real g_in = inward * surface * real(1e-3);
    const real g_out = outward * surface * real(1e-3);
    const real R = amount + dt * g_in * external;
    if (vmax == 0 && km == 0)
    {
        const auto denominator = cap + dt * g_out;
        const auto x = R / denominator;
        return {x, g_in * external - g_out * x, 0, g_in * cap / denominator};
    }
    if (R > 0)
    {
        const real aq = cap + dt * g_out;
        const real bq = aq * km + dt * vmax - R;
        const real disc = bq * bq + real(4) * aq * R * km;
        const real root = sqrt(disc);
        // Use the equivalent positive root that adds like-signed terms.
        // For a concentrated pool bq is negative and bq + root loses precision.
        const real x = bq < 0 ? (root - bq) / (real(2) * aq) :
            (real(2) * R * km) / (bq + root);
        const real consumed = vmax * x / (km + x);
        const real curvature = dt * vmax * km / ((km + x) * (km + x));
        const real denominator_x = cap + dt * g_out + curvature;
        return {x, g_in * external - g_out * x, consumed, g_in * (cap + curvature) / denominator_x};
    }
    const real consumed = 0;
    const real curvature = dt * vmax * km / (km * km);
    const real denominator_x = cap + dt * g_out + curvature;
    return {0, g_in * external, consumed, g_in * (cap + curvature) / denominator_x};
}

// Solve the intracellular end concentration for a trial bath concentration.
// The two directions compete for one carrier. Linear permeation is parallel.
PC_HOST_DEVICE inline membrane_flux_eval carrier_exchange_step(
    real amount, real volume, const resident_membrane& p, real dt, real external, real competitor)
{
    const double cap = volume * 1e-3;
    const double area = pow(double(volume), 2.0 / 3.0) * 1e-3;
    const double half = p.half * (1.0 + (p.competitor_half > 0 ? double(competitor) / p.competitor_half : 0));
    const double sum = half + external;
    const double a = cap + dt * area * p.outward;
    const double rhs = amount + dt * area * p.inward * external;
    const double b = a * sum - rhs + double(dt) * p.capacity;
    const double c = rhs * sum + double(dt) * p.capacity * external;
    const double root = sqrt(b * b + 4 * a * c);
    const double x = b < 0 ? (root - b) / (2 * a) : 2 * c / (root + b);
    const double occupancy = p.capacity / (sum + x);
    const double flux = area * (p.inward * double(external) - p.outward * x) + occupancy * (external - x);
    const double forward = area * p.inward + occupancy * (half + 2 * x) / (sum + x);
    const double backward = area * p.outward + occupancy * (half + 2 * external) / (sum + x);
    return {real(x), real(flux), 0, real(forward * cap / (cap + dt * backward))};
}

PC_HOST_DEVICE inline membrane_flux_eval direct_uptake_step(real vmax, real km, real external)
{
    const real c = external > 0 ? external : real(0);
    const real consumed = vmax * c / (km + c);
    return {c, consumed, consumed, vmax * km / ((km + c) * (km + c))};
}

// Every cell sees the same pre-consumption concentration. A shortage
// scales all requests proportionally, independent of the order of cells.
struct nutrient_balance
{
    real remaining;
    real fraction;
};

PC_HOST_DEVICE
inline nutrient_balance consume_nutrient(real concentration, real requested_rate, real concentration_per_rate)
{
    if (requested_rate <= 0 || concentration <= 0)
        return {concentration, 0};
    const auto requested = requested_rate * concentration_per_rate;
    if (requested >= concentration)
        return {0, (concentration / requested_rate) / concentration_per_rate};
    return {concentration - requested, 1};
}
}
