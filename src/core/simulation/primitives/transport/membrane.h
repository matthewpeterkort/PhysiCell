#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"
#include <cmath>

namespace BioFVM::primitives
{
struct membrane_carrier
{
    real capacity, half, competitor_half;
    unsigned int competitor;
};

// Mao et al. Eq. S8. Inward includes the field-to-mM conversion so the
// implicit solver differentiates flux in the external field's units.
struct resident_membrane
{
    real inward, outward, initial, release, transfer;
    bool storage_only = false;

    real capacity{}, half{}, competitor_half{};
    unsigned int competitor{};
    unsigned int carrier_first{}, carrier_count{};

    PC_HOST_DEVICE bool exchanges() const { return inward > 0 || outward > 0 || capacity > 0 || carrier_count > 0; }
};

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

// All carriers see the same implicit intracellular concentration. The root
// lies between the linear-only solution and carrier equilibrium (external).
template<class Competitor>
PC_HOST_DEVICE inline membrane_flux_eval multi_carrier_exchange_step(
    real amount, real volume, const resident_membrane& p, const membrane_carrier* carriers,
    real dt, real external, Competitor competitor)
{
    const double cap = double(volume) * 1e-3;
    const double area = pow(double(volume), 2.0 / 3.0) * 1e-3;
    const double inward = area * p.inward;
    const double outward = area * p.outward;
    const double a = cap + dt * outward;
    const double rhs = amount + dt * inward * external;
    const double linear = rhs / a;
    double low = fmin(linear, double(external));
    double high = fmax(linear, double(external));
    double x = linear;
    for (int iteration = 0; ; ++iteration)
    {
        double flux = inward * external - outward * x;
        double forward = inward;
        double backward = outward;
        double carrier_flux = 0;
        for (unsigned int i = 0; i < p.carrier_count; ++i)
        {
            const auto& c = carriers[i];
            const double half = c.half * (1.0 + (c.competitor_half > 0 ?
                double(competitor(c.competitor)) / c.competitor_half : 0));
            const double denominator = half + external + x;
            const double occupancy = c.capacity / denominator;
            carrier_flux += occupancy * (external - x);
            forward += occupancy * ((half + 2 * x) / denominator);
            backward += occupancy * ((half + 2 * external) / denominator);
        }
        flux += carrier_flux;
        const double derivative = cap + dt * backward;
        const double residual = a * (x - linear) - dt * carrier_flux;
        const double next = x - residual / derivative;
        if (next == x || low == high || iteration == 63)
            return {real(x), real(flux), 0, real(forward * cap / derivative)};
        if (residual > 0)
            high = x;
        else
            low = x;
        const double candidate = next > low && next < high ? next : low + (high - low) * 0.5;
        if (candidate == x)
            return {real(x), real(flux), 0, real(forward * cap / derivative)};
        x = candidate;
    }
}

PC_HOST_DEVICE inline membrane_flux_eval direct_uptake_step(real vmax, real km, real external)
{
    const real c = external > 0 ? external : real(0);
    const real consumed = vmax * c / (km + c);
    return {c, consumed, consumed, vmax * km / ((km + c) * (km + c))};
}
}
