#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"
#include <cmath>

namespace BioFVM::primitives
{
// Mao et al. Eq. S8 membrane mass-transfer coefficients in micron/min and
// initial intracellular concentration in mM.
struct resident_membrane
{
    real inward, outward, initial, release, transfer;
    bool storage_only = false;

    real capacity{}, half{}, competitor_half{};
    unsigned int competitor{};

    PC_HOST_DEVICE bool exchanges() const { return inward > 0 || outward > 0 || capacity > 0; }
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

PC_HOST_DEVICE inline membrane_flux_eval direct_uptake_step(real vmax, real km, real external)
{
    const real c = external > 0 ? external : real(0);
    const real consumed = vmax * c / (km + c);
    return {c, consumed, consumed, vmax * km / ((km + c) * (km + c))};
}
}
