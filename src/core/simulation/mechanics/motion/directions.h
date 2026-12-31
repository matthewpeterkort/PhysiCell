#pragma once

#include "simulation/primitives/stochastic/random_bits.h"
#include "simulation/primitives/stochastic/draw.h"

#include "simulation/cell/types.h"

#include <cmath>
#include <cstdint>

namespace BioFVM
{
using primitives::cell_random;
using primitives::event_occurs;

PC_HOST_DEVICE
inline void random_unit_direction(real z_draw, real angle_draw, bool flat, real (&direction)[3])
{
    constexpr real two_pi = 6.283185307179586476925286766559;
    const auto z = flat ? real(0) : real(2) * z_draw - real(1);
    const auto theta = two_pi * angle_draw;
    const auto radius = sqrt(real(1) - z * z);
    direction[0] = radius * cos(theta);
    direction[1] = radius * sin(theta);
    direction[2] = z;
}

// cos(theta) for a von Mises-Fisher direction centred on the heading,
// from a uniform draw u in [0, 1]. The marginal density of t = cos(theta)
// is proportional to exp(kappa * t) on [-1, 1]; the inversion form below
// (factoring exp(kappa)) stays finite for large kappa and reduces to
// 2u - 1 as kappa -> 0. kappa <= 0 is treated as the uniform limit.
PC_HOST_DEVICE
inline real vmf_cos_theta(real u, real kappa)
{
    // Below this, VMF is indistinguishable from uniform and the
    // log()/kappa form amplifies fp32 rounding; take the limit.
    if (kappa <= real(1e-3))
        return real(2) * u - real(1);
    const auto decay = exp(-real(2) * kappa);
    const auto inside = decay + u * (-expm1(-real(2) * kappa));
    const auto t = real(1) + log(inside) / kappa;
    return t < real(-1) ? real(-1) : (t > real(1) ? real(1) : t);
}

// New heading sampled from a von Mises-Fisher distribution with
// concentration kappa around the current heading. u_cos drives the
// polar angle, u_azimuth the azimuth in a frame built on the heading.
// Falls back to the uniform draw when the heading is degenerate.
PC_HOST_DEVICE
inline void turn_direction(const real (&heading)[3], real u_cos, real u_azimuth, real kappa, real (&direction)[3])
{
    real squared = 0;
    for (const real v : heading)
        squared += v * v;
    if (squared <= real(1e-32))
    {
        random_unit_direction(u_cos, u_azimuth, false, direction);
        return;
    }
    const auto scale = real(1) / sqrt(squared);
    real h[3];
    for (int axis = 0; axis < 3; ++axis)
        h[axis] = heading[axis] * scale;
    const auto t = vmf_cos_theta(u_cos, kappa);
    const auto ring2 = real(1) - t * t;
    const auto ring = sqrt(ring2 > real(0) ? ring2 : real(0));
    constexpr real two_pi = 6.283185307179586476925286766559;
    const auto azimuth = two_pi * u_azimuth;
    // Orthonormal frame: pick the axis least aligned with h.
    int pick = 0;
    const auto magnitude = [](real v) { return v < real(0) ? -v : v; };
    if (magnitude(h[1]) < magnitude(h[pick]))
        pick = 1;
    if (magnitude(h[2]) < magnitude(h[pick]))
        pick = 2;
    real axis_vec[3] = {0, 0, 0};
    axis_vec[pick] = 1;
    const auto dot = axis_vec[0] * h[0] + axis_vec[1] * h[1] + axis_vec[2] * h[2];
    real e1[3];
    for (int axis = 0; axis < 3; ++axis)
        e1[axis] = axis_vec[axis] - dot * h[axis];
    real e1_norm = 0;
    for (const real v : e1)
        e1_norm += v * v;
    e1_norm = sqrt(e1_norm);
    for (int axis = 0; axis < 3; ++axis)
        e1[axis] /= e1_norm;
    real e2[3] = {h[1] * e1[2] - h[2] * e1[1], h[2] * e1[0] - h[0] * e1[2], h[0] * e1[1] - h[1] * e1[0]};
    const auto ca = cos(azimuth);
    const auto sa = sin(azimuth);
    for (int axis = 0; axis < 3; ++axis)
        direction[axis] = t * h[axis] + ring * (ca * e1[axis] + sa * e2[axis]);
}
} // namespace BioFVM
