#pragma once

#include "gpu/host_device.h"

#include "simulation/precision.h"

#include <cmath>

namespace BioFVM
{
PC_HOST_DEVICE
inline real temporal_chemotaxis_fraction(real concentration, real half_saturation)
{
    const real positive = concentration > real(0) ? concentration : real(0);
    return positive / (half_saturation + positive);
}

PC_HOST_DEVICE
inline real temporal_chemotaxis_signal(real concentration, real half_saturation, real adaptation)
{
    return temporal_chemotaxis_fraction(concentration, half_saturation) - adaptation;
}

PC_HOST_DEVICE
inline real temporal_chemotaxis_step(real adaptation, real fraction, real adaptation_time, real dt)
{
    if (dt == real(0))
        return adaptation;
    return fraction + (adaptation - fraction) * exp(-dt / adaptation_time);
}

// Exponential twiddle duration from a uniform draw u in [0, 1) and
// the mean twiddle_time; 0 for a non-positive mean (instant redraw).
PC_HOST_DEVICE
inline real temporal_chemotaxis_twiddle_duration(real u, real twiddle_time)
{
    if (!(twiddle_time > real(0)) || !(u < real(1)))
        return real(0);
    return -twiddle_time * log(real(1) - u);
}

// Per-run persistence draw: a mean-preserving lognormal with
// coefficient of variation `spread` around the base persistence.
// E[draw] = base, so the run-length mean is unchanged; the
// mixture of exponentials over the draw gives the aggregate
// survival a k < 1 shape. A non-positive spread (or a degenerate
// uniform) returns the base exactly, so disabled behavior is
// bit-identical. u1, u2 are independent uniforms in [0, 1).
PC_HOST_DEVICE
inline real temporal_chemotaxis_persistence_draw(real u1, real u2, real base, real spread)
{
    if (!(spread > real(0)) || !(u1 > real(0)) || !(u1 < real(1)) || !(u2 >= real(0)) || !(u2 < real(1)))
        return base;
    const real sigma = sqrt(log(real(1) + spread * spread));
    constexpr real pi = 3.14159265358979323846;
    const real z = sqrt(real(-2) * log(u1)) * cos(real(2) * pi * u2);
    return base * exp(sigma * z - real(0.5) * sigma * sigma);
}

// Run-start memory signal: fraction change since the last
// redraw, saturated to (-1, 1) by signal_scale. Rectified
// clamps decreases to 0 (only increases suppress tumbling).
PC_HOST_DEVICE
inline real temporal_chemotaxis_memory_signal(real fraction, real memory, real signal_scale, bool rectified)
{
    if (!(signal_scale > real(0)))
        return real(0);
    const real change = fraction - memory;
    real signal = change / (signal_scale + (change < real(0) ? -change : change));
    if (rectified && signal < real(0))
        signal = real(0);
    return signal;
}

PC_HOST_DEVICE
inline real temporal_chemotaxis_probability(real signal, real persistence_time, real tumble_response, real dt,
                                             real level_response = real(0), real fraction = real(0),
                                             real memory_signal = real(0), real rate_response = real(0),
                                             real inhibition_response = real(0), real inhibition_fraction = real(0))
{
    // Absolute-level term (level_response * fraction), EMA
    // temporal term (tumble_response * signal), run-start
    // memory term (rate_response * memory_signal) and a
    // second, higher-threshold Hill inhibition term
    // (-inhibition_response * inhibition_fraction) that can
    // turn the level response down at high concentration.
    // With level_response and rate_response == 0 (and
    // inhibition_response == 0) this is exactly the previous law.
    real exponent = level_response * fraction + tumble_response * signal + rate_response * memory_signal -
                    inhibition_response * inhibition_fraction;
    if (exponent < real(-30))
        exponent = real(-30);
    else if (exponent > real(30))
        exponent = real(30);
    const real rate = (real(1) / persistence_time) * exp(-exponent);
    return real(1) - exp(-rate * dt);
}
} // namespace BioFVM
