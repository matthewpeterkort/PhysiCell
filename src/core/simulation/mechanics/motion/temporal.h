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

PC_HOST_DEVICE
inline real temporal_chemotaxis_probability(real signal, real persistence_time, real tumble_response, real dt)
{
    real exponent = tumble_response * signal;
    if (exponent < real(-30))
        exponent = real(-30);
    else if (exponent > real(30))
        exponent = real(30);
    const real rate = (real(1) / persistence_time) * exp(-exponent);
    return real(1) - exp(-rate * dt);
}
} // namespace BioFVM
