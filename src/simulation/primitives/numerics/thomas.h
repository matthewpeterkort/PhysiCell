#pragma once

#include "simulation/precision.h"
#include "gpu/host_device.h"

namespace BioFVM::primitives
{
PC_HOST_DEVICE
inline real thomas_blend(real current, real adjacent, real weight)
{
    const auto delta = adjacent - current;
    return weight < 0 ? adjacent + weight * delta : current + weight * delta;
}

PC_HOST_DEVICE
inline real thomas_forward(real value, real previous, real scale, real coefficient)
{
    if constexpr (sizeof(real) == 4)
        return thomas_blend(thomas_blend(value, 0, scale), previous, coefficient);
    return (value + scale * previous) / coefficient;
}

PC_HOST_DEVICE
inline real thomas_backward(real value, real previous, real coefficient)
{
    if constexpr (sizeof(real) == 4)
        return thomas_blend(value, previous, coefficient);
    return value - coefficient * previous;
}
}
