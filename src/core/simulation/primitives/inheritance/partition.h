#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

namespace BioFVM::primitives
{
// Preserve the historical equal split, including its rounding for subnormal amounts.
PC_HOST_DEVICE inline real split_equally(real& retained)
{
    retained *= real(0.5);
    return retained;
}

PC_HOST_DEVICE inline real take_fraction(real& amount, real fraction)
{
    const real share = amount * fraction;
    amount -= share;
    return share;
}

PC_HOST_DEVICE inline void repartition(real& retained, real& daughter, real fraction, bool reverse)
{
    auto remainder = retained + daughter;
    const auto portion = take_fraction(remainder, fraction);
    retained = reverse ? remainder : portion;
    daughter = reverse ? portion : remainder;
}
}
