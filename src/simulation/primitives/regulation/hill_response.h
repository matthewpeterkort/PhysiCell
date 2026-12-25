#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

#include <cmath>

namespace BioFVM::primitives
{
PC_HOST_DEVICE inline real apply_positive_hill(real factor, real signal, real half, real power, bool activates)
{
    const real ratio = activates ? half / signal : signal / half;
    return factor / (real(1) + (power == 1 ? ratio : pow(ratio, power)));
}
}
