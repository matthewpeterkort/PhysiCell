#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

#include <cmath>

namespace BioFVM::primitives
{
PC_HOST_DEVICE inline real switch_probability(real leaving, real returning, real dt)
{
    const auto total = leaving + returning;
    return leaving > 0 ? real(-expm1(-total * dt) * (leaving / total)) : 0;
}
}
