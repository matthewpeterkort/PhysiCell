#pragma once

#include "simulation/cell/fate/cycle/growth.h"
#include <cmath>

namespace BioFVM
{
PC_HOST_DEVICE inline real response_curve::activation(real value) const
{
    return value > 0 ? real(1) / (real(1) + pow(half / value, power)) : real(0);
}

PC_HOST_DEVICE inline real hypoxia_response::advance(real memory, real oxygen, real dt) const
{
    const bool low = oxygen < threshold;
    const real target = low ? 1 : 0;
    return memory + (target - memory) * -expm1(-dt / (low ? induction_time : recovery_time));
}
}
