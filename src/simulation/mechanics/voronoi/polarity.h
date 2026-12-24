#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

#include <cmath>

namespace BioFVM::voronoi
{
// Relax the shortest signed angle to the provisional velocity. The stochastic
// persistence process still owns redraws, and rotation preserves active speed.
PC_HOST_DEVICE inline void align(real (&active)[3], const real (&passive)[3], real elapsed)
{
    const auto x = active[0] + passive[0];
    const auto y = active[1] + passive[1];
    if ((x == 0 && y == 0) || (active[0] == 0 && active[1] == 0)) return;
    const auto angle = atan2(active[0] * y - active[1] * x, active[0] * x + active[1] * y);
    const auto turn = angle * -expm1(-elapsed);
    const auto c = cos(turn), s = sin(turn);
    const auto old_x = active[0];
    active[0] = c * old_x - s * active[1];
    active[1] = s * old_x + c * active[1];
}
} // namespace BioFVM::voronoi
