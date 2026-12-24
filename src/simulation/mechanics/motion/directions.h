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
} // namespace BioFVM
