#pragma once

#include "simulation/precision.h"
#include "gpu/host_device.h"
#include "simulation/field/records/mesh/fiber.h"
#include <cmath>

namespace BioFVM
{
// Choose the nearest direction along an unoriented axis and preserve speed.
PC_HOST_DEVICE inline void guide_along_fibers(real* velocity, fiber_direction fiber, real strength, bool planar)
{
    const real blend = strength * fiber.alignment;
    if (blend == 0)
        return;
    if (planar)
        fiber.axis[2] = 0;
    const auto* axis = fiber.axis;
    const auto axis_norm = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    const auto speed = sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]);
    if (axis_norm == 0 || speed == 0)
        return;
    const auto dot = velocity[0] * axis[0] + velocity[1] * axis[1] + velocity[2] * axis[2];
    // The canonical sign handles the exactly perpendicular case.
    const auto first = axis[0] != 0 ? axis[0] : axis[1] != 0 ? axis[1] : axis[2];
    const auto along = (dot < 0 || (dot == 0 && first < 0) ? -speed : speed) / axis_norm;
    for (int i = 0; i < 3; ++i)
        velocity[i] = (1 - blend) * velocity[i] + blend * along * axis[i];
    const auto norm = sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]);
    for (int i = 0; i < 3; ++i)
        velocity[i] *= speed / norm;
}
}
