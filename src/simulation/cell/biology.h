#pragma once

#include "simulation/precision.h"
#include "gpu/host_device.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace BioFVM
{
enum class supply_source : unsigned char { none, concentration, uptake };

struct response_curve
{
    real half{}, power{1};

    PC_HOST_DEVICE real activation(real value) const
    {
        return value > 0 ? real(1) / (real(1) + pow(half / value, power)) : real(0);
    }
};

struct growth_control
{
    response_curve nutrient, crowding;
    supply_source source{};
    unsigned int input{};
    real entry_rate{};
};

struct hypoxia_response
{
    real threshold{}, induction_time{}, recovery_time{}, initial{};
    unsigned int substrate{};

    PC_HOST_DEVICE real advance(real memory, real oxygen, real dt) const
    {
        const bool low = oxygen < threshold;
        const real target = low ? 1 : 0;
        return memory + (target - memory) * -expm1(-dt / (low ? induction_time : recovery_time));
    }
};

struct fiber_direction
{
    real axis[3]{};
    real alignment{};
};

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

struct vessel_exchange
{
    std::size_t index;
    real blood, fraction;
};

enum class lineage_event_kind : unsigned char { division, loss };
struct lineage_event
{
    std::uint64_t cell, daughter;
    lineage_event_kind kind;
};

struct lineage_entry
{
    std::uint64_t founder, parent, generation;
};
}
