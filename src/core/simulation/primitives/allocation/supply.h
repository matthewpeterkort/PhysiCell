#pragma once

#include "simulation/precision.h"
#include "gpu/host_device.h"

namespace BioFVM::primitives
{
// Every cell sees the same pre-consumption concentration. A shortage
// scales all requests proportionally, independent of the order of cells.
struct nutrient_balance
{
    real remaining;
    real fraction;
};

PC_HOST_DEVICE
inline nutrient_balance consume_nutrient(real concentration, real requested_rate, real concentration_per_rate)
{
    if (requested_rate <= 0 || concentration <= 0)
        return {concentration, 0};
    const auto requested = requested_rate * concentration_per_rate;
    if (requested >= concentration)
        return {0, (concentration / requested_rate) / concentration_per_rate};
    return {concentration - requested, 1};
}
}
