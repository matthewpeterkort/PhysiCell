#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

namespace BioFVM
{
struct metabolic_nutrient
{
    unsigned int substrate;
    real concentration_per_fmol;
};

struct michaelis_menten
{
    real max_rate, half_saturation;

    PC_HOST_DEVICE real demand(real concentration) const
    {
        return concentration > 0 ? max_rate * (concentration / (half_saturation + concentration)) : real(0);
    }
};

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
