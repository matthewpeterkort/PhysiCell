#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

namespace BioFVM
{
struct michaelis_menten
{
    real max_rate, half_saturation;
    real hypoxic_max_rate = max_rate;

    PC_HOST_DEVICE real demand(real concentration, real memory = 0) const
    {
        const real maximum = max_rate + memory * (hypoxic_max_rate - max_rate);
        return concentration > 0 ? maximum * (concentration / (half_saturation + concentration)) : real(0);
    }
};

// Net lactate export follows the glucose actually allocated to this cell.
struct lactate_production
{
    unsigned int glucose_column;
    real normal_yield, hypoxic_yield;

    PC_HOST_DEVICE real release(real glucose_uptake, real memory) const
    {
        return glucose_uptake * (normal_yield + memory * (hypoxic_yield - normal_yield));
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
