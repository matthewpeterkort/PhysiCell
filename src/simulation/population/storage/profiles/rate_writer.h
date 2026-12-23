#pragma once

#include "simulation/cell/types.h"
#include "simulation/limits.h"

namespace BioFVM
{
struct rate_column
{
    real* values{};
};

// Static secretion lives in the type/field table. Only writable fields
// need a row per cell. Death models have a separate, fixed index space.
struct resident_rates
{
    const rate_column* secretion{};
    unsigned int width{};
    real* death[resident_death_models]{};

    PC_HOST_DEVICE real* column(unsigned int field) const
    {
        return field < width ? secretion[field].values : nullptr;
    }

    PC_HOST_DEVICE void set_secretion(cell_slot slot, unsigned int field, real value) const
    {
        if (auto* rates = column(field)) rates[slot] = value;
    }

    PC_HOST_DEVICE void set_death(cell_slot slot, unsigned int model, real value) const
    {
        if (model < resident_death_models && death[model]) death[model][slot] = value;
    }

    PC_HOST_DEVICE void copy(cell_slot from, cell_slot to) const
    {
        for (unsigned int s = 0; s < width; ++s)
            if (auto* rates = secretion[s].values) rates[to] = rates[from];
        for (auto* rates : death)
            if (rates) rates[to] = rates[from];
    }
};
} // namespace BioFVM
