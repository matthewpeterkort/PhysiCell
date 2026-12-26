#pragma once

#include "simulation/intracellular/records/index.h"
#include <cmath>

namespace BioFVM
{
struct origin_licensing
{
    unsigned int free_column = no_chemical_index, loaded_column = no_chemical_index;
    real sites_per_fmol{}, minimum{};
    unsigned int loading_reaction = no_chemical_index, loaded_pool{};
    real limit_fmol{}, yield{};

    PC_HOST_DEVICE void constrain(const real* opening, real* requests) const
    {
        if (loading_reaction != no_chemical_index)
            requests[loading_reaction] = fmin(requests[loading_reaction],
                                             fmax(real(0), limit_fmol - opening[loaded_pool]) / yield);
    }

    PC_HOST_DEVICE bool enabled() const { return loaded_column != no_chemical_index; }

    PC_HOST_DEVICE real available(real amount, real capacity) const
    {
        const auto loaded = amount * sites_per_fmol;
        return loaded < capacity ? loaded : capacity;
    }

    PC_HOST_DEVICE void unload(real& free, real& loaded) const
    {
        free += loaded;
        loaded = 0;
    }
};
}
