#pragma once

#include "simulation/intracellular/records/profile.h"
#include "simulation/cell/expression/variation.h"
#include "simulation/cell/types.h"

namespace BioFVM
{
// Host-only initial frames and live insertion use the same named columns.
PC_HOST_DEVICE inline void seed_pools(real* row, unsigned width, const chemical_species* species,
                                      const chemical_profile& profile)
{
    for (unsigned col = 0; col < width; ++col) row[col] = 0;
    for (unsigned i = 0; i < profile.species_count; ++i)
    {
        const auto& item = species[profile.species_first + i];
        if (!item.membrane) row[item.column] = item.initial;
    }
}

PC_HOST_DEVICE inline void seed_variation(production_variation_state* row, unsigned width,
                                          const chemical_reaction* reactions, const chemical_profile& profile,
                                          unsigned seed, gpu_cell_id id)
{
    for (unsigned col = 0; col < width; ++col) row[col] = {};
    for (unsigned r = 0; r < profile.reaction_count; ++r)
    {
        const auto& parameters = reactions[profile.reaction_first + r].variation;
        if (parameters.column != no_chemical_index)
            row[parameters.column].start(parameters, seed, id, 0, false, false, false, 0);
    }
}
}
