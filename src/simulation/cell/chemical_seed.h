#pragma once

#include "dna_damage.h"
#include "initial_measurement.h"
#include "replication_state.h"

namespace BioFVM
{
struct chemical_seed
{
    const chemical_profile& profile;
    const chemical_species* species;
    real* internal;
    real* membrane;
    replication_state* replication;
    dna_damage_state* damage;
    const lesion_parameters* classes{};
    lesion_value* counts{};

    PC_HOST_DEVICE void assign(const initial_measurement& item) const
    {
        switch (item.quantity)
        {
        case measured_quantity::pool:
        {
            const auto& pool = species[profile.species_first + item.index];
            (pool.membrane ? membrane : internal)[pool.column] = item.value;
            break;
        }
        case measured_quantity::progress: replication->progress = item.value * profile.replication.target; break;
        case measured_quantity::analog: replication->analog_incorporated = item.value; break;
        case measured_quantity::nucleotide: replication->incorporated = item.value; break;
        case measured_quantity::named_lesions:
            counts[classes[profile.lesion_first + item.index].column].count = item.value;
            break;
        case measured_quantity::lesions: damage->lesions = item.value; break;
        case measured_quantity::secretion:
        case measured_quantity::plate_area:
        case measured_quantity::plate_gap:
        case measured_quantity::plate_attached:
        case measured_quantity::phase:
        case measured_quantity::elapsed: break;
        }
    }
};
}
