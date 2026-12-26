#pragma once

#include "simulation/primitives/identity/indices.h"

#include "simulation/precision.h"

namespace BioFVM
{
enum class regulator_source : unsigned char { species, substrate, pressure, dna_damage, replication_stress,
                                               stalled_forks, inherited_loci, membrane_contacts, maintenance_shortfall, lesion, basal_traction,
                                               unattached_units, chromosome_imbalance, missegregated_units, nuclear_species, cytoplasmic_species };

struct chemical_regulator
{
    regulator_source source;
    bool activates;
    unsigned int index;
    real half, hill;
};

using regulator_range = primitives::IndexRange;
}
