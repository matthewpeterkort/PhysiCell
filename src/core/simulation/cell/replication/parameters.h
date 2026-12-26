#pragma once

#include "simulation/intracellular/records/index.h"

namespace BioFVM
{
// Amounts actually incorporated and unmet demand over one chemistry substep, in fmol.
struct replication_increment
{
    real synthesized{}, analog{}, shortage{}, collapsed{}, cleaved{};
};

struct replication_parameters
{
    unsigned int phase = no_chemical_index, exit_link = no_chemical_index;
    unsigned int nucleotide = no_chemical_index, analog = no_chemical_index;
    unsigned int death_model = 0;
    real target{}, rate{}, analog_weight{};
    real analog_stress{}, shortage_stress{}, repair{}, arrest{}, recovery{}, death_rate{};
    real initial_progress{}, initial_stress{};
};
}
