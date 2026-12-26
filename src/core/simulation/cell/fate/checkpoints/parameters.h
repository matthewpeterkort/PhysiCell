#pragma once

#include "simulation/intracellular/records/index.h"
#include "simulation/primitives/quantities/compartment.h"

namespace BioFVM
{
struct checkpoint_parameters
{
    unsigned int phase = no_chemical_index, link = no_chemical_index, activity_column{};
    real pause{}, resume{}, commit{};
    bool molecular{};
    primitives::Compartment measure{};
};
}
