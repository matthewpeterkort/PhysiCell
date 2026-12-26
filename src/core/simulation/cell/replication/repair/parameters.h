#pragma once

#include "simulation/cell/replication/parameters.h"
#include "simulation/intracellular/records/regulation.h"

namespace BioFVM
{
struct dna_damage_parameters
{
    real initial{}, induction{}, repair{}, daughter_fraction{};
    real synthesis_yield{}, analog_yield{}, shortage_yield{};
    regulator_range induction_regulators, repair_regulators;
    real collapse_yield{};
};

struct lesion_parameters
{
    dna_damage_parameters kinetics{};
    real cleavage_yield{};
    unsigned int column{}, route_first{}, route_end{};
};

struct repair_parameters
{
    unsigned int column{}, enzyme{}, phase = no_chemical_index;
    unsigned int energy = no_chemical_index, spent = no_chemical_index;
    unsigned int free_low = no_chemical_index, spent_low = no_chemical_index;
    real rate{}, turnover{}, cost{};
    regulator_range regulators{};
};

struct lesion_value
{
    double count{};
    real request{}, funded{};
};
}
