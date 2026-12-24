#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/intracellular/model/terms.h"

namespace PhysiCell
{
struct Lesion_Repair_Config
{
    std::string name, enzyme, energy_pool, spent_energy_pool;
    double rate{}, turnover{}, cost{};
    std::optional<unsigned int> phase;
    Reaction_Regulators regulators;
};

struct DNA_Damage_Config
{
    double initial, induction, repair, daughter_fraction;
    double synthesis_yield, analog_yield, shortage_yield;
    Reaction_Regulators induction_regulators, repair_regulators;
    std::string lesion_class;
    double collapse_yield{}, cleavage_yield{};
    std::vector<Lesion_Repair_Config> routes;
};
}
