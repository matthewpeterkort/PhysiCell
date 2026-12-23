#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/primitives/quantities/compartment.h"

namespace PhysiCell
{
using Chemical_Terms = std::vector<std::pair<std::string, double>>;

struct Intracellular_Species
{
    std::string name, substrate;
    double initial_amount = 0;
    Chemical_Terms inventory;
    BioFVM::primitives::Compartment compartment{};
};

struct Reaction_Regulator
{
    std::string source, name, units;
    double half, hill;
    bool activates;
};

using Reaction_Regulators = std::vector<Reaction_Regulator>;
}
