#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/intracellular/model/terms.h"

namespace PhysiCell
{
struct Intracellular_Reaction
{
    std::string name, law, driver, inhibitor, catalyst;
    Chemical_Terms reactants, products;
    double rate = 0, half = 0, inhibition_half = 0, area_um2 = 0;
    bool external = false;
    std::optional<unsigned int> phase, generation;
    std::optional<bool> quiescent;
    Reaction_Regulators regulators;
};
}
