#pragma once

#include "simulation/intracellular/setup/inputs.h"

namespace PhysiCell::chemistry_setup
{
using Inventory = std::map<std::string, double>;
bool close_inventory(double lhs, double rhs);
Inventory inventory_of(const Intracellular_Chemistry& chemistry, unsigned int index,
                       const Protein_Synthesis_Config* synthesis);
Inventory reaction_inventory_delta(const Chemistry_Inputs& inputs,
                                   const Intracellular_Reaction& reaction,
                                   const Protein_Synthesis_Config* synthesis);
}
