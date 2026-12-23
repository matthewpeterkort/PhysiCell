#include "simulation/intracellular/setup/inventory.h"
#include "simulation/cell/model/cell_definitions.h"
#include "simulation/intracellular/model/network.h"
#include "simulation/field/host/microenvironment.h"
#include "simulation/population/setup_data.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace PhysiCell::chemistry_setup
{
using namespace BioFVM;

bool close_inventory(double lhs, double rhs)
{
    return std::abs(lhs - rhs) <= 1e-10 * std::max({1.0, std::abs(lhs), std::abs(rhs)});
}

Inventory inventory_of(const Intracellular_Chemistry& chemistry, unsigned int index,
                       const Protein_Synthesis_Config* synthesis)
{
    Inventory result;
    const auto& species = chemistry.species[index];
    for (const auto& [key, value] : species.inventory)
        result[key] += value;
    if (synthesis)
        for (const auto& protein : synthesis->proteins)
            if (species.name == protein.name ||
                (protein.immature_pool && species.name == *protein.immature_pool))
                if (result.empty())
                    result[protein.name] = 1;
    return result;
}

Inventory reaction_inventory_delta(const Chemistry_Inputs& inputs,
                                   const Intracellular_Reaction& reaction,
                                   const Protein_Synthesis_Config* synthesis)
{
    Inventory result;
    const auto apply = [&](const Chemical_Terms& terms, double sign) {
        for (const auto& [name, coefficient] : terms)
        {
            const auto found = inputs.indices.find(name);
            if (found == inputs.indices.end())
                throw std::invalid_argument("Unknown species " + name + " in reaction " + reaction.name);
            for (const auto& [inventory, weight] : inventory_of(inputs.chemistry, found->second.value, synthesis))
                result[inventory] += sign * coefficient * weight;
        }
    };
    apply(reaction.reactants, -1.0);
    apply(reaction.products, 1.0);
    return result;
}
}
