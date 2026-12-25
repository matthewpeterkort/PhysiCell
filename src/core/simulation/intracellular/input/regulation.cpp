#include "physicell_api/regulation_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/device/index.h"

#include <stdexcept>

namespace PhysiCell::chemistry_input
{
Reaction_Regulators read_regulators(Config_Node node, bool capacity)
{
    Reaction_Regulators result;
    for (const auto item : node.items())
    {
        item.check_keys(physicell_api::ReactionRegulator::Traits::field_names, "reaction regulator");
        const auto source = name(item, "source");
        const bool named = source == "species" || source == "substrate" || source == "lesion";
        const auto effect = name(item, "effect");
        const auto half = number(item, "half");
        const auto hill = number(item, "hill");
        if ((!named && source != "dna_damage" && source != "replication_stress" && source != "pressure" &&
             source != "stalled_forks" && source != "inherited_loci" && source != "membrane_contacts" &&
             source != "basal_traction" && source != "unattached_units" &&
             source != "chromosome_imbalance" && source != "missegregated_units" &&
             source != "maintenance_shortfall") ||
            (source == "maintenance_shortfall" && (!capacity || effect != "inhibit")) ||
            named != bool(item.get("name")) || (effect != "activate" && effect != "inhibit") ||
            half <= 0 || hill <= 0)
            throw std::invalid_argument("Invalid reaction regulator for " + source);
        result.push_back({source, named ? name(item, "name") : "", name(item, "units"), half, hill,
                          effect == "activate"});
    }
    return result;
}
}
