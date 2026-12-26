#include "io/input/model_fields.h"
#include "physicell_api/regulation_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/records/index.h"

#include <stdexcept>

namespace PhysiCell::chemistry_input
{
Reaction_Regulators read_regulators(const Model_List<physicell_api::ReactionRegulatorT>& node, bool capacity)
{
    Reaction_Regulators result;
    for (const auto& item : node)
    {
        const auto source = name(item->source, "source");
        const bool named = source == "species" || source == "substrate" || source == "lesion";
        const auto effect = name(item->effect, "effect");
        const auto half = number(item->half, "half");
        const auto hill = number(item->hill, "hill");
        if ((!named && source != "dna_damage" && source != "replication_stress" && source != "pressure" &&
             source != "stalled_forks" && source != "inherited_loci" && source != "membrane_contacts" &&
             source != "basal_traction" && source != "unattached_units" &&
             source != "chromosome_imbalance" && source != "missegregated_units" &&
             source != "maintenance_shortfall") ||
            (source == "maintenance_shortfall" && (!capacity || effect != "inhibit")) ||
            named != item->has_name() || (effect != "activate" && effect != "inhibit") ||
            half <= 0 || hill <= 0)
            throw std::invalid_argument("Invalid reaction regulator for " + source);
        result.push_back({source, named ? name(item->name, "name") : "", name(item->units, "units"), half, hill,
                          effect == "activate"});
    }
    return result;
}
}
