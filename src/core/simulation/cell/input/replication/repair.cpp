#include "io/input/model_fields.h"
#include "physicell_api/replication_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/records/index.h"

#include <set>
#include <stdexcept>
#include <string>

namespace PhysiCell::chemistry_input
{
static DNA_Damage_Config damage_config(const auto& node)
{
    DNA_Damage_Config result{
        number(node.initial_lesions, "initial_lesions"), number(node.lesions_per_min, "lesions_per_min"), number(node.repair_per_min, "repair_per_min"),
        number(node.daughter_fraction, "daughter_fraction", 0.5), number(node.synthesis_lesions_per_fmol, "synthesis_lesions_per_fmol"),
        number(node.analog_lesions_per_fmol, "analog_lesions_per_fmol"), number(node.shortage_lesions_per_fmol, "shortage_lesions_per_fmol"),
        read_regulators(node.induction_regulators), read_regulators(node.repair_regulators),
        std::string(node.lesion_class), number(node.lesions_per_collapse, "lesions_per_collapse")};
    if constexpr (requires { node.repair_routes; })
    {
        result.lesion_class = name(node.lesion_class, "lesion_class");
        required(node.daughter_fraction, "daughter_fraction");
        result.cleavage_yield = number(node.lesions_per_cleavage, "lesions_per_cleavage");
        std::set<std::string> routes;
        for (const auto& row : node.repair_routes)
        {
            auto& route = result.routes.emplace_back();
            route.name = name(row->name, "name");
            route.enzyme = name(row->enzyme, "enzyme");
            route.rate = required_rate(row->rate_per_min, "rate_per_min");
            route.turnover = required_rate(row->turnover_per_min, "turnover_per_min");
            route.regulators = read_regulators(row->regulators);
            if (row->phase) route.phase = integer(row->phase, "phase", 0, 255);
            if (!routes.insert(route.name).second)
                throw std::invalid_argument("Repeated repair route " + route.name);
            if (row->has_energy_pool() || row->has_spent_energy_pool() || row->energy_per_lesion)
            {
                route.energy_pool = name(row->energy_pool, "energy_pool");
                route.spent_energy_pool = name(row->spent_energy_pool, "spent_energy_pool");
                route.cost = number(row->energy_per_lesion, "energy_per_lesion");
                if (!route.cost || route.energy_pool == route.spent_energy_pool)
                    throw std::invalid_argument("Repair requires distinct carriers and positive energy cost");
            }
        }
    }
    if (result.collapse_yield && result.lesion_class.empty())
        throw std::invalid_argument("Collapse-linked damage requires a named lesion_class");
    if (result.daughter_fraction > 1 || (!result.induction_regulators.empty() && !result.induction) ||
        (!result.repair_regulators.empty() && !result.repair))
        throw std::invalid_argument("Invalid DNA damage partition or regulated rate");
    return result;
}

DNA_Damage_Config read_damage(const physicell_api::DNADamageT& node) { return damage_config(node); }
DNA_Damage_Config read_damage(const physicell_api::LesionClassT& node) { return damage_config(node); }
}
