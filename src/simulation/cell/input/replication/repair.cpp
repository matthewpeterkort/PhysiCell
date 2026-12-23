#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/device/index.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

namespace PhysiCell::chemistry_input
{
DNA_Damage_Config read_damage(Config_Node node, bool named)
{
    keys(node, {"initial_lesions", "lesions_per_min", "repair_per_min", "daughter_fraction",
                "synthesis_lesions_per_fmol", "analog_lesions_per_fmol", "shortage_lesions_per_fmol",
                "induction_regulators", "repair_regulators", "lesion_class", "lesions_per_collapse",
                "lesions_per_cleavage", "repair_routes"});
    DNA_Damage_Config result{
        number(node, "initial_lesions"), number(node, "lesions_per_min"), number(node, "repair_per_min"),
        number(node, "daughter_fraction", 0.5), number(node, "synthesis_lesions_per_fmol"),
        number(node, "analog_lesions_per_fmol"), number(node, "shortage_lesions_per_fmol"),
        read_regulators(node.get("induction_regulators")), read_regulators(node.get("repair_regulators")),
        std::string(node.get("lesion_class").as_string()), number(node, "lesions_per_collapse")};
    if (!named && (node.get("repair_routes") || node.get("lesions_per_cleavage")))
        throw std::invalid_argument("Use lesion_classes for repair routes or cleavage");
    if (named)
    {
        result.lesion_class = name(node, "lesion_class");
        node.require("daughter_fraction");
        result.cleavage_yield = number(node, "lesions_per_cleavage");
        std::set<std::string> routes;
        for (auto row : node.get("repair_routes").items())
        {
            keys(row, {"name", "enzyme", "rate_per_min", "turnover_per_min", "phase", "regulators",
                       "energy_pool", "spent_energy_pool", "energy_per_lesion"});
            auto& route = result.routes.emplace_back();
            route.name = name(row, "name");
            route.enzyme = name(row, "enzyme");
            row.require("rate_per_min");
            row.require("turnover_per_min");
            route.rate = number(row, "rate_per_min");
            route.turnover = number(row, "turnover_per_min");
            route.regulators = read_regulators(row.get("regulators"));
            if (row.get("phase")) route.phase = integer(row, "phase", 0, 255);
            if (!routes.insert(route.name).second)
                throw std::invalid_argument("Repeated repair route " + route.name);
            if (row.get("energy_pool") || row.get("spent_energy_pool") || row.get("energy_per_lesion"))
            {
                route.energy_pool = name(row, "energy_pool");
                route.spent_energy_pool = name(row, "spent_energy_pool");
                route.cost = number(row, "energy_per_lesion");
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
}
