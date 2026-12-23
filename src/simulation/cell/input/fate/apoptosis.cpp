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
Intrinsic_Apoptosis_Config read_apoptosis(Config_Node node)
{
    keys(node, {"pore", "mitochondrial_c", "cytosolic_c", "apaf", "loaded_apaf", "pro9", "active9", "pro3", "active3",
                "mitochondrial_fraction", "cytosolic_fraction", "conductance_um3_per_pore_min",
                "assembly_per_mM_min", "activation9_per_mM_min", "activation3_per_mM_min", "apaf_subunits",
                "cleavage_target", "target_sites", "cleavage_per_mM_min", "mode", "pore_counting", "caspase9_timer"});
    for (const auto key : {"conductance_um3_per_pore_min", "assembly_per_mM_min", "activation9_per_mM_min",
                           "activation3_per_mM_min", "cleavage_per_mM_min"})
        node.require(key);
    const auto mode = name(node, "mode");
    const std::string_view counting = node.get("pore_counting").as_string("continuous");
    if (counting != "continuous" && counting != "whole" && counting != "stochastic")
        throw std::invalid_argument("pore_counting requires continuous, whole or stochastic");
    Intrinsic_Apoptosis_Config result{
        name(node, "pore"), name(node, "mitochondrial_c"), name(node, "cytosolic_c"),
        name(node, "apaf"), name(node, "loaded_apaf"), name(node, "pro9"), name(node, "active9"),
        name(node, "pro3"), name(node, "active3"), number(node, "mitochondrial_fraction"),
        number(node, "cytosolic_fraction"), number(node, "conductance_um3_per_pore_min"),
        number(node, "assembly_per_mM_min"), number(node, "activation9_per_mM_min"),
        number(node, "activation3_per_mM_min"), integer(node, "apaf_subunits", 0, 1U << 24),
        name(node, "cleavage_target"), integer(node, "target_sites", 0, 1U << 24),
        number(node, "cleavage_per_mM_min"), mode == "last_site_cleavage",
        counting == "whole" ? Pore_Counting::whole :
        counting == "stochastic" ? Pore_Counting::stochastic : Pore_Counting::continuous, std::nullopt};
    if (const auto timer = node.get("caspase9_timer"))
    {
        keys(timer, {"released9", "release_per_min"});
        result.caspase9_timer = Caspase9_Timer_Config{name(timer, "released9"), number(timer, "release_per_min")};
        if (!result.caspase9_timer->release_per_min)
            throw std::invalid_argument("Caspase-9 timer requires a positive release rate");
    }
    if ((!result.irreversible && mode != "observe") || !result.mitochondrial_fraction ||
        !result.cytosolic_fraction || result.mitochondrial_fraction + result.cytosolic_fraction > 1 ||
        !result.subunits || result.irreversible != bool(result.sites))
        throw std::invalid_argument("Invalid intrinsic apoptosis compartments, assembly or execution mode");
    return result;
}
}
