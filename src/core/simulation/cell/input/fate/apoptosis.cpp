#include "io/input/model_fields.h"
#include "physicell_api/chemistry_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/records/index.h"

#include <optional>
#include <stdexcept>
#include <string_view>

namespace PhysiCell::chemistry_input
{
Intrinsic_Apoptosis_Config read_apoptosis(const physicell_api::IntrinsicApoptosisT& node)
{
    const auto mode = name(node.mode, "mode");
    const auto counting = node.has_pore_counting() ? std::string_view(node.pore_counting) : "continuous";
    if (counting != "continuous" && counting != "whole" && counting != "stochastic")
        throw std::invalid_argument("pore_counting requires continuous, whole or stochastic");
    Intrinsic_Apoptosis_Config result{
        name(node.pore, "pore"), name(node.mitochondrial_c, "mitochondrial_c"), name(node.cytosolic_c, "cytosolic_c"),
        name(node.apaf, "apaf"), name(node.loaded_apaf, "loaded_apaf"), name(node.pro9, "pro9"), name(node.active9, "active9"),
        name(node.pro3, "pro3"), name(node.active3, "active3"), number(node.mitochondrial_fraction, "mitochondrial_fraction"),
        number(node.cytosolic_fraction, "cytosolic_fraction"), required_rate(node.conductance_um3_per_pore_min, "conductance_um3_per_pore_min"),
        required_rate(node.assembly_per_mM_min, "assembly_per_mM_min"), required_rate(node.activation9_per_mM_min, "activation9_per_mM_min"),
        required_rate(node.activation3_per_mM_min, "activation3_per_mM_min"), integer(node.apaf_subunits, "apaf_subunits", 0, 1U << 24),
        name(node.cleavage_target, "cleavage_target"), integer(node.target_sites, "target_sites", 0, 1U << 24),
        required_rate(node.cleavage_per_mM_min, "cleavage_per_mM_min"), mode == "last_site_cleavage",
        counting == "whole" ? Pore_Counting::whole :
        counting == "stochastic" ? Pore_Counting::stochastic : Pore_Counting::continuous, std::nullopt};
    if (const auto& timer = node.caspase9_timer)
    {
        result.caspase9_timer = Caspase9_Timer_Config{name(timer->released9, "released9"), number(timer->release_per_min, "release_per_min")};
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
