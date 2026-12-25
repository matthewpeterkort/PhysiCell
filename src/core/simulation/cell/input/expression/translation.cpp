#include "simulation/primitives/quantities/molecules.h"
#include "physicell_api/expression_generated.h"
#include "simulation/intracellular/input/read.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace PhysiCell::chemistry_input
{
static Protein_Production_Config::Translation_Activity read_activity(Config_Node node, const std::string& protein)
{
    node.check_keys(physicell_api::TranslationActivity::Traits::field_names, "translation activity");
    Protein_Production_Config::Translation_Activity activity{
        number(node, "on_rate_per_min"), number(node, "off_rate_per_min"),
        name(node, "initial"), name(node, "daughter")};
    if (!activity.on_rate_per_min || !activity.off_rate_per_min ||
        (activity.initial != "on" && activity.initial != "off" && activity.initial != "stationary") ||
        (activity.daughter != "inherit" && activity.daughter != "stationary"))
        throw std::invalid_argument("Invalid translation_activity settings for " + protein);
    return activity;
}

Protein_Synthesis_Config read_protein_synthesis(Config_Node node)
{
    node.check_keys(physicell_api::ProteinSynthesis::Traits::field_names, "protein synthesis");
    Protein_Synthesis_Config result;
    result.size_basis = node.get("size_basis").as_string("total");
    if (result.size_basis != "total" && result.size_basis != "solid")
        throw std::invalid_argument("protein_synthesis.size_basis must be total or solid");
    for (const auto item : node.require("proteins").items())
    {
        item.check_keys(physicell_api::ProteinProduction::Traits::field_names, "protein production");
        Protein_Production_Config protein;
        protein.name = name(item, "name");
        item.require("synthesis_fmol_per_min");
        item.require("residues_per_protein");
        item.require("energy_per_protein");
        protein.synthesis_fmol_per_min = number(item, "synthesis_fmol_per_min");
        protein.residues_per_protein = integer(item, "residues_per_protein", 0,
                                                std::numeric_limits<unsigned int>::max() - 1);
        protein.energy_per_protein = number(item, "energy_per_protein");
        protein.priority = integer(item, "priority", 0, std::numeric_limits<unsigned int>::max());
        protein.regulators = read_regulators(item.get("regulators"));
        if (item.get("phase"))
            protein.phase = integer(item, "phase", 0, 255);
        if (item.get("generation"))
            protein.generation = integer(item, "generation", 0, 1U << 24);
        if (item.get("half_life_min"))
            protein.half_life_min = number(item, "half_life_min");
        if (item.get("recycling_fraction"))
            protein.recycling_fraction = number(item, "recycling_fraction");
        if (item.get("immature_pool"))
            protein.immature_pool = name(item, "immature_pool");
        if (item.get("maturation_per_min"))
            protein.maturation_per_min = number(item, "maturation_per_min");
        protein.turnover_regulators = read_regulators(item.get("turnover_regulators"));
        if (const auto activity = item.get("translation_activity"))
            protein.translation_activity = read_activity(activity, protein.name);
        for (const auto reaction : item.get("degradation_reactions").items())
        {
            const std::string value = reaction.as_string();
            if (value.empty())
                throw std::invalid_argument("Empty degradation reaction name for protein " + protein.name);
            protein.degradation_reactions.push_back(value);
        }
        if (const auto counting = item.get("counting"))
        {
            counting.check_keys(physicell_api::CountedProtein::Traits::field_names, "counted protein");
            counting.require("initial_molecules");
            protein.initial_molecules = integer(counting, "initial_molecules", 0,
                                                 BioFVM::primitives::maximum_counted_molecules);
        }
        if (!protein.residues_per_protein || !(protein.energy_per_protein > 0) ||
            protein.half_life_min == 0 ||
            protein.immature_pool.has_value() != protein.maturation_per_min.has_value() ||
            (protein.immature_pool && *protein.immature_pool == protein.name) ||
            (!protein.turnover_regulators.empty() && !protein.half_life_min) ||
            ((protein.half_life_min || !protein.degradation_reactions.empty()) && !protein.recycling_fraction) ||
            (protein.recycling_fraction && !protein.half_life_min && protein.degradation_reactions.empty()) ||
            (protein.initial_molecules && (protein.immature_pool || !protein.degradation_reactions.empty())) ||
            (protein.recycling_fraction && *protein.recycling_fraction > 1))
            throw std::invalid_argument("Invalid protein synthesis, counted pool, maturation or turnover settings for " + protein.name);
        result.proteins.push_back(std::move(protein));
    }
    if (result.proteins.empty())
    {
        if (!node.get("expression_capacities").items().empty())
            throw std::invalid_argument("expression_capacities requires at least one protein target");
        return result;
    }
    std::set<std::string> protein_names;
    for (const auto& protein : result.proteins)
        if (!protein_names.insert(protein.name).second)
            throw std::invalid_argument("Duplicate protein synthesis target " + protein.name);
    std::set<std::string> grouped_targets, group_names;
    for (const auto group : node.get("expression_capacities").items())
    {
        group.check_keys(physicell_api::ExpressionCapacity::Traits::field_names, "expression capacity");
        Expression_Capacity_Config capacity;
        capacity.name = name(group, "name");
        group.require("log_sigma");
        capacity.log_sigma = number(group, "log_sigma");
        const auto rho = group.require("rho").as_double();
        if (!std::isfinite(rho) || rho < -1 || rho > 1 || !group_names.insert(capacity.name).second)
            throw std::invalid_argument("Invalid or duplicate expression capacity group " + capacity.name);
        capacity.rho = rho;
        for (const auto target : group.require("targets").items())
        {
            const std::string target_name = target.as_string();
            if (target_name.empty() || !protein_names.contains(target_name) ||
                !grouped_targets.insert(target_name).second)
                throw std::invalid_argument("Expression capacity target must name one ungrouped synthesis target: " +
                                            target_name);
            capacity.targets.push_back(target_name);
        }
        if (capacity.targets.empty())
            throw std::invalid_argument("Expression capacity group must contain at least one target");
        result.expression_capacities.push_back(std::move(capacity));
    }
    node.require("reference_volume_um3");
    node.require("capacity_fmol_residues_per_min");
    result.reference_volume_um3 = number(node, "reference_volume_um3");
    result.capacity_fmol_residues_per_min = number(node, "capacity_fmol_residues_per_min");
    result.amino_acid_pool = name(node, "amino_acid_pool");
    result.energy_pool = name(node, "energy_pool");
    result.spent_energy_pool = name(node, "spent_energy_pool");
    result.capacity_regulators = read_regulators(node.get("capacity_regulators"), true);
    if (!(result.reference_volume_um3 > 0) || result.energy_pool == result.spent_energy_pool)
        throw std::invalid_argument("Protein synthesis requires positive reference volume and distinct energy pools");
    if (const auto growth = node.get("solid_growth"))
    {
        growth.check_keys(physicell_api::SolidGrowth::Traits::field_names, "solid growth");
        Solid_Growth_Config solid;
        for (const auto protein : growth.require("proteins").items())
        {
            const std::string value = protein.as_string();
            if (value.empty() || std::find(solid.proteins.begin(), solid.proteins.end(), value) != solid.proteins.end())
                throw std::invalid_argument("solid_growth.proteins must contain distinct protein names");
            solid.proteins.push_back(value);
        }
        solid.solid_um3_per_fmol_residue = number(growth, "solid_um3_per_fmol_residue");
        growth.require("nuclear_fraction");
        solid.nuclear_fraction = number(growth, "nuclear_fraction");
        if (solid.proteins.empty() || !(solid.solid_um3_per_fmol_residue > 0) || solid.nuclear_fraction > 1)
            throw std::invalid_argument("Invalid protein_synthesis.solid_growth settings");
        result.solid_growth = std::move(solid);
    }
    return result;
}
}
