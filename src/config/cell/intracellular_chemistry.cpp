#include "cell_config.h"

#include "cell_model/cell_definitions.h"
#include "cell_model/intracellular_chemistry.h"
#include "config/yaml_config.h"
#include "simulation/cell.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <set>
#include <stdexcept>
#include <string_view>

namespace PhysiCell
{
namespace
{
void keys(Config_Node node, std::initializer_list<std::string_view> allowed)
{
    for (const auto& [key, value] : node.members())
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
            throw std::invalid_argument("Unknown intracellular chemistry key: " + key);
}

double number(Config_Node node, const char* key, double default_value = 0)
{
    const auto x = node.get(key).as_double(default_value);
    if (!std::isfinite(x) || x < 0 || x > BioFVM::largest_real ||
        (x && !std::isnormal(static_cast<BioFVM::real>(x))))
        throw std::invalid_argument(std::string("Invalid intracellular chemistry value for ") + key);
    return x;
}

unsigned int integer(Config_Node node, const char* key, unsigned int fallback, unsigned int maximum)
{
    const auto x = number(node, key, fallback);
    if (x > maximum || std::floor(x) != x)
        throw std::invalid_argument(std::string("Invalid intracellular chemistry integer for ") + key);
    return static_cast<unsigned int>(x);
}

std::string name(Config_Node node, const char* key)
{
    const std::string_view value = node.require(key).as_string();
    if (value.empty())
        throw std::invalid_argument(std::string("Missing intracellular chemistry name for ") + key);
    return std::string(value);
}

Chemical_Terms terms(Config_Node node)
{
    Chemical_Terms result;
    for (const auto& [key, item] : node.members())
    {
        const auto coefficient = item.as_double();
        if (key.empty() || !std::isfinite(coefficient) || coefficient <= 0 ||
            coefficient > BioFVM::largest_real || !std::isnormal(static_cast<BioFVM::real>(coefficient)))
            throw std::invalid_argument("Invalid intracellular stoichiometry or inventory weight");
        result.emplace_back(key, coefficient);
    }
    return result;
}

Replication_Config read_replication(Config_Node node)
{
    keys(node, {"phase", "exit_phase", "nucleotide", "analog", "target_fmol",
                "rate_fmol_per_min", "analog_weight", "stress_per_fmol", "shortage_stress_per_fmol",
                "repair_per_min", "arrest_threshold", "recovery_threshold", "death_rate_per_stress",
                "initial_progress", "initial_stress"});
    Replication_Config result;
    result.phase = integer(node, "phase", 0, 255);
    result.exit_phase = integer(node, "exit_phase", 0, 255);
    result.nucleotide = name(node, "nucleotide");
    result.analog = node.get("analog").as_string();
    result.target = number(node, "target_fmol");
    result.rate = number(node, "rate_fmol_per_min");
    result.analog_weight = number(node, "analog_weight", result.analog.empty() ? 0 : 1);
    result.stress_per_fmol = number(node, "stress_per_fmol");
    result.shortage_stress_per_fmol = number(node, "shortage_stress_per_fmol");
    result.repair_rate = number(node, "repair_per_min");
    result.arrest_threshold = number(node, "arrest_threshold");
    result.recovery_threshold = number(node, "recovery_threshold", result.arrest_threshold);
    result.death_rate_per_stress = number(node, "death_rate_per_stress");
    result.initial_progress = number(node, "initial_progress");
    result.initial_stress = number(node, "initial_stress");
    if (result.target <= 0 || result.rate <= 0 || result.initial_progress > 1 ||
        result.recovery_threshold > result.arrest_threshold || result.nucleotide == result.analog ||
        (result.analog.empty() && result.analog_weight > 0))
        throw std::invalid_argument("Invalid replication capacity, competing species, or checkpoint thresholds");
    return result;
}
}

void configure_intracellular_chemistry(Cell_Definition& cell, Config_Node node)
{
    if (!node)
        return;
    keys(node, {"species", "reactions", "substeps", "replication", "record_fluxes"});
    auto model = std::make_shared<Intracellular_Chemistry>();
    model->record_fluxes = node.get("record_fluxes").as_bool();
    model->substeps = integer(node, "substeps", 1, 1024);
    if (!model->substeps)
        throw std::invalid_argument("Intracellular chemistry substeps must be positive");
    std::set<std::string> species_names, reaction_names;
    for (const auto item : node.get("species").items())
    {
        keys(item, {"name", "substrate", "initial_fmol", "inventory"});
        Intracellular_Species species{name(item, "name"), std::string(item.get("substrate").as_string()),
                                      number(item, "initial_fmol"), terms(item.get("inventory"))};
        if (!species_names.insert(species.name).second || (!species.substrate.empty() && item.get("initial_fmol")))
            throw std::invalid_argument("Duplicate intracellular species or initial amount specified on membrane alias");
        model->species.push_back(std::move(species));
    }
    for (const auto item : node.get("reactions").items())
    {
        keys(item, {"name", "law", "driver", "rate", "half_mM", "inhibitor", "inhibition_half_mM",
                    "reactants", "products", "external"});
        Intracellular_Reaction reaction;
        reaction.name = name(item, "name");
        reaction.law = item.get("law").as_string("constant");
        reaction.driver = item.get("driver").as_string();
        reaction.inhibitor = item.get("inhibitor").as_string();
        reaction.rate = number(item, "rate");
        reaction.half = number(item, "half_mM");
        reaction.inhibition_half = number(item, "inhibition_half_mM");
        reaction.reactants = terms(item.get("reactants"));
        reaction.products = terms(item.get("products"));
        reaction.external = item.get("external").as_bool();
        if (!reaction_names.insert(reaction.name).second ||
            (reaction.reactants.empty() && reaction.products.empty()) ||
            ((reaction.reactants.empty() || reaction.products.empty()) && !reaction.external) ||
            (reaction.law != "constant" && reaction.law != "first_order" && reaction.law != "saturation") ||
            ((reaction.law == "constant") != reaction.driver.empty()) ||
            ((reaction.law == "saturation") != (reaction.half > 0)) ||
            (reaction.inhibitor.empty() == (reaction.inhibition_half > 0)))
            throw std::invalid_argument("Invalid intracellular reaction " + reaction.name);
        model->reactions.push_back(std::move(reaction));
    }
    if (const auto replication = node.get("replication"))
        model->replication = read_replication(replication);
    if (model->species.empty())
    {
        if (!model->reactions.empty() || model->replication)
            throw std::invalid_argument("Intracellular chemistry requires species");
        cell.phenotype.intracellular_chemistry.reset();
    }
    else
        cell.phenotype.intracellular_chemistry = std::move(model);
}
}
