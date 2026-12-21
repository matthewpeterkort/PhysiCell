#include "cell_config.h"

#include "cell_model/cell_definitions.h"
#include "cell_model/intracellular_chemistry.h"
#include "config/yaml_config.h"
#include "simulation/cell.h"
#include "simulation/cell/chemistry_parameters.h"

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

Reaction_Regulators read_regulators(Config_Node node)
{
    Reaction_Regulators result;
    for (const auto item : node.items())
    {
        keys(item, {"source", "name", "units", "effect", "half", "hill"});
        const auto source = name(item, "source");
        const bool named = source == "species" || source == "substrate";
        const auto effect = name(item, "effect");
        const auto half = number(item, "half");
        const auto hill = number(item, "hill");
        if ((!named && source != "dna_damage" && source != "replication_stress" && source != "pressure" &&
             source != "stalled_forks" && source != "inherited_loci" && source != "membrane_contacts") ||
            named != bool(item.get("name")) || (effect != "activate" && effect != "inhibit") ||
            half <= 0 || hill <= 0)
            throw std::invalid_argument("Invalid reaction regulator for " + source);
        result.push_back({source, named ? name(item, "name") : "", name(item, "units"), half, hill,
                          effect == "activate"});
    }
    return result;
}

DNA_Damage_Config read_damage(Config_Node node)
{
    keys(node, {"initial_lesions", "lesions_per_min", "repair_per_min", "daughter_fraction",
                "synthesis_lesions_per_fmol", "analog_lesions_per_fmol", "shortage_lesions_per_fmol",
                "induction_regulators", "repair_regulators", "lesion_class", "lesions_per_collapse"});
    DNA_Damage_Config result{
        number(node, "initial_lesions"), number(node, "lesions_per_min"), number(node, "repair_per_min"),
        number(node, "daughter_fraction", 0.5), number(node, "synthesis_lesions_per_fmol"),
        number(node, "analog_lesions_per_fmol"), number(node, "shortage_lesions_per_fmol"),
        read_regulators(node.get("induction_regulators")), read_regulators(node.get("repair_regulators")),
        std::string(node.get("lesion_class").as_string()), number(node, "lesions_per_collapse")};
    if (result.collapse_yield && result.lesion_class.empty())
        throw std::invalid_argument("Collapse-linked damage requires a named lesion_class");
    if (result.daughter_fraction > 1 || (!result.induction_regulators.empty() && !result.induction) ||
        (!result.repair_regulators.empty() && !result.repair))
        throw std::invalid_argument("Invalid DNA damage partition or regulated rate");
    return result;
}

Molecular_Checkpoint_Config read_checkpoint(Config_Node node)
{
    keys(node, {"phase", "next_phase", "activity", "pause_mM", "resume_mM", "commit_mM", "mode"});
    const auto mode = name(node, "mode");
    node.require("phase");
    node.require("next_phase");
    node.require("pause_mM");
    Molecular_Checkpoint_Config result{
        integer(node, "phase", 0, 255), integer(node, "next_phase", 0, 255), name(node, "activity"),
        number(node, "pause_mM"), number(node, "resume_mM"), number(node, "commit_mM"), mode == "molecular"};
    if ((!result.molecular && mode != "gated_clock") || result.phase == result.next_phase ||
        !(BioFVM::real(result.pause) < BioFVM::real(result.resume) && result.resume <= result.commit))
        throw std::invalid_argument("Invalid molecular checkpoint mode, phase or activity thresholds");
    return result;
}

Replication_Forks_Config read_forks(Config_Node node)
{
    keys(node, {"entry_phase", "licensed_origins", "initial_fired_origins", "licensing_kinase", "early_kinase",
                "late_kinase", "template_bp", "nucleotides_per_bp", "speed_bp_per_min",
                "phosphorylation_per_mM_min", "dephosphorylation_per_min", "initial_phosphorylated",
                "early_firing_per_mM_min", "late_firing_per_mM_min", "stall_per_min", "stall_per_analog",
                "restart_per_min", "collapse_per_min", "bp_per_collapse", "gap_fill_bp_per_min", "daughter_fraction"});
    node.require("entry_phase");
    node.require("stall_per_min");
    node.require("restart_per_min");
    Replication_Forks_Config result{
        integer(node, "entry_phase", 0, 255), integer(node, "licensed_origins", 0, 1U << 24),
        integer(node, "initial_fired_origins", 0, 1U << 24),
        std::string(node.get("licensing_kinase").as_string()), std::string(node.get("early_kinase").as_string()),
        std::string(node.get("late_kinase").as_string()),
        number(node, "template_bp"), number(node, "nucleotides_per_bp"), number(node, "speed_bp_per_min"),
        number(node, "phosphorylation_per_mM_min"), number(node, "dephosphorylation_per_min"),
        number(node, "initial_phosphorylated"), number(node, "early_firing_per_mM_min"),
        number(node, "late_firing_per_mM_min"), number(node, "stall_per_min"), number(node, "stall_per_analog"),
        number(node, "restart_per_min"), number(node, "collapse_per_min"), number(node, "bp_per_collapse"),
        number(node, "gap_fill_bp_per_min"), number(node, "daughter_fraction", 0.5)};
    if (!result.licensed_origins || result.initial_fired > result.licensed_origins || !result.template_bp ||
        !result.nucleotides_per_bp || result.nucleotides_per_bp > 2 || !result.speed ||
        !std::isnormal(BioFVM::real(result.nucleotides_per_bp / BioFVM::molecules_per_fmol)) ||
        result.initial_phosphorylated > 1 || result.stall_per_analog > 1 || result.daughter_fraction > 1)
        throw std::invalid_argument("Invalid replication fork count, speed, template or fraction");
    if ((!result.early_rate && !result.late_rate) || (result.early_kinase.empty() == bool(result.early_rate)) ||
        result.early_kinase.empty() != result.licensing_kinase.empty() ||
        (result.late_kinase.empty() == bool(result.late_rate)) ||
        (result.early_rate && (!node.get("phosphorylation_per_mM_min") || !node.get("dephosphorylation_per_min") ||
                               !node.get("initial_phosphorylated"))) ||
        (!result.early_rate && (result.phosphorylate || result.dephosphorylate || result.initial_phosphorylated)))
        throw std::invalid_argument("Specify the kinase pools and kinetics of each origin firing route");
    if ((result.collapse && (!result.bp_per_collapse || !node.get("gap_fill_bp_per_min") ||
                             !node.get("daughter_fraction"))) ||
        (!result.collapse && (result.bp_per_collapse || result.fill_speed || result.daughter_fraction != 0.5)))
        throw std::invalid_argument("Fork collapse requires an explicit tract length, gap filling and partition");
    return result;
}

Intrinsic_Apoptosis_Config read_apoptosis(Config_Node node)
{
    keys(node, {"pore", "mitochondrial_c", "cytosolic_c", "apaf", "loaded_apaf", "pro9", "active9", "pro3", "active3",
                "mitochondrial_fraction", "cytosolic_fraction", "conductance_um3_per_pore_min",
                "assembly_per_mM_min", "activation9_per_mM_min", "activation3_per_mM_min", "apaf_subunits",
                "cleavage_target", "target_sites", "cleavage_per_mM_min", "mode"});
    for (const auto key : {"conductance_um3_per_pore_min", "assembly_per_mM_min", "activation9_per_mM_min",
                           "activation3_per_mM_min", "cleavage_per_mM_min"})
        node.require(key);
    const auto mode = name(node, "mode");
    Intrinsic_Apoptosis_Config result{
        name(node, "pore"), name(node, "mitochondrial_c"), name(node, "cytosolic_c"),
        name(node, "apaf"), name(node, "loaded_apaf"), name(node, "pro9"), name(node, "active9"),
        name(node, "pro3"), name(node, "active3"), number(node, "mitochondrial_fraction"),
        number(node, "cytosolic_fraction"), number(node, "conductance_um3_per_pore_min"),
        number(node, "assembly_per_mM_min"), number(node, "activation9_per_mM_min"),
        number(node, "activation3_per_mM_min"), integer(node, "apaf_subunits", 0, 1U << 24),
        name(node, "cleavage_target"), integer(node, "target_sites", 0, 1U << 24),
        number(node, "cleavage_per_mM_min"), mode == "last_site_cleavage"};
    if ((!result.irreversible && mode != "observe") || !result.mitochondrial_fraction ||
        !result.cytosolic_fraction || result.mitochondrial_fraction + result.cytosolic_fraction > 1 ||
        !result.subunits || result.irreversible != bool(result.sites))
        throw std::invalid_argument("Invalid intrinsic apoptosis compartments, assembly or execution mode");
    return result;
}

Replication_Config read_replication(Config_Node node)
{
    keys(node, {"phase", "exit_phase", "nucleotide", "analog", "target_fmol",
                "rate_fmol_per_min", "analog_weight", "stress_per_fmol", "shortage_stress_per_fmol",
                "repair_per_min", "arrest_threshold", "recovery_threshold", "death_rate_per_stress",
                "initial_progress", "initial_stress", "forks"});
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
    if (const auto forks = node.get("forks"))
    {
        result.forks = read_forks(forks);
        const auto& f = *result.forks;
        if (node.get("target_fmol") || node.get("rate_fmol_per_min") || f.entry_phase == result.phase ||
            (result.analog.empty() && f.stall_per_analog) || (result.initial_progress && !f.initial_fired))
            throw std::invalid_argument("Fork-based replication derives its own target and speed and requires compatible phases and pools");
        result.target = f.template_bp * f.nucleotides_per_bp / BioFVM::molecules_per_fmol;
    }
    if (!std::isnormal(BioFVM::real(result.target)) || (!result.forks && result.rate <= 0) || result.initial_progress > 1 ||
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
    keys(node, {"species", "reactions", "substeps", "replication", "record_fluxes",
                "dna_damage", "molecular_checkpoint", "intrinsic_apoptosis"});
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
                    "reactants", "products", "external", "phase", "cycle_state", "regulators", "catalyst"});
        Intracellular_Reaction reaction;
        reaction.name = name(item, "name");
        reaction.law = item.get("law").as_string("constant");
        reaction.driver = item.get("driver").as_string();
        reaction.inhibitor = item.get("inhibitor").as_string();
        reaction.catalyst = item.get("catalyst").as_string();
        reaction.rate = number(item, "rate");
        reaction.half = number(item, "half_mM");
        reaction.inhibition_half = number(item, "inhibition_half_mM");
        reaction.reactants = terms(item.get("reactants"));
        reaction.products = terms(item.get("products"));
        reaction.external = item.get("external").as_bool();
        reaction.regulators = read_regulators(item.get("regulators"));
        if (item.get("phase"))
            reaction.phase = integer(item, "phase", 0, 255);
        if (item.get("cycle_state"))
        {
            const auto state = name(item, "cycle_state");
            if (state != "cycling" && state != "quiescent")
                throw std::invalid_argument("Expected cycling or quiescent in " + reaction.name);
            reaction.quiescent = state == "quiescent";
        }
        const bool binding = reaction.law == "mass_action";
        const bool enzyme = reaction.law == "enzyme";
        const auto contains = [](const auto& terms, const auto& key) {
            return std::any_of(terms.begin(), terms.end(), [&](const auto& term) { return term.first == key; });
        };
        if (enzyme == reaction.catalyst.empty() ||
            (enzyme && (!item.get("rate") || !contains(reaction.reactants, reaction.driver) ||
                        contains(reaction.reactants, reaction.catalyst) || contains(reaction.products, reaction.catalyst))))
            throw std::invalid_argument("Enzyme kinetics require an explicit turnover, catalyst and consumed driver in " + reaction.name);
        if (binding && (item.get("driver") || item.get("half_mM") || !item.get("rate") ||
                        reaction.reactants.size() != 2 || reaction.reactants[0].second != 1 ||
                        reaction.reactants[1].second != 1))
            throw std::invalid_argument("Mass action requires two unit reactants in " + reaction.name);
        if (!reaction_names.insert(reaction.name).second ||
            (reaction.reactants.empty() && reaction.products.empty()) ||
            ((reaction.reactants.empty() || reaction.products.empty()) && !reaction.external) ||
            (reaction.law != "constant" && reaction.law != "first_order" && reaction.law != "saturation" && !binding && !enzyme) ||
            ((reaction.law == "constant" || binding) != reaction.driver.empty()) ||
            ((reaction.law == "saturation" || enzyme) != (reaction.half > 0)) ||
            (reaction.inhibitor.empty() == (reaction.inhibition_half > 0)))
            throw std::invalid_argument("Invalid intracellular reaction " + reaction.name);
        model->reactions.push_back(std::move(reaction));
    }
    if (const auto replication = node.get("replication"))
        model->replication = read_replication(replication);
    if (const auto damage = node.get("dna_damage"))
        model->dna_damage = read_damage(damage);
    if (const auto checkpoint = node.get("molecular_checkpoint"))
        model->molecular_checkpoint = read_checkpoint(checkpoint);
    if (const auto apoptosis = node.get("intrinsic_apoptosis"))
        model->apoptosis = read_apoptosis(apoptosis);
    if (model->species.empty())
    {
        if (!model->reactions.empty() || model->replication || model->dna_damage || model->molecular_checkpoint || model->apoptosis)
            throw std::invalid_argument("Intracellular chemistry requires species");
        cell.phenotype.intracellular_chemistry.reset();
    }
    else
        cell.phenotype.intracellular_chemistry = std::move(model);
}
}
