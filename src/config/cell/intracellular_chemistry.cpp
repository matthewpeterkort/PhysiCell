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
#include <limits>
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

Reaction_Regulators read_regulators(Config_Node node, bool capacity = false)
{
    Reaction_Regulators result;
    for (const auto item : node.items())
    {
        keys(item, {"source", "name", "units", "effect", "half", "hill"});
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

DNA_Damage_Config read_damage(Config_Node node, bool named = false)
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

double required_rate(Config_Node node, const char* key)
{
    node.require(key);
    return number(node, key);
}

Mitotic_Progression_Config read_mitosis(Config_Node item)
{
    keys(item, {"phase", "reference_units", "attachment_per_min", "detachment_per_min",
                "merotelic_probability", "correction_per_min", "nondisjunction_probability",
                "daughter_gain_probability", "cytokinesis_failure_probability", "slippage",
                "attachment_regulators", "merotely_regulators", "correction_regulators", "failure_regulators"});
    Mitotic_Progression_Config result;
    item.require("phase");
    result.phase = integer(item, "phase", 0, 255);
    result.reference_units = integer(item, "reference_units", 0, 1U << 23);
    if (!result.reference_units)
        throw std::invalid_argument("Mitosis requires a positive reference_units count");
    const auto probability = [&](const char* key) {
        const auto value = required_rate(item, key);
        if (value > 1) throw std::invalid_argument(std::string("Invalid mitotic probability ") + key);
        return value;
    };
    result.attachment_per_min = required_rate(item, "attachment_per_min");
    result.detachment_per_min = required_rate(item, "detachment_per_min");
    result.merotelic_probability = probability("merotelic_probability");
    result.correction_per_min = required_rate(item, "correction_per_min");
    result.nondisjunction_probability = probability("nondisjunction_probability");
    result.daughter_gain_probability = probability("daughter_gain_probability");
    result.cytokinesis_failure_probability = probability("cytokinesis_failure_probability");
    result.attachment_regulators = read_regulators(item.get("attachment_regulators"));
    result.merotely_regulators = read_regulators(item.get("merotely_regulators"));
    result.correction_regulators = read_regulators(item.get("correction_regulators"));
    result.failure_regulators = read_regulators(item.get("failure_regulators"));
    if (const auto slip = item.get("slippage"))
    {
        keys(slip, {"cyclin", "below_mM"});
        result.cyclin = name(slip, "cyclin");
        result.slip_below_mM = required_rate(slip, "below_mM");
        if (result.slip_below_mM == 0)
            throw std::invalid_argument("Slippage needs a positive cyclin threshold");
    }
    return result;
}

void read_response(Config_Node node, Replication_Forks_Config& result)
{
    if (auto route = node.get("polymerase"))
    {
        keys(route, {"enzyme", "nucleotide_km_mM", "analog_km_mM", "nucleotide_kcat_per_min", "analog_kcat_per_min"});
        result.polymerase = Fork_Polymerase_Config{
            name(route, "enzyme"), required_rate(route, "nucleotide_km_mM"), required_rate(route, "analog_km_mM"),
            required_rate(route, "nucleotide_kcat_per_min"), required_rate(route, "analog_kcat_per_min")};
        const auto& p = *result.polymerase;
        if (!p.nucleotide_km_mM || !p.analog_km_mM || !p.nucleotide_kcat_per_min)
            throw std::invalid_argument("Fork polymerase requires positive Km values and nucleotide turnover");
    }
    if (auto route = node.get("tolerance"))
    {
        keys(route, {"polymerase", "bound_polymerase", "recruitment_per_mM_min", "release_per_min", "tract_bp", "speed_bp_per_min", "regulators", "extension_regulators", "handoff_per_mM_min"});
        auto& c = result.tolerance.emplace();
        c.polymerase = name(route, "polymerase");
        c.bound_polymerase = name(route, "bound_polymerase");
        c.recruitment_per_mM_min = required_rate(route, "recruitment_per_mM_min");
        c.release_per_min = required_rate(route, "release_per_min");
        c.tract_bp = required_rate(route, "tract_bp");
        c.speed_bp_per_min = required_rate(route, "speed_bp_per_min");
        c.regulators = read_regulators(route.get("regulators"));
        c.extension_regulators = read_regulators(route.get("extension_regulators"));
        if (route.get("handoff_per_mM_min"))
        {
            if (!result.polymerase) throw std::invalid_argument("Handoff requires a replicative polymerase");
            c.handoff_per_mM_min = number(route, "handoff_per_mM_min");
        }
        if (!c.tract_bp) throw std::invalid_argument("Bypass requires a positive tract");
    }
    if (auto route = node.get("repriming"))
    {
        keys(route, {"primase", "fill_enzyme", "recruitment_per_mM_min", "gap_bp", "fill_bp_per_min", "exit_policy", "regulators"});
        auto& c = result.repriming.emplace();
        c.primase = name(route, "primase");
        c.fill_enzyme = name(route, "fill_enzyme");
        c.recruitment_per_mM_min = required_rate(route, "recruitment_per_mM_min");
        c.gap_bp = required_rate(route, "gap_bp");
        c.fill_bp_per_min = required_rate(route, "fill_bp_per_min");
        c.regulators = read_regulators(route.get("regulators"));
        c.exit_policy = name(route, "exit_policy");
        if (!c.gap_bp || (c.exit_policy != "block" && c.exit_policy != "carry"))
            throw std::invalid_argument("Specify a positive gap and block or carry");
    }
    if (auto route = node.get("termination"))
    {
        keys(route, {"extension_nt", "extension_per_min"});
        route.require("extension_nt");
        result.termination = Fork_Termination_Config{
            integer(route, "extension_nt", 0, 1), required_rate(route, "extension_per_min")};
        if (!result.termination->extension_nt && result.termination->extension_per_min)
            throw std::invalid_argument("Immediate termination cannot extend");
    }
    if (auto route = node.get("cleavage"))
    {
        keys(route, {"nuclease", "rate_per_mM_min", "turnover_per_min", "regulators"});
        if (!node.get("remodeling")) throw std::invalid_argument("Cleavage requires remodeled forks");
        result.cleavage = Fork_Cleavage_Config{name(route, "nuclease"), required_rate(route, "rate_per_mM_min"),
            required_rate(route, "turnover_per_min"), read_regulators(route.get("regulators"))};
    }
    if (auto route = node.get("remodeling"))
    {
        keys(route, {"remodeler", "restorer", "protector", "bound_protector", "nuclease", "energy_pool", "spent_energy_pool", "reversal_per_mM_min", "restore_per_mM_min", "binding_per_mM_min", "release_per_min", "collapse_per_min", "degradation_bp_per_min", "accessible_bp", "atp_per_reversal", "atp_per_restoration", "nuclease_turnover_per_min", "obstruction", "products", "regulators"});
        auto& c = result.remodeling.emplace();
        c.remodeler = name(route, "remodeler");
        c.restorer = name(route, "restorer");
        c.protector = name(route, "protector");
        c.bound_protector = name(route, "bound_protector");
        c.nuclease = name(route, "nuclease");
        c.energy_pool = name(route, "energy_pool");
        c.spent_energy_pool = name(route, "spent_energy_pool");
        c.reversal_per_mM_min = required_rate(route, "reversal_per_mM_min");
        c.restore_per_mM_min = required_rate(route, "restore_per_mM_min");
        c.binding_per_mM_min = required_rate(route, "binding_per_mM_min");
        c.release_per_min = required_rate(route, "release_per_min");
        c.collapse_per_min = required_rate(route, "collapse_per_min");
        c.degradation_bp_per_min = required_rate(route, "degradation_bp_per_min");
        c.accessible_bp = required_rate(route, "accessible_bp");
        c.atp_per_reversal = required_rate(route, "atp_per_reversal");
        c.atp_per_restoration = required_rate(route, "atp_per_restoration");
        c.nuclease_turnover_per_min = required_rate(route, "nuclease_turnover_per_min");
        c.regulators = read_regulators(route.get("regulators"));
        c.obstruction = name(route, "obstruction");
        if (!c.accessible_bp || (c.obstruction != "analog" && c.obstruction != "shortage" && c.obstruction != "basal"))
            throw std::invalid_argument("Specify accessible length and a supported stall class");
        for (const auto& [key, value] : route.require("products").members())
            c.products.emplace_back(key, value.as_string());
    }
    if ((result.termination || result.tolerance || result.repriming || result.remodeling) && !result.recovery)
        throw std::invalid_argument("Fork response requires recovery");
    if (!result.stall_per_analog && (result.termination || result.tolerance || result.repriming ||
        (result.remodeling && result.remodeling->obstruction == "analog")))
        throw std::invalid_argument("Analog response requires analog stalls");
}

Replication_Forks_Config read_forks(Config_Node node)
{
    keys(node, {"entry_phase", "licensed_origins", "initial_fired_origins", "licensing_kinase", "early_kinase",
                "late_kinase", "template_bp", "nucleotides_per_bp", "speed_bp_per_min",
                "phosphorylation_per_mM_min", "dephosphorylation_per_min", "initial_phosphorylated",
                "early_firing_per_mM_min", "late_firing_per_mM_min", "stall_per_min", "stall_per_analog",
                "restart_per_min", "collapse_per_min", "bp_per_collapse", "gap_fill_bp_per_min", "daughter_fraction",
                "origin_licensing", "firing_regulators", "max_concurrent_forks", "additional_nucleotides_per_bp",
                "restart_regulators", "collapse_regulators", "recovery", "dormant_origins", "label_at_min",
                "tolerance", "repriming", "remodeling", "cleavage", "termination", "polymerase"});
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
        number(node, "gap_fill_bp_per_min"), number(node, "daughter_fraction", 0.5),
        std::nullopt, read_regulators(node.get("firing_regulators")), integer(node, "max_concurrent_forks", 0, 1U << 24),
        terms(node.get("additional_nucleotides_per_bp")),
        read_regulators(node.get("restart_regulators")), read_regulators(node.get("collapse_regulators")), std::nullopt, std::nullopt, std::nullopt};
    if (node.get("label_at_min")) result.label_at_min = number(node, "label_at_min");
    if (const auto dormant = node.get("dormant_origins"))
    {
        keys(dormant, {"kinase", "sites_per_stalled_fork", "firing_per_mM_min", "regulators"});
        result.dormant_origins = Dormant_Origin_Config{
            name(dormant, "kinase"), number(dormant, "sites_per_stalled_fork"),
            number(dormant, "firing_per_mM_min"), read_regulators(dormant.get("regulators"))};
        if (!result.dormant_origins->sites_per_stalled_fork || !result.dormant_origins->firing_per_mM_min)
            throw std::invalid_argument("Dormant origins require positive sites per stalled fork and firing rate");
    }
    if (const auto recovery = node.get("recovery"))
    {
        keys(recovery, {"shortage_restart_per_min", "shortage_collapse_per_min", "analog_repair_per_min",
                        "analog_collapse_per_min", "excised_analog", "repair_regulators"});
        recovery.require("shortage_restart_per_min");
        result.recovery = Fork_Recovery_Config{
            std::string(recovery.get("excised_analog").as_string()),
            number(recovery, "shortage_restart_per_min"), number(recovery, "shortage_collapse_per_min"),
            number(recovery, "analog_repair_per_min"), number(recovery, "analog_collapse_per_min"),
            read_regulators(recovery.get("repair_regulators"))};
        const auto& r = *result.recovery;
        if (bool(r.analog_repair) != !r.excised_analog.empty() ||
            (!r.analog_repair && !r.repair_regulators.empty()) ||
            ((r.analog_repair || r.analog_collapse) && !result.stall_per_analog))
            throw std::invalid_argument("Analog fork recovery requires an enabled analog stall and a product for repair");
    }
    read_response(node, result);
    if ((!result.restart && !result.restart_regulators.empty()) ||
        (!result.collapse && !result.collapse_regulators.empty()))
        throw std::invalid_argument("Fork restart and collapse regulators require a positive corresponding rate");
    if (node.get("max_concurrent_forks") &&
        (result.max_concurrent_forks < 2 || result.max_concurrent_forks < 2 * result.initial_fired))
        throw std::invalid_argument("Fork capacity must support a pair and all initially fired origins");
    if (const auto loading = node.get("origin_licensing"))
    {
        keys(loading, {"free_helicase", "loaded_helicase", "helicases_per_origin", "minimum_loaded_origins", "limit_loading"});
        loading.require("minimum_loaded_origins");
        result.origin_licensing = Origin_Licensing_Config{
            name(loading, "free_helicase"), name(loading, "loaded_helicase"),
            integer(loading, "helicases_per_origin", 0, 1U << 24),
            integer(loading, "minimum_loaded_origins", 0, result.licensed_origins), loading.get("limit_loading").as_bool()};
        if (!result.origin_licensing->helicases_per_origin)
            throw std::invalid_argument("Origin licensing needs a positive helicases_per_origin");
    }
    if (!result.licensed_origins || result.initial_fired > result.licensed_origins || !result.template_bp ||
        !result.nucleotides_per_bp || result.nucleotides_per_bp > 2 || !result.speed ||
        !std::isnormal(BioFVM::real(result.nucleotides_per_bp / BioFVM::molecules_per_fmol)) ||
        result.initial_phosphorylated > 1 || result.stall_per_analog > 1 || result.daughter_fraction > 1)
        throw std::invalid_argument("Invalid replication fork count, speed, template or fraction");
    double bases = result.nucleotides_per_bp;
    for (const auto& [pool, per_bp] : result.additional_nucleotides_per_bp)
    {
        bases += per_bp;
        if (!std::isnormal(BioFVM::real(per_bp / BioFVM::molecules_per_fmol)) ||
            !std::isnormal(BioFVM::real(per_bp / result.nucleotides_per_bp)))
            throw std::invalid_argument("Unrepresentable nucleotide requirement for " + pool);
    }
    if (bases > 2 + 8 * std::numeric_limits<double>::epsilon())
        throw std::invalid_argument("Copying both strands requires at most two nucleotides per template bp");
    if ((!result.early_rate && !result.late_rate) || (result.early_kinase.empty() == bool(result.early_rate)) ||
        result.early_kinase.empty() != result.licensing_kinase.empty() ||
        (result.late_kinase.empty() == bool(result.late_rate)) ||
        (result.early_rate && (!node.get("phosphorylation_per_mM_min") || !node.get("dephosphorylation_per_min") ||
                               !node.get("initial_phosphorylated"))) ||
        (!result.early_rate && (result.phosphorylate || result.dephosphorylate || result.initial_phosphorylated)))
        throw std::invalid_argument("Specify the kinase pools and kinetics of each origin firing route");
    if ((result.can_collapse() && (!result.bp_per_collapse || !node.get("gap_fill_bp_per_min") ||
                             !node.get("daughter_fraction"))) ||
        (!result.can_collapse() && (result.bp_per_collapse || result.fill_speed || result.daughter_fraction != 0.5)))
        throw std::invalid_argument("Fork collapse requires an explicit tract length, gap filling and partition");
    return result;
}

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
        if (f.polymerase && (result.analog.empty() || result.analog_weight != 1))
            throw std::invalid_argument("Polymerase competition requires an analog and excludes non-unit analog_weight");
        result.target = f.template_bp * f.nucleotides_per_bp / BioFVM::molecules_per_fmol;
    }
    if (!std::isnormal(BioFVM::real(result.target)) || (!result.forks && result.rate <= 0) || result.initial_progress > 1 ||
        result.recovery_threshold > result.arrest_threshold || result.nucleotide == result.analog ||
        (result.analog.empty() && result.analog_weight > 0))
        throw std::invalid_argument("Invalid replication capacity, competing species, or checkpoint thresholds");
    return result;
}

Protein_Synthesis_Config read_protein_synthesis(Config_Node node)
{
    keys(node, {"size_basis", "reference_volume_um3", "capacity_fmol_residues_per_min", "amino_acid_pool",
                "energy_pool", "spent_energy_pool", "proteins", "capacity_regulators", "solid_growth",
                "expression_capacities"});
    Protein_Synthesis_Config result;
    result.size_basis = node.get("size_basis").as_string("total");
    if (result.size_basis != "total" && result.size_basis != "solid")
        throw std::invalid_argument("protein_synthesis.size_basis must be total or solid");
    for (const auto item : node.require("proteins").items())
    {
        keys(item, {"name", "synthesis_fmol_per_min", "residues_per_protein", "energy_per_protein", "priority",
                    "regulators", "phase", "generation", "half_life_min", "recycling_fraction", "immature_pool",
                    "maturation_per_min", "turnover_regulators", "degradation_reactions", "translation_activity", "counting"});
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
        {
            keys(activity, {"on_rate_per_min", "off_rate_per_min", "initial", "daughter"});
            const double on = number(activity, "on_rate_per_min");
            const double off = number(activity, "off_rate_per_min");
            const auto initial = name(activity, "initial");
            const auto daughter = name(activity, "daughter");
            if (!(on > 0) || !(off > 0) ||
                (initial != "on" && initial != "off" && initial != "stationary") ||
                (daughter != "inherit" && daughter != "stationary"))
                throw std::invalid_argument("Invalid translation_activity settings for " + protein.name);
            protein.translation_activity = Protein_Production_Config::Translation_Activity{on, off, initial, daughter};
        }
        for (const auto reaction : item.get("degradation_reactions").items())
        {
            const std::string value = reaction.as_string();
            if (value.empty())
                throw std::invalid_argument("Empty degradation reaction name for protein " + protein.name);
            protein.degradation_reactions.push_back(value);
        }
        if (const auto counting = item.get("counting"))
        {
            keys(counting, {"initial_molecules"});
            counting.require("initial_molecules");
            protein.initial_molecules = integer(counting, "initial_molecules", 0, BioFVM::maximum_counted_molecules);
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
        keys(group, {"name", "targets", "log_sigma", "rho"});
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
        keys(growth, {"proteins", "solid_um3_per_fmol_residue", "nuclear_fraction"});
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

void configure_intracellular_chemistry(Cell_Definition& cell, Config_Node node)
{
    if (!node)
        return;
    keys(node, {"species", "reactions", "substeps", "replication", "record_fluxes",
                "dna_damage", "molecular_checkpoint", "intrinsic_apoptosis", "division_partition", "chromatin", "gene_expression", "mitosis", "lesion_classes"});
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
    std::set<std::string> rules, assigned;
    for (const auto item : node.get("division_partition").items())
    {
        keys(item, {"name", "pools", "fraction", "mode", "orientation", "shares"});
        Division_Partition_Config rule;
        rule.name = name(item, "name");
        rule.mode = std::string(item.get("mode").as_string("fixed_fraction"));
        if (!rules.insert(rule.name).second ||
            std::string_view(item.get("orientation").as_string("random_sister")) != "random_sister")
            throw std::invalid_argument("Invalid or repeated division_partition rule");
        for (const auto pool : item.require("pools").items())
        {
            const std::string key = pool.as_string();
            if (!species_names.contains(key) || !assigned.insert(key).second)
                throw std::invalid_argument("Unknown or repeated division_partition pool " + key);
            rule.pools.push_back(key);
        }
        if (rule.pools.empty())
            throw std::invalid_argument("Empty division_partition rule");
        if (rule.mode == "fixed_fraction")
        {
            item.require("fraction");
            rule.fraction = number(item, "fraction");
            if (*rule.fraction > 1 || item.get("shares"))
                throw std::invalid_argument("Invalid fixed division fraction");
        }
        else if (rule.mode == "empirical")
        {
            if (item.get("fraction") || !item.get("shares"))
                throw std::invalid_argument("Empirical division partition requires shares and no fraction");
            for (const auto row : item.require("shares").items())
            {
                std::map<std::string, double> values;
                for (const auto& [pool, share] : row.members())
                {
                    const auto fraction = share.as_double();
                    if (!std::isfinite(fraction) || fraction < 0 || fraction > 1 ||
                        !values.emplace(pool, fraction).second)
                        throw std::invalid_argument("Invalid empirical daughter share");
                }
                if (values.size() != rule.pools.size())
                    throw std::invalid_argument("Each empirical share row must define every partition pool");
                for (const auto& pool : rule.pools)
                {
                    const auto found = values.find(pool);
                    if (found == values.end())
                        throw std::invalid_argument("Each empirical share row must define every partition pool");
                    rule.shares.push_back(found->second);
                }
                ++rule.share_count;
            }
            if (!rule.share_count)
                throw std::invalid_argument("Empirical division partition requires at least one share row");
        }
        else if (rule.mode == "binomial")
        {
            if (rule.pools.size() != 1 || item.get("fraction") || item.get("shares"))
                throw std::invalid_argument("Binomial division partition accepts one pool and no share fractions");
        }
        else
            throw std::invalid_argument("Unknown division_partition mode " + rule.mode);
        model->division_partition.push_back(std::move(rule));
    }
    if (const auto mitosis = node.get("mitosis"))
        model->mitosis = read_mitosis(mitosis);
    std::set<std::string> counted_reactions;
    for (const auto item : node.get("gene_expression").items())
    {
        keys(item, {"transcript", "synthesis", "decay", "initial_molecules", "on_rate_per_min",
                    "off_rate_per_min", "initial", "daughter", "daughter_fraction"});
        auto& gene = model->gene_expression.emplace_back();
        gene.transcript = name(item, "transcript");
        gene.synthesis = name(item, "synthesis");
        gene.decay = name(item, "decay");
        gene.initial = name(item, "initial");
        gene.daughter = name(item, "daughter");
        item.require("initial_molecules");
        gene.initial_molecules = integer(item, "initial_molecules", 0, BioFVM::maximum_counted_molecules);
        gene.on_rate_per_min = required_rate(item, "on_rate_per_min");
        gene.off_rate_per_min = required_rate(item, "off_rate_per_min");
        gene.daughter_fraction = required_rate(item, "daughter_fraction");
        if (gene.on_rate_per_min + gene.off_rate_per_min > BioFVM::largest_real ||
            !assigned.insert(gene.transcript).second || !counted_reactions.insert(gene.synthesis).second ||
            !counted_reactions.insert(gene.decay).second || gene.daughter_fraction > 1 ||
            (gene.initial != "on" && gene.initial != "off" && gene.initial != "stationary") ||
            (gene.daughter != "inherit" && gene.daughter != "stationary") ||
            ((gene.initial == "stationary" || gene.daughter == "stationary") &&
             gene.on_rate_per_min + gene.off_rate_per_min == 0))
            throw std::invalid_argument("Invalid gene_expression promoter, inheritance or repeated pool or reaction");
    }
    for (const auto item : node.get("reactions").items())
    {
        keys(item, {"name", "law", "driver", "rate", "half_mM", "inhibitor", "inhibition_half_mM",
                    "reactants", "products", "external", "phase", "generation", "cycle_state", "regulators", "catalyst"});
        Intracellular_Reaction reaction;
        reaction.name = name(item, "name");
        if (counted_reactions.contains(reaction.name)) item.require("rate");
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
        if (item.get("generation"))
            reaction.generation = integer(item, "generation", 0, 1U << 24);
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
        if (binding)
        {
            const auto& terms = reaction.reactants;
            const bool pair = terms.size() == 2 && terms[0].second == 1 && terms[1].second == 1;
            const bool dimer = terms.size() == 1 && terms[0].second == 2;
            if (item.get("driver") || item.get("half_mM") || !item.get("rate") || !(pair || dimer))
                throw std::invalid_argument("Mass action requires two unit reactants or two copies in " + reaction.name);
        }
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
    std::set<std::string> loci, targets;
    for (const auto item : node.get("chromatin").items())
    {
        keys(item, {"name", "transcription", "writer", "eraser", "initial_accessible", "initial_reversible",
                    "initial_persistent", "write_per_min", "lock_per_min", "reopen_per_min", "erase_per_min",
                    "accessible_output", "reversible_output", "persistent_output", "maintenance"});
        auto& locus = model->chromatin.emplace_back();
        locus.name = name(item, "name");
        locus.writer = read_regulators(item.get("writer"));
        locus.eraser = read_regulators(item.get("eraser"));
        locus.initial_accessible = required_rate(item, "initial_accessible");
        locus.initial_reversible = required_rate(item, "initial_reversible");
        locus.initial_persistent = required_rate(item, "initial_persistent");
        locus.write_per_min = required_rate(item, "write_per_min");
        locus.lock_per_min = required_rate(item, "lock_per_min");
        locus.reopen_per_min = required_rate(item, "reopen_per_min");
        locus.erase_per_min = required_rate(item, "erase_per_min");
        locus.accessible_output = required_rate(item, "accessible_output");
        locus.reversible_output = required_rate(item, "reversible_output");
        locus.persistent_output = required_rate(item, "persistent_output");
        locus.maintenance = required_rate(item, "maintenance");
        for (const auto reaction : item.require("transcription").items())
        {
            const std::string target = reaction.as_string();
            if (!reaction_names.count(target) || !targets.insert(target).second)
                throw std::invalid_argument("Unknown or repeated chromatin transcription target " + target);
            locus.transcription.push_back(target);
        }
        if (!loci.insert(locus.name).second || locus.transcription.empty() || locus.maintenance > 1 ||
            std::abs(locus.initial_accessible + locus.initial_reversible + locus.initial_persistent - 1) > 1e-9)
            throw std::invalid_argument("Invalid chromatin name, transcription, occupancy or maintenance");
    }
    for (const auto& rule : model->division_partition)
    {
        if (rule.mode != "binomial")
            continue;
        const auto& pool = rule.pools.front();
        const auto found = std::find_if(model->species.begin(), model->species.end(),
            [&](const auto& species) { return species.name == pool; });
        if (found->substrate.size())
            throw std::invalid_argument("Binomial division requires an internal pool: " + pool);
        const double count = found->initial_amount * BioFVM::molecules_per_fmol;
        const double max_representable = 0.25 / std::numeric_limits<BioFVM::real>::epsilon();
        if (!std::isfinite(count) || count > std::min(9007199254740991.0, max_representable) ||
            std::abs(count - std::nearbyint(count)) > 1e-8)
            throw std::invalid_argument("Binomial division requires an integral initial molecule count for " + pool);
        for (const auto& [name, quantity] : found->inventory)
            if (std::floor(quantity) != quantity)
                throw std::invalid_argument("Binomial division requires integral molecular inventory for " + pool);
        for (const auto& reaction : model->reactions)
        {
            const auto touches = [&](const Chemical_Terms& terms) {
                return std::any_of(terms.begin(), terms.end(), [&](const auto& term) { return term.first == pool; });
            };
            if (touches(reaction.reactants) || touches(reaction.products) || reaction.driver == pool ||
                reaction.inhibitor == pool || reaction.catalyst == pool)
                throw std::invalid_argument("Binomial division requires a free pool without continuous reactions: " + pool);
        }
    }
    if (const auto replication = node.get("replication"))
        model->replication = read_replication(replication);
    if (const auto damage = node.get("dna_damage"))
        model->dna_damage = read_damage(damage);
    std::set<std::string> classes;
    for (const auto row : node.get("lesion_classes").items())
    {
        auto damage = read_damage(row, true);
        if (model->dna_damage || !classes.insert(damage.lesion_class).second)
            throw std::invalid_argument("Use unique lesion_classes without legacy dna_damage");
        model->lesion_classes.push_back(std::move(damage));
    }
    if (const auto checkpoint = node.get("molecular_checkpoint"))
        model->molecular_checkpoint = read_checkpoint(checkpoint);
    if (const auto apoptosis = node.get("intrinsic_apoptosis"))
        model->apoptosis = read_apoptosis(apoptosis);
    if (model->species.empty())
    {
        if (model->mitosis || !model->gene_expression.empty() || !model->reactions.empty() ||
            !model->lesion_classes.empty() || model->replication || model->dna_damage || model->molecular_checkpoint || model->apoptosis)
            throw std::invalid_argument("Intracellular chemistry requires species");
        cell.phenotype.intracellular_chemistry.reset();
    }
    else
        cell.phenotype.intracellular_chemistry = std::move(model);
}

void configure_protein_synthesis(Cell_Definition& cell, Config_Node node)
{
    if (!node)
        return;
    auto parsed = read_protein_synthesis(node);
    if (parsed.proteins.empty())
    {
        cell.phenotype.protein_synthesis.reset();
        return;
    }
    cell.phenotype.protein_synthesis = std::make_shared<Protein_Synthesis_Config>(std::move(parsed));
}
}
