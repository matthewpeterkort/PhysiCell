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
}
