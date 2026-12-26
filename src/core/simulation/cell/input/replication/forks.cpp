#include "io/input/model_fields.h"
#include "physicell_api/replication_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/records/index.h"

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace PhysiCell::chemistry_input
{
void read_response(const physicell_api::ReplicationForksT& node, Replication_Forks_Config& result)
{
    if (const auto& route = node.polymerase)
    {
        result.polymerase = Fork_Polymerase_Config{
            name(route->enzyme, "enzyme"), required_rate(route->nucleotide_km_mM, "nucleotide_km_mM"), required_rate(route->analog_km_mM, "analog_km_mM"),
            required_rate(route->nucleotide_kcat_per_min, "nucleotide_kcat_per_min"), required_rate(route->analog_kcat_per_min, "analog_kcat_per_min")};
        const auto& p = *result.polymerase;
        if (!p.nucleotide_km_mM || !p.analog_km_mM || !p.nucleotide_kcat_per_min)
            throw std::invalid_argument("Fork polymerase requires positive Km values and nucleotide turnover");
    }
    if (const auto& route = node.tolerance)
    {
        auto& c = result.tolerance.emplace();
        c.polymerase = name(route->polymerase, "polymerase");
        c.bound_polymerase = name(route->bound_polymerase, "bound_polymerase");
        c.recruitment_per_mM_min = required_rate(route->recruitment_per_mM_min, "recruitment_per_mM_min");
        c.release_per_min = required_rate(route->release_per_min, "release_per_min");
        c.tract_bp = required_rate(route->tract_bp, "tract_bp");
        c.speed_bp_per_min = required_rate(route->speed_bp_per_min, "speed_bp_per_min");
        c.regulators = read_regulators(route->regulators);
        c.extension_regulators = read_regulators(route->extension_regulators);
        if (route->handoff_per_mM_min)
        {
            if (!result.polymerase) throw std::invalid_argument("Handoff requires a replicative polymerase");
            c.handoff_per_mM_min = number(route->handoff_per_mM_min, "handoff_per_mM_min");
        }
        if (!c.tract_bp) throw std::invalid_argument("Bypass requires a positive tract");
    }
    if (const auto& route = node.repriming)
    {
        auto& c = result.repriming.emplace();
        c.primase = name(route->primase, "primase");
        c.fill_enzyme = name(route->fill_enzyme, "fill_enzyme");
        c.recruitment_per_mM_min = required_rate(route->recruitment_per_mM_min, "recruitment_per_mM_min");
        c.gap_bp = required_rate(route->gap_bp, "gap_bp");
        c.fill_bp_per_min = required_rate(route->fill_bp_per_min, "fill_bp_per_min");
        c.regulators = read_regulators(route->regulators);
        c.exit_policy = name(route->exit_policy, "exit_policy");
        if (!c.gap_bp || (c.exit_policy != "block" && c.exit_policy != "carry"))
            throw std::invalid_argument("Specify a positive gap and block or carry");
    }
    if (const auto& route = node.termination)
    {
        required(route->extension_nt, "extension_nt");
        result.termination = Fork_Termination_Config{
            integer(route->extension_nt, "extension_nt", 0, 1), required_rate(route->extension_per_min, "extension_per_min")};
        if (!result.termination->extension_nt && result.termination->extension_per_min)
            throw std::invalid_argument("Immediate termination cannot extend");
    }
    if (const auto& route = node.cleavage)
    {
        if (!node.remodeling) throw std::invalid_argument("Cleavage requires remodeled forks");
        result.cleavage = Fork_Cleavage_Config{name(route->nuclease, "nuclease"), required_rate(route->rate_per_mM_min, "rate_per_mM_min"),
            required_rate(route->turnover_per_min, "turnover_per_min"), read_regulators(route->regulators)};
    }
    if (const auto& route = node.remodeling)
    {
        auto& c = result.remodeling.emplace();
        c.remodeler = name(route->remodeler, "remodeler");
        c.restorer = name(route->restorer, "restorer");
        c.protector = name(route->protector, "protector");
        c.bound_protector = name(route->bound_protector, "bound_protector");
        c.nuclease = name(route->nuclease, "nuclease");
        c.energy_pool = name(route->energy_pool, "energy_pool");
        c.spent_energy_pool = name(route->spent_energy_pool, "spent_energy_pool");
        c.reversal_per_mM_min = required_rate(route->reversal_per_mM_min, "reversal_per_mM_min");
        c.restore_per_mM_min = required_rate(route->restore_per_mM_min, "restore_per_mM_min");
        c.binding_per_mM_min = required_rate(route->binding_per_mM_min, "binding_per_mM_min");
        c.release_per_min = required_rate(route->release_per_min, "release_per_min");
        c.collapse_per_min = required_rate(route->collapse_per_min, "collapse_per_min");
        c.degradation_bp_per_min = required_rate(route->degradation_bp_per_min, "degradation_bp_per_min");
        c.accessible_bp = required_rate(route->accessible_bp, "accessible_bp");
        c.atp_per_reversal = required_rate(route->atp_per_reversal, "atp_per_reversal");
        c.atp_per_restoration = required_rate(route->atp_per_restoration, "atp_per_restoration");
        c.nuclease_turnover_per_min = required_rate(route->nuclease_turnover_per_min, "nuclease_turnover_per_min");
        c.regulators = read_regulators(route->regulators);
        c.obstruction = name(route->obstruction, "obstruction");
        if (!c.accessible_bp || (c.obstruction != "analog" && c.obstruction != "shortage" && c.obstruction != "basal"))
            throw std::invalid_argument("Specify accessible length and a supported stall class");
        if (!route->has_products()) throw std::invalid_argument("missing required field products");
        for (const auto& product : route->products)
            c.products.emplace_back(product->key, product->value);
    }
    if ((result.termination || result.tolerance || result.repriming || result.remodeling) && !result.recovery)
        throw std::invalid_argument("Fork response requires recovery");
    if (!result.stall_per_analog && (result.termination || result.tolerance || result.repriming ||
        (result.remodeling && result.remodeling->obstruction == "analog")))
        throw std::invalid_argument("Analog response requires analog stalls");
}

Replication_Forks_Config read_forks(const physicell_api::ReplicationForksT& node)
{
    required(node.entry_phase, "entry_phase");
    Replication_Forks_Config result{
        integer(node.entry_phase, "entry_phase", 0, 255), integer(node.licensed_origins, "licensed_origins", 0, 1U << 24),
        integer(node.initial_fired_origins, "initial_fired_origins", 0, 1U << 24),
        std::string(node.licensing_kinase), std::string(node.early_kinase),
        std::string(node.late_kinase),
        number(node.template_bp, "template_bp"), number(node.nucleotides_per_bp, "nucleotides_per_bp"), number(node.speed_bp_per_min, "speed_bp_per_min"),
        number(node.phosphorylation_per_mM_min, "phosphorylation_per_mM_min"), number(node.dephosphorylation_per_min, "dephosphorylation_per_min"),
        number(node.initial_phosphorylated, "initial_phosphorylated"), number(node.early_firing_per_mM_min, "early_firing_per_mM_min"),
        number(node.late_firing_per_mM_min, "late_firing_per_mM_min"), required_rate(node.stall_per_min, "stall_per_min"), number(node.stall_per_analog, "stall_per_analog"),
        required_rate(node.restart_per_min, "restart_per_min"), number(node.collapse_per_min, "collapse_per_min"), number(node.bp_per_collapse, "bp_per_collapse"),
        number(node.gap_fill_bp_per_min, "gap_fill_bp_per_min"), number(node.daughter_fraction, "daughter_fraction", 0.5),
        std::nullopt, read_regulators(node.firing_regulators), integer(node.max_concurrent_forks, "max_concurrent_forks", 0, 1U << 24),
        terms(node.additional_nucleotides_per_bp),
        read_regulators(node.restart_regulators), read_regulators(node.collapse_regulators), std::nullopt, std::nullopt, std::nullopt};
    if (node.label_at_min) result.label_at_min = number(node.label_at_min, "label_at_min");
    if (const auto& dormant = node.dormant_origins)
    {
        result.dormant_origins = Dormant_Origin_Config{
            name(dormant->kinase, "kinase"), number(dormant->sites_per_stalled_fork, "sites_per_stalled_fork"),
            number(dormant->firing_per_mM_min, "firing_per_mM_min"), read_regulators(dormant->regulators)};
        if (!result.dormant_origins->sites_per_stalled_fork || !result.dormant_origins->firing_per_mM_min)
            throw std::invalid_argument("Dormant origins require positive sites per stalled fork and firing rate");
    }
    if (const auto& recovery = node.recovery)
    {
        result.recovery = Fork_Recovery_Config{
            std::string(recovery->excised_analog),
            required_rate(recovery->shortage_restart_per_min, "shortage_restart_per_min"), number(recovery->shortage_collapse_per_min, "shortage_collapse_per_min"),
            number(recovery->analog_repair_per_min, "analog_repair_per_min"), number(recovery->analog_collapse_per_min, "analog_collapse_per_min"),
            read_regulators(recovery->repair_regulators)};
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
    if (node.max_concurrent_forks &&
        (result.max_concurrent_forks < 2 || result.max_concurrent_forks < 2 * result.initial_fired))
        throw std::invalid_argument("Fork capacity must support a pair and all initially fired origins");
    if (const auto& loading = node.origin_licensing)
    {
        required(loading->minimum_loaded_origins, "minimum_loaded_origins");
        result.origin_licensing = Origin_Licensing_Config{
            name(loading->free_helicase, "free_helicase"), name(loading->loaded_helicase, "loaded_helicase"),
            integer(loading->helicases_per_origin, "helicases_per_origin", 0, 1U << 24),
            integer(loading->minimum_loaded_origins, "minimum_loaded_origins", 0, result.licensed_origins), loading->limit_loading.value_or(false)};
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
        (result.early_rate && (!node.phosphorylation_per_mM_min || !node.dephosphorylation_per_min ||
                               !node.initial_phosphorylated)) ||
        (!result.early_rate && (result.phosphorylate || result.dephosphorylate || result.initial_phosphorylated)))
        throw std::invalid_argument("Specify the kinase pools and kinetics of each origin firing route");
    if ((result.can_collapse() && (!result.bp_per_collapse || !node.gap_fill_bp_per_min ||
                             !node.daughter_fraction)) ||
        (!result.can_collapse() && (result.bp_per_collapse || result.fill_speed || result.daughter_fraction != 0.5)))
        throw std::invalid_argument("Fork collapse requires an explicit tract length, gap filling and partition");
    return result;
}
}
