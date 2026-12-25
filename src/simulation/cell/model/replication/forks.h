#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/intracellular/model/terms.h"

namespace PhysiCell
{
struct Origin_Licensing_Config
{
    std::string free_helicase, loaded_helicase;
    unsigned int helicases_per_origin, minimum_loaded_origins;
    bool limit_loading{};
};

struct Fork_Recovery_Config
{
    std::string excised_analog;
    double shortage_restart{}, shortage_collapse{}, analog_repair{}, analog_collapse{};
    Reaction_Regulators repair_regulators;
};

struct Dormant_Origin_Config
{
    std::string kinase;
    double sites_per_stalled_fork, firing_per_mM_min;
    Reaction_Regulators regulators;
};

struct Fork_Polymerase_Config
{
    std::string enzyme;
    double nucleotide_km_mM, analog_km_mM, nucleotide_kcat_per_min, analog_kcat_per_min;
};

struct Fork_Tolerance_Config
{
    std::string polymerase, bound_polymerase;
    double recruitment_per_mM_min, release_per_min, tract_bp, speed_bp_per_min;
    Reaction_Regulators regulators, extension_regulators;
    std::optional<double> handoff_per_mM_min;
};

struct Fork_Repriming_Config
{
    std::string primase, fill_enzyme;
    double recruitment_per_mM_min, gap_bp, fill_bp_per_min;
    std::string exit_policy;
    Reaction_Regulators regulators;
};

struct Fork_Termination_Config
{
    unsigned int extension_nt;
    double extension_per_min;
};

struct Fork_Cleavage_Config
{
    std::string nuclease;
    double rate{}, turnover{};
    Reaction_Regulators regulators;
};

struct Fork_Remodeling_Config
{
    std::string remodeler, restorer, protector, bound_protector, nuclease, energy_pool, spent_energy_pool;
    double reversal_per_mM_min, restore_per_mM_min, binding_per_mM_min, release_per_min, collapse_per_min, degradation_bp_per_min, accessible_bp, atp_per_reversal, atp_per_restoration, nuclease_turnover_per_min;
    std::string obstruction;
    std::vector<std::pair<std::string, std::string>> products;
    Reaction_Regulators regulators;
};

struct Replication_Forks_Config
{
    unsigned int entry_phase, licensed_origins, initial_fired;
    std::string licensing_kinase, early_kinase, late_kinase;
    double template_bp, nucleotides_per_bp, speed;
    double phosphorylate, dephosphorylate, initial_phosphorylated, early_rate, late_rate;
    double stall, stall_per_analog, restart, collapse, bp_per_collapse, fill_speed, daughter_fraction;
    std::optional<Origin_Licensing_Config> origin_licensing;
    Reaction_Regulators firing_regulators;
    unsigned int max_concurrent_forks{};
    Chemical_Terms additional_nucleotides_per_bp;
    Reaction_Regulators restart_regulators, collapse_regulators;
    std::optional<Fork_Recovery_Config> recovery;
    std::optional<Dormant_Origin_Config> dormant_origins;
    std::optional<double> label_at_min;
    std::optional<Fork_Tolerance_Config> tolerance;
    std::optional<Fork_Repriming_Config> repriming;
    std::optional<Fork_Remodeling_Config> remodeling;
    std::optional<Fork_Cleavage_Config> cleavage;
    std::optional<Fork_Termination_Config> termination;
    std::optional<Fork_Polymerase_Config> polymerase;

    bool can_collapse() const
    {
        return collapse || (cleavage && cleavage->rate) || (remodeling && remodeling->collapse_per_min) || (recovery && (recovery->shortage_collapse || recovery->analog_collapse));
    }
};
}
