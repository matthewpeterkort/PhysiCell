#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace PhysiCell
{
using Chemical_Terms = std::vector<std::pair<std::string, double>>;

struct Intracellular_Species
{
    std::string name, substrate;
    double initial_amount = 0;
    Chemical_Terms inventory;
};

struct Reaction_Regulator
{
    std::string source, name, units;
    double half, hill;
    bool activates;
};

using Reaction_Regulators = std::vector<Reaction_Regulator>;

struct Intracellular_Reaction
{
    std::string name, law, driver, inhibitor, catalyst;
    Chemical_Terms reactants, products;
    double rate = 0, half = 0, inhibition_half = 0;
    bool external = false;
    std::optional<unsigned int> phase, generation;
    std::optional<bool> quiescent;
    Reaction_Regulators regulators;
};

struct Lesion_Repair_Config
{
    std::string name, enzyme, energy_pool, spent_energy_pool;
    double rate{}, turnover{}, cost{};
    std::optional<unsigned int> phase;
    Reaction_Regulators regulators;
};

struct DNA_Damage_Config
{
    double initial, induction, repair, daughter_fraction;
    double synthesis_yield, analog_yield, shortage_yield;
    Reaction_Regulators induction_regulators, repair_regulators;
    std::string lesion_class;
    double collapse_yield{}, cleavage_yield{};
    std::vector<Lesion_Repair_Config> routes;
};

struct Molecular_Checkpoint_Config
{
    unsigned int phase, next_phase;
    std::string activity;
    double pause, resume, commit;
    bool molecular;
};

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

struct Caspase9_Timer_Config
{
    std::string released9;
    double release_per_min;
};

enum class Pore_Counting { continuous, whole, stochastic };

struct Intrinsic_Apoptosis_Config
{
    std::string pore, mitochondrial_c, cytosolic_c, apaf, loaded_apaf, pro9, active9, pro3, active3;
    double mitochondrial_fraction, cytosolic_fraction, conductance, assembly, activate9, activate3;
    unsigned int subunits;
    std::string substrate;
    unsigned int sites;
    double cleavage;
    bool irreversible;
    Pore_Counting pore_counting;
    std::optional<Caspase9_Timer_Config> caspase9_timer;
};

struct Replication_Config
{
    unsigned int phase = 0, exit_phase = 0;
    std::string nucleotide, analog;
    double target = 0, rate = 0, analog_weight = 0;
    double stress_per_fmol = 0, shortage_stress_per_fmol = 0, repair_rate = 0;
    double arrest_threshold = 0, recovery_threshold = 0, death_rate_per_stress = 0;
    double initial_progress = 0, initial_stress = 0;
    std::optional<Replication_Forks_Config> forks;
};

struct Protein_Production_Config
{
    std::string name;
    double synthesis_fmol_per_min = 0;
    unsigned int residues_per_protein = 0;
    double energy_per_protein = 0;
    unsigned int priority = 0;
    Reaction_Regulators regulators, turnover_regulators;
    std::optional<unsigned int> phase, generation;
    std::optional<double> half_life_min;
    std::optional<double> recycling_fraction;
    std::optional<std::string> immature_pool;
    std::optional<double> maturation_per_min;
    std::vector<std::string> degradation_reactions;
    std::optional<unsigned int> initial_molecules;
    struct Translation_Activity
    {
        double on_rate_per_min{}, off_rate_per_min{};
        std::string initial, daughter;
    };
    std::optional<Translation_Activity> translation_activity;
};

struct Expression_Capacity_Config
{
    std::string name;
    std::vector<std::string> targets;
    double log_sigma{}, rho{};
};

struct Solid_Growth_Config
{
    std::vector<std::string> proteins;
    double solid_um3_per_fmol_residue = 0;
    double nuclear_fraction = 0;
};

struct Protein_Synthesis_Config
{
    std::string size_basis = "total";
    double reference_volume_um3 = 0;
    double capacity_fmol_residues_per_min = 0;
    std::string amino_acid_pool, energy_pool, spent_energy_pool;
    Reaction_Regulators capacity_regulators;
    std::vector<Protein_Production_Config> proteins;
    std::vector<Expression_Capacity_Config> expression_capacities;
    std::optional<Solid_Growth_Config> solid_growth;
};

struct Division_Partition_Config
{
    std::string name;
    std::vector<std::string> pools;
    std::string mode = "fixed_fraction";
    std::optional<double> fraction;
    // Row-major by empirical observation, then by pools[] order.
    std::vector<double> shares;
    unsigned int share_count{};
};

struct Chromatin_Locus
{
    std::string name;
    std::vector<std::string> transcription;
    double initial_accessible{}, initial_reversible{}, initial_persistent{};
    double write_per_min{}, lock_per_min{}, reopen_per_min{}, erase_per_min{};
    double accessible_output{}, reversible_output{}, persistent_output{}, maintenance{};
    Reaction_Regulators writer, eraser;
};

struct Mitotic_Progression_Config
{
    unsigned int phase{}, reference_units{};
    double attachment_per_min{}, detachment_per_min{}, merotelic_probability{}, correction_per_min{};
    double nondisjunction_probability{}, daughter_gain_probability{}, cytokinesis_failure_probability{};
    Reaction_Regulators attachment_regulators, merotely_regulators, correction_regulators, failure_regulators;
    std::string cyclin;
    double slip_below_mM{};
};

struct Gene_Expression_Config
{
    std::string transcript, synthesis, decay, initial, daughter;
    unsigned int initial_molecules{};
    double on_rate_per_min{}, off_rate_per_min{}, daughter_fraction{};
};

struct Intracellular_Chemistry
{
    std::vector<Gene_Expression_Config> gene_expression;
    std::vector<Division_Partition_Config> division_partition;
    std::vector<Intracellular_Species> species;
    std::vector<Chromatin_Locus> chromatin;
    std::vector<Intracellular_Reaction> reactions;
    std::optional<Replication_Config> replication;
    std::optional<Mitotic_Progression_Config> mitosis;
    std::optional<DNA_Damage_Config> dna_damage;
    std::vector<DNA_Damage_Config> lesion_classes;
    std::optional<Molecular_Checkpoint_Config> molecular_checkpoint;
    std::optional<Intrinsic_Apoptosis_Config> apoptosis;
    unsigned int substeps = 1;
    bool record_fluxes = false;
};
}
