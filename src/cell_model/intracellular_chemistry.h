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
    std::optional<unsigned int> phase;
    std::optional<bool> quiescent;
    Reaction_Regulators regulators;
};

struct DNA_Damage_Config
{
    double initial, induction, repair, daughter_fraction;
    double synthesis_yield, analog_yield, shortage_yield;
    Reaction_Regulators induction_regulators, repair_regulators;
    std::string lesion_class;
    double collapse_yield{};
};

struct Molecular_Checkpoint_Config
{
    unsigned int phase, next_phase;
    std::string activity;
    double pause, resume, commit;
    bool molecular;
};

struct Replication_Forks_Config
{
    unsigned int entry_phase, licensed_origins, initial_fired;
    std::string licensing_kinase, early_kinase, late_kinase;
    double template_bp, nucleotides_per_bp, speed;
    double phosphorylate, dephosphorylate, initial_phosphorylated, early_rate, late_rate;
    double stall, stall_per_analog, restart, collapse, bp_per_collapse, fill_speed, daughter_fraction;
};

struct Intrinsic_Apoptosis_Config
{
    std::string pore, mitochondrial_c, cytosolic_c, apaf, loaded_apaf, pro9, active9, pro3, active3;
    double mitochondrial_fraction, cytosolic_fraction, conductance, assembly, activate9, activate3;
    unsigned int subunits;
    std::string substrate;
    unsigned int sites;
    double cleavage;
    bool irreversible;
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

struct Intracellular_Chemistry
{
    std::vector<Intracellular_Species> species;
    std::vector<Intracellular_Reaction> reactions;
    std::optional<Replication_Config> replication;
    std::optional<DNA_Damage_Config> dna_damage;
    std::optional<Molecular_Checkpoint_Config> molecular_checkpoint;
    std::optional<Intrinsic_Apoptosis_Config> apoptosis;
    unsigned int substeps = 1;
    bool record_fluxes = false;
};
}
