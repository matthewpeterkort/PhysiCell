#pragma once

#include "simulation/precision.h"
#include "gpu/host_device.h"

#include <limits>

namespace BioFVM
{
inline constexpr unsigned int no_chemical_index = std::numeric_limits<unsigned int>::max();
inline constexpr double molecules_per_fmol = 602214076.0;
inline constexpr unsigned int chemistry_species_limit = 48;
inline constexpr unsigned int chemistry_reaction_limit = 64;

enum class chemical_rate : unsigned char { constant, first_order, saturation, mass_action, enzyme };
enum class reaction_cycle_state : unsigned char { any, cycling, quiescent };
enum class regulator_source : unsigned char { species, substrate, pressure, dna_damage, replication_stress,
                                               stalled_forks, inherited_loci, membrane_contacts };

struct chemical_regulator
{
    regulator_source source;
    bool activates;
    unsigned int index;
    real half, hill;
};

struct regulator_range
{
    unsigned int first{}, end{};
};

struct chemical_species
{
    unsigned int column;
    bool membrane;
    real initial;
};

struct chemical_term
{
    unsigned int species;
    real coefficient;
};

struct chemical_reaction
{
    unsigned int first, products, end;
    unsigned int driver, inhibitor;
    chemical_rate law;
    reaction_cycle_state cycle_state{};
    real rate, half, inhibition_half;
    unsigned int phase = no_chemical_index;
    regulator_range regulators;
    unsigned int catalyst = no_chemical_index;
};

// Amounts actually incorporated and unmet demand over one chemistry substep, in fmol.
struct replication_increment
{
    real synthesized{}, analog{}, shortage{}, collapsed{};
};

struct dna_damage_parameters
{
    real initial{}, induction{}, repair{}, daughter_fraction{};
    real synthesis_yield{}, analog_yield{}, shortage_yield{};
    regulator_range induction_regulators, repair_regulators;
    real collapse_yield{};
};

struct checkpoint_parameters
{
    unsigned int phase = no_chemical_index, link = no_chemical_index, activity_column{};
    real pause{}, resume{}, commit{};
    bool molecular{};
};

struct replication_parameters
{
    unsigned int phase = no_chemical_index, exit_link = no_chemical_index;
    unsigned int nucleotide = no_chemical_index, analog = no_chemical_index;
    unsigned int death_model = 0;
    real target{}, rate{}, analog_weight{};
    real analog_stress{}, shortage_stress{}, repair{}, arrest{}, recovery{}, death_rate{};
    real initial_progress{}, initial_stress{};
};

struct fork_parameters
{
    unsigned int entry = no_chemical_index, link = no_chemical_index;
    unsigned int licensing = no_chemical_index, early = no_chemical_index, late = no_chemical_index;
    real origins{}, initial_fired{}, fmol_per_bp{}, speed{};
    real phosphorylate{}, dephosphorylate{}, initial_phosphorylated{}, early_rate{}, late_rate{};
    real stall{}, stall_per_analog{}, restart{}, collapse{}, bp_per_collapse{}, fill_speed{}, daughter_fraction{};

    PC_HOST_DEVICE bool enabled() const { return entry != no_chemical_index; }
};

struct apoptosis_parameters
{
    unsigned int pore = no_chemical_index, mitochondrial_c{}, cytosolic_c{}, apaf{}, loaded_apaf{};
    unsigned int pro9{}, active9{}, pro3{}, active3{}, death_model = no_chemical_index;
    real mitochondrial_fraction{}, cytosolic_fraction{}, conductance{}, assembly{}, activate9{}, activate3{};
    real subunits{}, sites{}, cleavage{};

    PC_HOST_DEVICE bool enabled() const { return pore != no_chemical_index; }
};

struct chemical_profile
{
    unsigned int species_first{}, species_count{}, reaction_first{}, reaction_count{}, substeps{1};
    unsigned int flux_first = no_chemical_index;
    replication_parameters replication;
    dna_damage_parameters damage;
    checkpoint_parameters checkpoint;
    fork_parameters forks;
    apoptosis_parameters apoptosis;
};

struct chemical_flux
{
    real rate{}, extent{};
};

}
