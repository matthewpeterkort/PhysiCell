#pragma once

#include "simulation/precision.h"
#include "gpu/host_device.h"
#include <cstdint>

#include <cmath>
#include <limits>

namespace BioFVM
{
inline constexpr unsigned int no_chemical_index = std::numeric_limits<unsigned int>::max();
inline constexpr unsigned int maximum_counted_molecules = 1'000'000;
inline constexpr double molecules_per_fmol = 602214076.0;

enum class chemical_rate : unsigned char { constant, first_order, saturation, mass_action, enzyme };
enum class reaction_cycle_state : unsigned char { any, cycling, quiescent };
enum class regulator_source : unsigned char { species, substrate, pressure, dna_damage, replication_stress,
                                               stalled_forks, inherited_loci, membrane_contacts, maintenance_shortfall, lesion, basal_traction,
                                               unattached_units, chromosome_imbalance, missegregated_units };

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

enum class chemical_partition_mode : unsigned char { fixed_fraction, empirical, binomial, transcript };
inline constexpr unsigned int empirical_partition_row_purpose = 45;
inline constexpr unsigned int empirical_partition_orientation_purpose = 46;
inline constexpr unsigned int binomial_partition_purpose = 47;

struct chemical_partition
{
    unsigned int group{};
    real fraction{};
    chemical_partition_mode mode{chemical_partition_mode::fixed_fraction};
    unsigned int draw_key{}, share_first{}, pool_order{}, pool_count{}, share_count{};

    PC_HOST_DEVICE void split(real& retained, real& daughter, real share, bool reverse) const
    {
        const auto total = retained + daughter;
        const auto portion = total * share;
        const auto remainder = total - portion;
        retained = reverse ? remainder : portion;
        daughter = reverse ? portion : remainder;
    }
};

struct chemical_species
{
    unsigned int column;
    bool membrane;
    real initial;
    chemical_partition partition{};
    bool counted{};
};

struct chemical_term
{
    unsigned int species;
    real coefficient;
};

enum class production_action : unsigned char { none, synthesis, turnover, maturation, bound_turnover, transcription, transcript_decay };

struct protein_synthesis_program
{
    unsigned int energy = no_chemical_index, spent = no_chemical_index;
    unsigned int amino = no_chemical_index;
    real reference_volume{}, capacity{}, maintenance{}, max_recharges{}, memory_min{};
    real solid_yield{}, nuclear_fraction{};
    regulator_range capacity_regulators{};
    bool solid_basis{};
    bool counted{};

    PC_HOST_DEVICE bool enabled() const { return energy != no_chemical_index; }
    PC_HOST_DEVICE bool coupled() const { return max_recharges > 0; }
    PC_HOST_DEVICE bool translates() const { return amino != no_chemical_index; }
};

enum class production_initial_state : unsigned char { on, off, stationary };
enum class production_daughter_state : unsigned char { inherit, stationary };

struct production_variation_parameters
{
    std::uint64_t target_key{}, capacity_key{};
    real on_rate{}, off_rate{}, log_sigma{}, rho{};
    unsigned int column = no_chemical_index;
    production_initial_state initial = production_initial_state::off;
    production_daughter_state daughter = production_daughter_state::inherit;
    bool activity{}, capacity{};
};

struct chromatin_parameters
{
    unsigned int column{};
    real reversible{}, persistent{}, write{}, lock{}, reopen{}, erase{};
    real accessible_output{}, reversible_output{}, persistent_output{}, maintenance{};
    regulator_range writer{}, eraser{};
};

struct chemical_reaction
{
    unsigned int first, products, end;
    unsigned int driver = no_chemical_index, inhibitor = no_chemical_index;
    chemical_rate law;
    reaction_cycle_state cycle_state{};
    real rate, half, inhibition_half;
    unsigned int phase = no_chemical_index;
    regulator_range regulators;
    unsigned int catalyst = no_chemical_index;
    production_action action{};
    unsigned int priority{};
    real residues{};
    bool structural{};
    unsigned int generation = no_chemical_index;
    production_variation_parameters variation{};
    bool counted{};
    unsigned int count_key{};
    unsigned int locus = no_chemical_index;
};

// Amounts actually incorporated and unmet demand over one chemistry substep, in fmol.
struct replication_increment
{
    real synthesized{}, analog{}, shortage{}, collapsed{}, cleaved{};
};

struct dna_damage_parameters
{
    real initial{}, induction{}, repair{}, daughter_fraction{};
    real synthesis_yield{}, analog_yield{}, shortage_yield{};
    regulator_range induction_regulators, repair_regulators;
    real collapse_yield{};
};

struct lesion_parameters
{
    dna_damage_parameters kinetics{};
    real cleavage_yield{};
    unsigned int column{}, route_first{}, route_end{};
};

struct repair_parameters
{
    unsigned int column{}, enzyme{}, phase = no_chemical_index;
    unsigned int energy = no_chemical_index, spent = no_chemical_index;
    unsigned int free_low = no_chemical_index, spent_low = no_chemical_index;
    real rate{}, turnover{}, cost{};
    regulator_range regulators{};
};

struct lesion_value
{
    double count{};
    real request{}, funded{};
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

struct origin_licensing
{
    unsigned int free_column = no_chemical_index, loaded_column = no_chemical_index;
    real sites_per_fmol{}, minimum{};
    unsigned int loading_reaction = no_chemical_index, loaded_pool{};
    real limit_fmol{}, yield{};

    PC_HOST_DEVICE void constrain(const real* opening, real* requests) const
    {
        if (loading_reaction != no_chemical_index)
            requests[loading_reaction] = fmin(requests[loading_reaction],
                                             fmax(real(0), limit_fmol - opening[loaded_pool]) / yield);
    }

    PC_HOST_DEVICE bool enabled() const { return loaded_column != no_chemical_index; }

    PC_HOST_DEVICE real available(real amount, real capacity) const
    {
        const auto loaded = amount * sites_per_fmol;
        return loaded < capacity ? loaded : capacity;
    }

    PC_HOST_DEVICE void unload(real& free, real& loaded) const
    {
        free += loaded;
        loaded = 0;
    }
};

struct fork_recovery_parameters
{
    bool enabled{};
    unsigned int excised_analog = no_chemical_index;
    real shortage_restart{}, shortage_collapse{}, analog_repair{}, analog_collapse{};
    regulator_range repair_regulators{};
    unsigned int free_column = no_chemical_index, product_column = no_chemical_index;
    bool membrane_free{};
};

struct dormant_origin_parameters
{
    unsigned int kinase = no_chemical_index;
    real sites_per_stalled_fork{}, firing_per_mM_min{};
    regulator_range regulators{};

    PC_HOST_DEVICE bool enabled() const { return kinase != no_chemical_index; }
};

enum class fork_obstruction : unsigned char { basal, shortage, analog };

struct fork_polymerase_parameters
{
    unsigned int enzyme = no_chemical_index;
    real nucleotide_km{}, analog_km{}, nucleotide_kcat{}, analog_kcat{};
    PC_HOST_DEVICE bool enabled() const { return enzyme != no_chemical_index; }
};

struct fork_tolerance_parameters
{
    unsigned int polymerase = no_chemical_index, bound_polymerase = no_chemical_index;
    real recruitment_per_mM_min{}, release_per_min{}, tract_bp{}, speed_bp_per_min{};
    regulator_range regulators{}, extension_regulators{};
    real handoff_per_mM_min{};
    bool handoff{};
    PC_HOST_DEVICE bool enabled() const { return polymerase != no_chemical_index; }
};

struct fork_repriming_parameters
{
    unsigned int primase = no_chemical_index, fill_enzyme = no_chemical_index;
    real recruitment_per_mM_min{}, gap_bp{}, fill_bp_per_min{};
    regulator_range regulators{};
    bool carry{};
    PC_HOST_DEVICE bool enabled() const { return primase != no_chemical_index; }
};

struct fork_cleavage_parameters
{
    unsigned int enzyme = no_chemical_index;
    real rate{}, turnover{};
    regulator_range regulators{};
};

struct fork_remodeling_parameters
{
    unsigned int remodeler = no_chemical_index, restorer = no_chemical_index, protector = no_chemical_index, bound_protector = no_chemical_index, nuclease = no_chemical_index, energy_pool = no_chemical_index, spent_energy_pool = no_chemical_index;
    real reversal_per_mM_min{}, restore_per_mM_min{}, binding_per_mM_min{}, release_per_min{}, collapse_per_min{}, degradation_bp_per_min{}, accessible_bp{}, atp_per_reversal{}, atp_per_restoration{}, nuclease_turnover_per_min{};
    regulator_range regulators{};
    fork_obstruction obstruction{};
    unsigned int primary_product{}, analog_product{}, extra_products{};
    PC_HOST_DEVICE bool enabled() const { return remodeler != no_chemical_index; }
};

struct fork_parameters
{
    unsigned int entry = no_chemical_index, link = no_chemical_index;
    unsigned int licensing = no_chemical_index, early = no_chemical_index, late = no_chemical_index;
    real origins{}, initial_fired{}, fmol_per_bp{}, speed{};
    real phosphorylate{}, dephosphorylate{}, initial_phosphorylated{}, early_rate{}, late_rate{};
    real stall{}, stall_per_analog{}, restart{}, collapse{}, bp_per_collapse{}, fill_speed{}, daughter_fraction{};
    origin_licensing loading{};
    regulator_range firing_regulators{};
    real max_concurrent_forks{};
    unsigned int nucleotide_first{}, nucleotide_count{};
    regulator_range restart_regulators{}, collapse_regulators{};
    fork_recovery_parameters recovery{};
    dormant_origin_parameters dormant_origins{};
    double label_at_min = -1;
    // Three complementary dNTPs, the analog and the energy carrier.
    static constexpr unsigned int auxiliary_count = 5;
    unsigned int auxiliary[auxiliary_count]{no_chemical_index, no_chemical_index, no_chemical_index,
                                             no_chemical_index, no_chemical_index};
    fork_tolerance_parameters tolerance{};
    fork_repriming_parameters repriming{};
    fork_remodeling_parameters remodeling{};
    fork_cleavage_parameters cleavage{};
    real extension_per_min{}, primary_per_nt{};
    bool delayed{};
    fork_polymerase_parameters polymerase{};
    PC_HOST_DEVICE bool responds() const { return primary_per_nt > 0 || tolerance.enabled() || repriming.enabled() || remodeling.enabled(); }

    PC_HOST_DEVICE bool enabled() const { return entry != no_chemical_index; }
};

struct apoptosis_parameters
{
    unsigned int pore = no_chemical_index, mitochondrial_c{}, cytosolic_c{}, apaf{}, loaded_apaf{};
    unsigned int pro9{}, active9{}, pro3{}, active3{}, death_model = no_chemical_index;
    real mitochondrial_fraction{}, cytosolic_fraction{}, conductance{}, assembly{}, activate9{}, activate3{};
    real subunits{}, sites{}, cleavage{};
    bool whole_pores{};
    unsigned int released9 = no_chemical_index;
    real release_per_min{};

    PC_HOST_DEVICE bool enabled() const { return pore != no_chemical_index; }
};

struct mitosis_parameters
{
    unsigned int phase = no_chemical_index, link{}, g1{}, g1_link{}, reference_units{};
    unsigned int cyclin_column = no_chemical_index;
    real attachment{}, detachment{}, merotely{}, correction{}, nondisjunction{}, daughter_gain{}, failure{}, slip_below{};
    regulator_range attachment_regulators{}, merotely_regulators{}, correction_regulators{}, failure_regulators{};

    PC_HOST_DEVICE bool enabled() const { return reference_units != 0; }
};

struct chemical_profile
{
    unsigned int species_first{}, species_count{}, reaction_first{}, reaction_count{}, substeps{1};
    unsigned int flux_first = no_chemical_index;
    replication_parameters replication;
    mitosis_parameters mitosis;
    dna_damage_parameters damage;
    checkpoint_parameters checkpoint;
    fork_parameters forks;
    apoptosis_parameters apoptosis;
    protein_synthesis_program synthesis;
    bool partitions{};
    unsigned int locus_first{}, locus_end{};
    unsigned int lesion_first{}, lesion_end{};
};

struct chemical_flux
{
    real rate{}, extent{};
};

}
