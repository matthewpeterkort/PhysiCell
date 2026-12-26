#pragma once

#include "simulation/cell/replication/origins/licensing.h"
#include "simulation/intracellular/records/regulation.h"

namespace BioFVM
{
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
}
