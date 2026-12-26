#pragma once

#include "simulation/population_records.h"
#include "simulation/production_target.h"
#include "simulation/rule_program.h"
#include "simulation/population/custom_data_program.h"
#include "simulation/metabolic_columns.h"
#include "simulation/cell/metabolism/parameters.h"
#include "simulation/cell/metabolism/carbon_entry_program.h"
#include "simulation/intracellular/device/profile.h"
#include "simulation/intracellular/chromatin_program.h"
#include "simulation/population/lifecycle/seeding/initial_measurement.h"
#include "simulation/mechanics/plate/parameters.h"
#include "simulation/mechanics/voronoi/parameters.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace PhysiCell::chemistry_setup { struct Reaction_Builder; }

namespace BioFVM
{
struct metabolic_program
{
    // Uptake columns precede consumption and release columns. Kinetics has one
    // row per column and type, including membrane consumption columns.
    std::vector<metabolic_column> columns;
    std::vector<michaelis_menten> kinetics;
    std::vector<product_release> yields;
    std::vector<resident_membrane> membrane;
    std::vector<primitives::membrane_carrier> membrane_carriers;
    std::vector<resident_atp> atp;
    std::vector<resident_biosynthesis_type> biosynthesis_types;
    std::vector<resident_biosynthesis_term> biosynthesis_terms;
    std::vector<resident_oxidation_type> oxidation;
    carbon_entry_program carbon_entry;
    bool hybrid_metabolism = false;
    bool support_footprint = false;

    bool uses_hybrid_workspace() const { return hybrid_metabolism && !membrane.empty(); }
    unsigned int column_index(metabolic_direction direction, unsigned int substrate) const;
};

struct chemistry_program
{
    std::vector<chemical_profile> profiles;
    std::vector<chemical_species> species;
    void validate_regulators() const
    {
        const auto check = [&](regulator_range range) {
            if (range.first > range.end || range.end > regulators.size())
                throw std::invalid_argument("Invalid chemical regulator range");
        };
        for (const auto& reaction : reactions_) check(reaction.regulators);
        for (const auto& locus : chromatin.loci)
        {
            check(locus.writer);
            check(locus.eraser);
        }
        for (const auto& repair : repairs) check(repair.regulators);
        for (const auto& lesion : lesion_classes)
        {
            check(lesion.kinetics.induction_regulators);
            check(lesion.kinetics.repair_regulators);
        }
        for (const auto& profile : profiles)
        {
            check(profile.synthesis.capacity_regulators);
            check(profile.damage.induction_regulators);
            check(profile.damage.repair_regulators);
            const auto& mitosis = profile.mitosis;
            check(mitosis.attachment_regulators);
            check(mitosis.merotely_regulators);
            check(mitosis.correction_regulators);
            check(mitosis.failure_regulators);
            const auto& forks = profile.forks;
            check(forks.firing_regulators);
            check(forks.restart_regulators);
            check(forks.collapse_regulators);
            check(forks.recovery.repair_regulators);
            check(forks.dormant_origins.regulators);
            check(forks.tolerance.regulators);
            check(forks.tolerance.extension_regulators);
            check(forks.repriming.regulators);
            check(forks.remodeling.regulators);
            check(forks.cleavage.regulators);
        }
    }

    const auto& reactions() const { return reactions_; }
    const auto& terms() const { return terms_; }
    std::vector<chemical_regulator> regulators;
    std::vector<real> partition_shares;
    std::vector<lesion_parameters> lesion_classes;
    std::vector<repair_parameters> repairs;
    std::vector<std::string> lesion_columns;
    chromatin_program chromatin;
    std::vector<std::string> pool_names;
    const auto& flux_names() const { return flux_names_; }
    std::vector<production_target> variation_targets;
    bool replicates = false, tracks_damage = false, gates_entry = false, tracks_mitosis = false;
    bool tracks_forks = false, tracks_apoptosis = false, tracks_contacts = false, needs_pressure = false;
    bool tracks_labels = false;
    bool tracks_response = false;
    bool tracks_handoff = false;
    bool tracks_fork_recovery = false, tracks_dormant_origins = false;

  private:
    friend struct PhysiCell::chemistry_setup::Reaction_Builder;
    std::vector<chemical_reaction> reactions_;
    std::vector<chemical_term> terms_;
    std::vector<std::string> flux_names_;
};

struct Population_Setup
{
    gpu_motion_step motion;
    gpu_gradient_spacing spacing;
    real voxel_volume;
    unsigned int seed;
    cell_slot generated_per_type;
    cell_slot host_volume_slots = 0;
    bool host_columns = false;
    std::vector<resident_cell> seed_types;
    std::vector<resident_cell> insertion_types;
    bool inserted_volume = false;
    resident_imports imports;
    std::vector<resident_cell> cells;
    std::vector<gpu_cell_location> locations;
    std::vector<resident_type> types;
    std::vector<plate_parameters> plate;
    coating_disk coating{};
    voronoi::parameters sheet{};
    std::vector<unsigned int> substrate_indices;
    std::vector<resident_substrate> substrates;
    metabolic_program metabolism;
    chemistry_program chemistry;
    std::vector<initial_measurement> measurements;
    std::vector<real> chemotaxis, affinities, voxel_reach;
    gpu_pair_membership membership;
    resident_rule_program rule_program;
    std::vector<real> initial_rates;
    std::vector<resident_phase> phases;
    std::vector<gpu_cycle_link> links;
    std::vector<gpu_interaction_rates> interaction_rates;
    std::vector<real> transformations, asymmetric_probabilities;
    custom_data_program custom_data;
    std::vector<real> custom_values;
    unsigned int mechanics_voxels = 0;
    unsigned int stencil_size = 0;
    struct Observation
    {
        bool snapshots = false;
        bool compact = false;
        bool phase_times = false;
        bool shared_counters = false;
    } observation;
    bool death_requires_rupture[resident_death_models]{};
    bool track_lineage = false;
    bool track_internalized_substrates = false;
    bool tracks_buffer = false;
    real buffer_initial_ph = 0;
    bool interactions_enabled;
    bool transformations_enabled, asymmetric_enabled;
    bool springs_enabled, attacks_enabled;
    unsigned int spring_degree;

    // Contact events and spring limits observe the original bucket order.
    bool linked_mechanics() const
    {
        return interactions_enabled || (springs_enabled && spring_degree);
    }

    bool polarized() const
    {
        return std::any_of(types.begin(), types.end(), [](const auto& type) { return type.polarity != 0.0; });
    }

    bool needs_orientation(bool can_divide) const
    {
        return observation.snapshots || (can_divide && polarized());
    }
};

inline bool resident_division_possible(const Population_Setup& population)
{
    for (const auto& rule : population.rule_program.rules)
        if (rule.target.behavior == resident_behavior::cycle_entry &&
            (rule.rule.maximum > 0 || rule.rule.base > 0 || rule.rule.minimum > 0))
            return true;
    for (const auto& phase : population.phases)
    {
        const auto& cycle = phase.cycle;
        if (!cycle.divide) continue;
        for (auto row = cycle.first_link; row < cycle.end_link; ++row)
        {
            const auto& link = population.links[row];
            if (link.fixed_duration ? (link.rate != 0.0 || std::signbit(link.rate)) : link.rate > 0.0)
                return true;
        }
    }
    return false;
}
} // namespace BioFVM
