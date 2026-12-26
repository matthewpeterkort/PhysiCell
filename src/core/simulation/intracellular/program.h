#pragma once

#include <stdexcept>

#include "simulation/intracellular/records/profile.h"
#include "simulation/intracellular/chromatin_program.h"
#include "simulation/production_target.h"

namespace PhysiCell::chemistry_setup { struct Reaction_Builder; }

namespace BioFVM
{
struct chemistry_program
{
    bool enabled() const { return !profiles.empty(); }
    std::vector<chemical_profile> profiles;
    std::vector<chemical_species> species;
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

  private:
    friend struct PhysiCell::chemistry_setup::Reaction_Builder;
    std::vector<chemical_reaction> reactions_;
    std::vector<chemical_term> terms_;
    std::vector<std::string> flux_names_;
};
}
