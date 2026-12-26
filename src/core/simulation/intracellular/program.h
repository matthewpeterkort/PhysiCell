#pragma once

#include "simulation/intracellular/device/profile.h"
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

  private:
    friend struct PhysiCell::chemistry_setup::Reaction_Builder;
    std::vector<chemical_reaction> reactions_;
    std::vector<chemical_term> terms_;
    std::vector<std::string> flux_names_;
};
}
