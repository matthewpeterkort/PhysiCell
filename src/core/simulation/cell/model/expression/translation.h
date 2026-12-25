#pragma once

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/intracellular/model/terms.h"

namespace physicell::config::v1 { class TranslationActivity; }

namespace PhysiCell
{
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
    // Inherited definitions can share validated settings without including Protobuf here.
    std::shared_ptr<const physicell::config::v1::TranslationActivity> translation_activity;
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
}
