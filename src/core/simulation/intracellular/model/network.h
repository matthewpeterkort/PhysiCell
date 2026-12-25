#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/intracellular/model/reaction_config.h"
#include "simulation/cell/model/replication/repair.h"
#include "simulation/cell/model/replication/replication.h"
#include "simulation/cell/model/fate/checkpoint.h"
#include "simulation/cell/model/fate/apoptosis.h"
#include "simulation/cell/model/fate/mitosis.h"
#include "simulation/cell/model/expression/translation.h"
#include "simulation/cell/model/expression/inheritance.h"

namespace PhysiCell
{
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
