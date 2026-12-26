#pragma once

#include "simulation/primitives/allocation/policy.h"

#include "simulation/intracellular/records/species_binding.h"
#include "simulation/intracellular/records/reaction.h"
#include "simulation/cell/replication/repair/parameters.h"
#include "simulation/cell/replication/forks/parameters.h"
#include "simulation/cell/fate/checkpoints/parameters.h"
#include "simulation/cell/fate/mitosis/parameters.h"
#include "simulation/cell/fate/apoptosis/parameters.h"

namespace BioFVM
{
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
    primitives::AllocationPolicy allocation = primitives::AllocationPolicy::proportional;
    bool partitions{}, local_volumes{};
    unsigned int locus_first{}, locus_end{};
    unsigned int lesion_first{}, lesion_end{};
};

struct chemical_flux
{
    real rate{}, extent{};
};
}
