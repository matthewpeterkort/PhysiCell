#pragma once

#include "simulation/intracellular/records/profile.h"
#include "simulation/cell/types.h"

namespace BioFVM
{
struct resident_reaction_tables
{
    const chemical_profile* profiles{};
    const chemical_species* species{};
    const chemical_reaction* reactions{};
    const chemical_term* terms{};
    const chemical_regulator* regulators{};
    const real* partition_shares{};

    PC_HOST_DEVICE const chemical_profile* type_profiles() const { return profiles; }
    PC_HOST_DEVICE const chemical_species& species_at(unsigned index) const { return species[index]; }
    PC_HOST_DEVICE bool enabled() const { return profiles != nullptr; }
};

struct chemical_birth
{
    const resident_reaction_tables& tables;
    unsigned type, seed;
    gpu_cell_id birth;
};

struct phase_entry
{
    const chemical_profile& profile;
    unsigned phase;
};

struct genome_partition
{
    bool segregated{};
    real daughter_share{};
};
}
