#pragma once

#include "simulation/intracellular/records/profile.h"

#include <span>
#include <vector>

namespace BioFVM
{
struct protein_synthesis_requirements
{
    bool growth{}, maintenance{};

    static protein_synthesis_requirements resolve(std::span<const chemical_profile> profiles)
    {
        protein_synthesis_requirements result;
        for (const auto& profile : profiles)
        {
            result.growth |= profile.synthesis.solid_yield > 0;
            result.maintenance |= profile.synthesis.memory_min > 0;
        }
        return result;
    }
};

struct resident_protein_synthesis_snapshot
{
    protein_synthesis_requirements tracks;
    std::vector<real> pending_solid, maintenance_history;

    void resize(protein_synthesis_requirements required, std::size_t count)
    {
        tracks = required;
        pending_solid.resize(tracks.growth ? count : 0);
        maintenance_history.resize(tracks.maintenance ? count : 0);
    }
};
}
