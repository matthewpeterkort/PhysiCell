#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"
#include <cstddef>

namespace BioFVM::primitives
{
struct chemical_workspace
{
    // Allocation finishes reading demand before products are accumulated.
    real *opening, *remaining, *demand, *requests, *counted_requested, *additional;

    // Keep the common row's CUDA stack bounded. Larger profiles use the
    // existing reusable, per-batch buffer in column_setup.
    static constexpr std::size_t local_values = 192;

    template<class Profile>
    static constexpr std::size_t width(const Profile& p)
    {
        return 3 * std::size_t(p.species_count) + std::size_t(p.reaction_count) * (p.synthesis.counted ? 2 : 1) +
               p.forks.nucleotide_count;
    }

    static PC_HOST_DEVICE chemical_workspace row(real* data, unsigned int species, unsigned int reactions = 0, bool counted = false)
    {
        const auto m = std::size_t(species);
        const auto r = std::size_t(reactions);
        auto* requests = data + 3 * m;
        auto* counted_requested = counted ? requests + r : nullptr;
        auto* additional = requests + r * (counted ? 2 : 1);
        return {data, data + m, data + 2 * m, requests, counted_requested, additional};
    }
};
}
