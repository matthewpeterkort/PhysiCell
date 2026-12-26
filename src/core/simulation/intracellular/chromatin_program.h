#pragma once

#include "simulation/cell/expression/chromatin.h"
#include "simulation/intracellular/records/profile.h"

#include "simulation/cell/expression/parameters.h"
#include "simulation/contracts/binding.h"

#include <string>
#include <vector>

namespace BioFVM
{
PC_HOST_DEVICE inline void seed_chromatin(chromatin_state* row, unsigned width,
                                         const chromatin_parameters* loci, const chemical_profile& profile)
{
    for (unsigned int col = 0; col < width; ++col) row[col] = {};
    for (auto i = profile.locus_first; i < profile.locus_end; ++i)
    {
        const auto& p = loci[i];
        row[p.column] = {p.reversible, p.persistent};
    }
}

struct chromatin_program
{
    std::vector<chromatin_parameters> loci;
    std::vector<std::string> names;

    [[nodiscard]] unsigned int width() const
    {
        if (loci.empty() != names.empty())
            throw std::logic_error("Chromatin requires both loci and column names");
        return checked_range(0, names.size()).count;
    }

    [[nodiscard]] bool enabled() const { return width() != 0; }
};
}
