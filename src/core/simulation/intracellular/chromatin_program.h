#pragma once

#include "simulation/cell/expression/parameters.h"
#include "simulation/contracts/binding.h"

#include <string>
#include <vector>

namespace BioFVM
{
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
