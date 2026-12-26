#pragma once

#include "simulation/cell/types.h"
#include "simulation/contracts/binding.h"

namespace BioFVM
{
struct custom_data_program
{
    std::vector<real> defaults;
    std::vector<unsigned char> conserved;

    bool enabled() const
    {
        if (!tables_enabled(defaults, conserved)) return false;
        if (defaults.size() % conserved.size())
            throw std::invalid_argument("Incomplete custom defaults");
        return true;
    }
};

struct resident_custom_data_snapshot
{
    std::vector<real> values;
};
}
