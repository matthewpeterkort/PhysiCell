#pragma once

#include "simulation/cell/metabolism/parameters.h"
#include "simulation/contracts/binding.h"

#include <vector>

namespace BioFVM
{
struct carbon_entry_program
{
    std::vector<resident_carbon_entry_type> types;
    std::vector<resident_carbon_entry_reaction> reactions;
    std::vector<resident_carbon_entry_term> terms;

    [[nodiscard]] bool enabled() const
    {
        return tables_enabled(types, reactions, terms);
    }
};
} // namespace BioFVM
