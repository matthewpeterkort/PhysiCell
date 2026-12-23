#pragma once

#include "cell/chemistry_parameters.h"
#include <string>

namespace BioFVM
{
struct production_target
{
    std::string name;
    unsigned int transcript_column = no_chemical_index;

    bool operator==(const production_target&) const = default;
};
}
