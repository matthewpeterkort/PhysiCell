#pragma once

#include "precision.h"

#include <string>

namespace BioFVM
{
static constexpr unsigned int resident_atp_columns = 6;
static constexpr unsigned int resident_biosynthesis_columns = 3;

enum class metabolic_direction : unsigned char { uptake, consumption, release };

static constexpr unsigned int no_metabolic_column = ~0u;

struct metabolic_column
{
    unsigned int substrate;
    real concentration_per_fmol;
    metabolic_direction direction;
    unsigned int paired_column = no_metabolic_column;

    std::string name(const std::string& field) const
    {
        const auto prefix = direction == metabolic_direction::uptake ? "metabolic_uptake_" :
            direction == metabolic_direction::consumption ? "metabolic_consumption_" : "metabolic_release_";
        return prefix + field;
    }
};
} // namespace BioFVM
