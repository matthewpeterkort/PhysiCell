#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/intracellular/model/terms.h"

namespace PhysiCell
{
struct Mitotic_Progression_Config
{
    unsigned int phase{}, reference_units{};
    double attachment_per_min{}, detachment_per_min{}, merotelic_probability{}, correction_per_min{};
    double nondisjunction_probability{}, daughter_gain_probability{}, cytokinesis_failure_probability{};
    Reaction_Regulators attachment_regulators, merotely_regulators, correction_regulators, failure_regulators;
    std::string cyclin;
    double slip_below_mM{};
};
}
