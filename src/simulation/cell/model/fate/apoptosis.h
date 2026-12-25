#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/intracellular/model/terms.h"

namespace PhysiCell
{
struct Caspase9_Timer_Config
{
    std::string released9;
    double release_per_min;
};

enum class Pore_Counting { continuous, whole, stochastic };

struct Intrinsic_Apoptosis_Config
{
    std::string pore, mitochondrial_c, cytosolic_c, apaf, loaded_apaf, pro9, active9, pro3, active3;
    double mitochondrial_fraction, cytosolic_fraction, conductance, assembly, activate9, activate3;
    unsigned int subunits;
    std::string substrate;
    unsigned int sites;
    double cleavage;
    bool irreversible;
    Pore_Counting pore_counting;
    std::optional<Caspase9_Timer_Config> caspase9_timer;
};
}
