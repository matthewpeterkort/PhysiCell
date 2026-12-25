#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/intracellular/model/terms.h"

namespace PhysiCell
{
struct Molecular_Checkpoint_Config
{
    unsigned int phase, next_phase;
    std::string activity;
    double pause, resume, commit;
    bool molecular;
};
}
