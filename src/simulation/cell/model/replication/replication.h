#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/cell/model/replication/forks.h"

namespace PhysiCell
{
struct Replication_Config
{
    unsigned int phase = 0, exit_phase = 0;
    std::string nucleotide, analog;
    double target = 0, rate = 0, analog_weight = 0;
    double stress_per_fmol = 0, shortage_stress_per_fmol = 0, repair_rate = 0;
    double arrest_threshold = 0, recovery_threshold = 0, death_rate_per_stress = 0;
    double initial_progress = 0, initial_stress = 0;
    std::optional<Replication_Forks_Config> forks;
};
}
