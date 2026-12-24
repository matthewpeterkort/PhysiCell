#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "simulation/intracellular/model/terms.h"

namespace PhysiCell
{
struct Division_Partition_Config
{
    std::string name;
    std::vector<std::string> pools;
    std::string mode = "fixed_fraction";
    std::optional<double> fraction;
    // Row-major by empirical observation, then by pools[] order.
    std::vector<double> shares;
    unsigned int share_count{};
};

struct Chromatin_Locus
{
    std::string name;
    std::vector<std::string> transcription;
    double initial_accessible{}, initial_reversible{}, initial_persistent{};
    double write_per_min{}, lock_per_min{}, reopen_per_min{}, erase_per_min{};
    double accessible_output{}, reversible_output{}, persistent_output{}, maintenance{};
    Reaction_Regulators writer, eraser;
};

struct Gene_Expression_Config
{
    std::string transcript, synthesis, decay, initial, daughter;
    unsigned int initial_molecules{};
    double on_rate_per_min{}, off_rate_per_min{}, daughter_fraction{};
};
}
