#pragma once

#include "simulation/population_records.h"

#include <memory>
#include <span>
#include <vector>

namespace BioFVM
{
struct contact_snapshot
{
    std::vector<gpu_cell_id> ids;
    std::vector<unsigned int> offsets, targets;
};

struct spring_snapshot
{
    std::vector<unsigned int> offsets, targets;
};

struct attack_snapshot
{
    std::vector<resident_attack_state> records;
};

struct adhesion_snapshot
{
    std::shared_ptr<const std::vector<real>> profiles;
    std::span<const real> values() const { return profiles ? std::span(*profiles) : std::span<const real>{}; }
};
}
