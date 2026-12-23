#pragma once

#include "simulation/population/lifecycle/lineage/events.h"

namespace BioFVM
{
struct chemistry_clock
{
    resident_lineage lineage;
    double time;
    gpu_cell_id id;
    unsigned int seed;
    std::uint64_t event;
};
}
