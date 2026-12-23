#pragma once

#include "simulation/cell/mechanics/plate/attachment.h"

#include <span>
#include <string>
#include <vector>

namespace BioFVM
{
struct gpu_resident_cells;

struct plate_observation
{
    gpu_cell_id id;
    std::uint64_t generation;
    plate_attachment plate;
    bool dead, discarded;
};

struct wash_receipt
{
    std::vector<plate_observation> cells;
    // One row per discarded cell, in the same order as cells above.
    std::vector<std::string> quantities;
    std::vector<double> amounts;
};

wash_receipt wash_plate(gpu_resident_cells& population, plate_wash wash, std::span<const std::string> substrates);
}
