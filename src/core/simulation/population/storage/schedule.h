#pragma once

#include "gpu/multi_gpu/stripes.h"
#include "simulation/population_records.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace BioFVM
{
inline constexpr unsigned int resident_block = resident_threads_per_block;

inline unsigned int resident_blocks(std::size_t work)
{
    const auto blocks = work / resident_block + (work % resident_block != 0);
    if (blocks > std::numeric_limits<int>::max())
        throw std::length_error("Population exceeds the CUDA grid x dimension");
    return static_cast<unsigned int>(blocks);
}

// Addresses cover the reservation. Only the backed prefix may be scheduled.
// Retained contact rows can require a larger prefix than the active population.
struct population_schedule
{
    cell_slot rows;
    bool primary;

    static population_schedule resolve(cell_slot count, cell_slot capacity, cell_slot backed, unsigned devices)
    {
        const auto blocks = static_cast<std::size_t>(resident_blocks(std::max(cell_slot{1}, count)));
        const auto rows = std::min<std::size_t>(capacity, blocks * resident_block);
        if (count > rows || rows > backed)
            throw std::logic_error("Scheduled population exceeds backed cell rows");
        const bool local = devices > 1 && rows <= capacity / devices && rows < minimum_rows_per_device;
        return {static_cast<cell_slot>(rows), local};
    }

    static cell_slot backing(cell_slot count, cell_slot capacity, cell_slot retained, cell_slot backed,
                             std::size_t batch)
    {
        if (count > capacity || retained > backed)
            throw std::length_error("Cell count exceeds backed or reserved slots");
        const auto batches = count ? (count - 1) / batch + 2 : 1;
        const auto padded = batches > capacity / batch ? capacity : batches * batch;
        const auto target = std::max(retained, static_cast<cell_slot>(padded));
        // Keep one spare batch and avoid repeated map/unmap at a boundary.
        return target <= backed && backed - target < 2 * batch ? backed : target;
    }
};
}
