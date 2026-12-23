#pragma once

#include "simulation/cell/types.h"
#include "simulation/mechanics/motion/directions.h"

namespace BioFVM
{
template<class ReadRate>
PC_HOST_DEVICE
inline int select_transformation_with_rates(const gpu_transformation_cell& cell, real dt,
                                            unsigned int seed, std::uint64_t step, ReadRate read_rate)
{
    for (auto rate = cell.first_rate; rate < cell.end_rate; ++rate)
    {
        const auto type = rate - cell.first_rate;
        if (event_occurs(read_rate(rate) * dt, seed, step, cell.id, 8, type, true))
            return static_cast<int>(type);
    }
    return -1;
}

PC_HOST_DEVICE
inline int select_transformation(const gpu_transformation_cell& cell, const real* rates,
                                 real dt, unsigned int seed, std::uint64_t step)
{
    return select_transformation_with_rates(cell, dt, seed, step, [&](unsigned int i) { return rates[i]; });
}
}
