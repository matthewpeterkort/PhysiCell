#pragma once

#include "simulation/primitives/stochastic/random_bits.h"
#include "simulation/precision.h"

namespace BioFVM::primitives
{
PC_HOST_DEVICE
inline real cell_random(unsigned int seed, std::uint64_t step, std::uint64_t cell,
                          unsigned int purpose, unsigned int draw)
{
    const auto bits = cell_random_bits(seed, step, cell, purpose, draw);
    if constexpr (sizeof(real) == 4)
        return static_cast<real>(bits >> 40) * 0x1.0p-24f;
    return static_cast<real>(bits >> 11) * 0x1.0p-53;
}

PC_HOST_DEVICE
inline bool event_occurs(real probability, unsigned int seed, std::uint64_t step,
                         std::uint64_t cell, unsigned int purpose, unsigned int draw, bool inclusive = false)
{
#if PHYSICELL_FP32
    if (!(probability > 0))
        return false;
    if (probability >= 1)
        return true;
    const auto sample = static_cast<std::uint32_t>(cell_random_bits(seed, step, cell, purpose, draw) >> 32);
    const auto threshold = static_cast<std::uint32_t>(probability * 0x1.0p32f);
    return sample < threshold;
#else
    const auto sample = cell_random(seed, step, cell, purpose, draw);
    return inclusive ? sample <= probability : sample < probability;
#endif
}

}
