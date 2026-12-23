#pragma once

#include "gpu/host_device.h"

#include <cstdint>

namespace BioFVM::primitives
{
PC_HOST_DEVICE
inline std::uint64_t mix_random_bits(std::uint64_t value)
{
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

PC_HOST_DEVICE
inline std::uint64_t cell_random_bits(unsigned int seed, std::uint64_t step, std::uint64_t cell,
                          unsigned int purpose, unsigned int draw)
{
    // Keep the original streams for the first 2^32 cells. Mix the high
    // word separately so it cannot mask any of the seed bits.
    const auto seed_cell = (static_cast<std::uint64_t>(seed) << 32) | static_cast<std::uint32_t>(cell);
    const auto purpose_draw = (static_cast<std::uint64_t>(purpose) << 32) | draw;
    auto stream = mix_random_bits(seed_cell + 0x9e3779b97f4a7c15ULL);
    if (const auto high = cell >> 32)
        stream = mix_random_bits(stream ^ high);
    const auto phase = mix_random_bits(step + 0x632be59bd9b4e019ULL);
    return mix_random_bits(stream ^ phase ^ purpose_draw);
}

} // namespace BioFVM::primitives

namespace BioFVM
{
using primitives::mix_random_bits;
using primitives::cell_random_bits;
}
