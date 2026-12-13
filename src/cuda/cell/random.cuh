#pragma once

#include "../cell.h"

#include <cmath>
#include <cstdint>

namespace BioFVM
{
#if defined(__CUDACC__)
__host__ __device__
#endif
static std::uint64_t mix_random_bits(std::uint64_t value)
{
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

#if defined(__CUDACC__)
__host__ __device__
#endif
static std::uint64_t cell_random_bits(unsigned int seed, std::uint64_t step, gpu_cell_id cell,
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

#if defined(__CUDACC__)
__host__ __device__
#endif
static real cell_random(unsigned int seed, std::uint64_t step, gpu_cell_id cell,
                          unsigned int purpose, unsigned int draw)
{
    const auto bits = cell_random_bits(seed, step, cell, purpose, draw);
    if constexpr (sizeof(real) == 4)
        return static_cast<real>(bits >> 40) * 0x1.0p-24f;
    return static_cast<real>(bits >> 11) * 0x1.0p-53;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
static bool event_occurs(real probability, unsigned int seed, std::uint64_t step,
                         gpu_cell_id cell, unsigned int purpose, unsigned int draw, bool inclusive = false)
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

#if defined(__CUDACC__)
__host__ __device__
#endif
static void random_unit_direction(real z_draw, real angle_draw, bool flat, real (&direction)[3])
{
    constexpr real two_pi = 6.283185307179586476925286766559;
    const auto z = flat ? real(0) : real(2) * z_draw - real(1);
    const auto theta = two_pi * angle_draw;
    const auto radius = sqrt(real(1) - z * z);
    direction[0] = radius * cos(theta);
    direction[1] = radius * sin(theta);
    direction[2] = z;
}
} // namespace BioFVM
