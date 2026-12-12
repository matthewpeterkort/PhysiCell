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
static double cell_random(unsigned int seed, std::uint64_t step, gpu_cell_id cell,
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
    return static_cast<double>(mix_random_bits(stream ^ phase ^ purpose_draw) >> 11) *
           (1.0 / 9007199254740992.0);
}

#if defined(__CUDACC__)
__host__ __device__
#endif
static void random_unit_direction(double z_draw, double angle_draw, bool flat, double (&direction)[3])
{
    constexpr double two_pi = 6.283185307179586476925286766559;
    const auto z = flat ? 0.0 : 2.0 * z_draw - 1.0;
    const auto theta = two_pi * angle_draw;
    const auto radius = sqrt(1.0 - z * z);
    direction[0] = radius * cos(theta);
    direction[1] = radius * sin(theta);
    direction[2] = z;
}
} // namespace BioFVM
