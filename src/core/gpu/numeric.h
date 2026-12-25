#pragma once

#include "host_device.h"

#if defined(__CUDA_ARCH__)
#include "cuda/numeric.h"
#else
#include <bit>

namespace BioFVM::gpu
{
PC_HOST_DEVICE inline unsigned int popcount(unsigned int bits) { return std::popcount(bits); }

template<class T>
PC_HOST_DEVICE T rounded_product(T a, T b) { return a * b; }

inline constexpr bool fast_tick_distance = false;
PC_HOST_DEVICE inline unsigned int tick_distance(int a, int b)
{
    const auto difference = static_cast<long long>(a) - b;
    return static_cast<unsigned int>(difference < 0 ? -difference : difference);
}
} // namespace BioFVM::gpu
#endif
