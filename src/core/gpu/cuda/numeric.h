#pragma once

#include "gpu/host_device.h"

namespace BioFVM::gpu
{
PC_HOST_DEVICE inline unsigned int popcount(unsigned int bits) { return __popc(bits); }
PC_HOST_DEVICE inline float rounded_product(float a, float b) { return __fmul_rn(a, b); }
PC_HOST_DEVICE inline double rounded_product(double a, double b) { return __dmul_rn(a, b); }

inline constexpr bool fast_tick_distance = true;
PC_HOST_DEVICE inline unsigned int tick_distance(int a, int b) { return __sad(a, b, 0); }
} // namespace BioFVM::gpu
