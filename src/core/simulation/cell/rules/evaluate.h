#pragma once

#include "gpu/host_device.h"

#include "simulation/cell/types.h"

#include <cmath>
#include <cstddef>

namespace BioFVM
{
#if PHYSICELL_FP32
inline constexpr real no_rule_result = -largest_real;
#else
inline constexpr real no_rule_result = -9e99;
#endif

PC_HOST_DEVICE
inline real hill_term(real signal, real half, real power)
{
    if (signal == 0)
        return power == 0 ? 1 : 0;
    if (signal < 0 || half <= 0)
        return pow(signal / half, power);
    const real exponent = power * (log(signal) - log(half));
    // Once the response rounds to saturation, larger terms add no precision.
    constexpr real cap = sizeof(real) == 4 ? 24 : 48;
    return exp(exponent > cap ? cap : exponent);
}

template<class ReadSignal>
PC_HOST_DEVICE
inline real evaluate_rule(const gpu_rule_signal* signals, const gpu_rule& rule,
                          bool dead, ReadSignal read_signal)
{
    real up = 0.0, down = 0.0;
    bool applies = false;
    for (auto i = rule.first_signal; i < rule.end_signal; ++i)
    {
        const auto& input = signals[i];
        const bool use_signal = !dead || input.applies_to_dead;
        const real signal = use_signal ? read_signal(input) / input.scale : real(0);
        const real term = hill_term(signal, input.half, input.power);
        if (input.increases)
            up += term;
        else
            down += term;
        applies |= use_signal;
    }
    if (!applies)
        return no_rule_result;
    const real unbounded = rule.base + (rule.maximum - rule.base) * (up / (real(1) + up));
    const real raised = up > 0 && unbounded > rule.maximum ? rule.maximum : unbounded;
    // At high inhibition the fraction may round to one before the remaining
    // activity is negligible. Evaluate the same curve from its lower limit.
    if (down > 1)
        return rule.minimum + (raised - rule.minimum) / (real(1) + down);
    return raised + (rule.minimum - raised) * (down / (real(1) + down));
}

PC_HOST_DEVICE
inline real evaluate_density_rule(const real* density, unsigned int voxels,
                                  const gpu_rule_signal* signals, const gpu_rule& rule,
                                  const gpu_rule_job& job)
{
    return evaluate_rule(signals, rule, job.dead, [&](const gpu_rule_signal& input) {
        return density[static_cast<std::size_t>(input.index) * voxels + job.voxel];
    });
}
} // namespace BioFVM
