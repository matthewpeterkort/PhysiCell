#pragma once

#include "../cell.h"

#include <cmath>
#include <cstddef>

namespace BioFVM
{
#if defined(__CUDACC__)
__host__ __device__
#endif
static double evaluate_density_rule(const double* density, unsigned int voxels,
                                    const gpu_rule_signal* signals, const gpu_rule& rule,
                                    const gpu_rule_job& job)
{
    double up = 0.0, down = 0.0;
    bool applies = false;
    for (auto i = rule.first_signal; i < rule.end_signal; ++i)
    {
        const auto& input = signals[i];
        const bool use_signal = !job.dead || input.applies_to_dead;
        const auto offset = static_cast<std::size_t>(input.substrate) * voxels + job.voxel;
        const double signal = use_signal ? density[offset] / input.scale : 0.0;
        const double term = pow(signal / input.half, input.power);
        if (input.increases)
            up += term;
        else
            down += term;
        applies |= use_signal;
    }
    if (!applies)
        return -9e99;
    const double raised = rule.base + (rule.maximum - rule.base) * (up / (1.0 + up));
    return raised + (rule.minimum - raised) * (down / (1.0 + down));
}
} // namespace BioFVM
