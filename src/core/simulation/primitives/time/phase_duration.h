#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

#include <cmath>
#include <cstdint>

namespace BioFVM::primitives
{
// Conditional chance of leaving this phase in (age, age + dt]. The link
// rate is the reciprocal of the whole phase mean, in inverse simulation time.
PC_HOST_DEVICE inline real phase_exit_probability(real age, real dt, real rate, std::uint8_t stages)
{
    if (!stages)
        return rate * dt;
    if (!(rate > 0) || !(dt > 0))
        return 0;
    const double stage_rate = static_cast<double>(rate) * stages;
    const double x = stage_rate * age;
    const double step = stage_rate * dt;
    if (stages == 1 || !std::isfinite(x))
        return static_cast<real>(-expm1(-step));
    const double no_event = exp(-step);
    if (no_event == 0)
        return 1;

    // Survival at scaled age x is exp(-x) P(x), P(x) = sum_{j<stages} x^j/j!.
    // Evaluate exp(-step) P(x + step) / P(x) by Horner's rule, dividing
    // both polynomials by the denominator at each stage to avoid overflow.
    double inverse = 1;
    double survival = no_event;
    for (int j = stages - 1; j > 0; --j)
    {
        const double weight = j * inverse;
        const double denominator = weight + x;
        survival = (weight * no_event + (x + step) * survival) / denominator;
        inverse = weight / denominator;
    }
    return survival < 1 ? static_cast<real>(1 - survival) : 0;
}
} // namespace BioFVM::primitives

namespace BioFVM
{
using primitives::phase_exit_probability;
}
