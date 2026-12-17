#pragma once

#include "cuda/function.h"

#include "../precision.h"

namespace BioFVM
{
PC_FUNCTION
inline real implicit_exchange(real value, real source, real secretion, real uptake)
{
    if constexpr (sizeof(real) == 4)
    {
        // Apply small changes as a delta. Rounding 1 + rate before
        // dividing the entire concentration biases repeated weak uptake.
        const real rate = secretion + uptake;
        if (rate <= real(0.5))
            return value + (source - rate * value) / (real(1) + rate);
    }
    return (value + source) / ((real(1) + secretion) + uptake);
}
} // namespace BioFVM
