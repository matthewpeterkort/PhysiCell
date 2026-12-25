#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"
#include "simulation/primitives/regulation/hill_response.h"

namespace BioFVM::primitives
{
template<class Input, class SignalReader>
PC_HOST_DEVICE inline real factor_product(const Input* inputs, unsigned int first, unsigned int end,
                                          const SignalReader& reader)
{
    real factor = 1;
    for (auto i = first; i < end; ++i)
    {
        const auto& input = inputs[i];
        const real value = reader.signal(input);
        if (value <= 0)
        {
            if (input.activates)
                return 0;
            continue;
        }
        factor = apply_positive_hill(factor, value, input.half, input.hill, input.activates);
    }
    return factor;
}
}
