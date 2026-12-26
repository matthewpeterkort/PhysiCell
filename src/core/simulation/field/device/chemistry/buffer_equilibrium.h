#pragma once

#include "simulation/field/records/chemistry/buffer_parameters.h"
#include "gpu/host_device.h"

#include <cmath>

namespace BioFVM
{
// Explicit proton balance for monoprotic weak-acid/base components and an
// open CO2/HCO3- component. Acid equivalents are supplied by the caller.
PC_HOST_DEVICE inline real buffer_equilibrium_ph(real acid, real initial_ph, real water_p_kw,
                                                  const resident_buffer_component* components,
                                                  unsigned int component_count)
{
    if (acid <= real(0) || !components || component_count == 0)
        return initial_ph;
    const auto h0 = real(1000) * pow(real(10), -initial_ph);
    const auto oh0 = real(1000) * pow(real(10), initial_ph - water_p_kw);
    real low = 0, high = 14;
    for (int iteration = 0; iteration < 60; ++iteration)
    {
        const auto mid = real(0.5) * (low + high);
        const auto h = real(1000) * pow(real(10), -mid);
        const auto oh = real(1000) * pow(real(10), mid - water_p_kw);
        real consumed = (h - h0) - (oh - oh0);
        for (unsigned int i = 0; i < component_count; ++i)
        {
            const auto& component = components[i];
            if (component.total > 0)
            {
                const auto initial_base = component.total / (real(1) + pow(real(10), component.pka - initial_ph));
                const auto current_base = component.total / (real(1) + pow(real(10), component.pka - mid));
                consumed += initial_base - current_base;
            }
            else
            {
                const auto initial_base = component.co2 * pow(real(10), initial_ph - component.pka);
                const auto current_base = component.co2 * pow(real(10), mid - component.pka);
                consumed += initial_base - current_base;
            }
        }
        if (consumed - acid > real(0))
            low = mid;
        else
            high = mid;
    }
    return real(0.5) * (low + high);
}
}
