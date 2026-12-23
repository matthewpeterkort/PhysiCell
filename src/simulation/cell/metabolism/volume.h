#pragma once

#include "simulation/precision.h"
#include "gpu/host_device.h"
#include <cmath>

namespace BioFVM
{
struct biomass_volume_result
{
    real total, fluid, nuclear, cytoplasmic, cytoplasmic_fluid, cytoplasmic_solid;
    real fluid_fraction, radius, surface_area;
};

// Add an explicit biomass-derived volume increment while preserving the cell's
// current fluid fraction and nuclear volume.
PC_HOST_DEVICE inline biomass_volume_result add_biomass_volume(
    real total, real fluid, real nuclear, real cytoplasmic, real cytoplasmic_fluid,
    real cytoplasmic_solid, real increment)
{
    if (!(increment > real(0)) || !(total > real(0)))
        return {total, fluid, nuclear, cytoplasmic, cytoplasmic_fluid, cytoplasmic_solid,
                fluid / (real(1e-16) + total), real(0), real(0)};
    const auto fraction = fluid > real(0) ? (fluid < total ? fluid / total : real(1)) : real(0);
    const auto added_fluid = increment * fraction;
    const auto new_fluid = fluid + added_fluid;
    const auto new_cyto_fluid = cytoplasmic_fluid + added_fluid;
    const auto new_cyto_solid = cytoplasmic_solid + increment - added_fluid;
    const auto new_cyto = cytoplasmic + increment;
    const auto new_total = total + increment;
    constexpr real four_thirds_pi = 4.188790204786391;
    constexpr real one_third = 0.333333333333333333333333333333333333333;
    const auto radius = real(pow(new_total / four_thirds_pi, one_third));
    return {new_total, new_fluid, nuclear, new_cyto, new_cyto_fluid, new_cyto_solid,
            new_fluid / new_total, radius, real((new_total / radius) * real(3))};
}
}
