#pragma once

#include "simulation/cell/types.h"
#include "simulation/cell/metabolism/volume.h"
#include <cmath>

namespace BioFVM
{
PC_HOST_DEVICE
inline gpu_phenotype_output update_phenotype_values(const gpu_phenotype_input& input, real dt,
                                                   real biomass_volume_rate = real(0))
{
    gpu_phenotype_output result{};
    result.fluid = input.fluid + dt * input.fluid_rate * (input.target_fluid * input.total - input.fluid);
    if (result.fluid < 0.0)
        result.fluid = 0.0;
    result.nuclear_fluid = (input.nuclear / (input.total + real(1e-16))) * result.fluid;
    result.cytoplasmic_fluid = result.fluid - result.nuclear_fluid;
    result.nuclear_solid = input.nuclear_solid + dt * input.nuclear_rate * (input.target_nuclear - input.nuclear_solid);
    if (result.nuclear_solid < 0.0)
        result.nuclear_solid = 0.0;
    result.target_cytoplasmic = input.target_ratio * input.target_nuclear;
    result.cytoplasmic_solid = input.cytoplasmic_solid +
        dt * input.cytoplasmic_rate * (result.target_cytoplasmic - input.cytoplasmic_solid);
    if (result.cytoplasmic_solid < 0.0)
        result.cytoplasmic_solid = 0.0;
    result.nuclear = result.nuclear_solid + result.nuclear_fluid;
    result.cytoplasmic = result.cytoplasmic_solid + result.cytoplasmic_fluid;
    result.calcified = input.calcified + dt * input.calcification_rate * (real(1) - input.calcified);
    result.total = result.cytoplasmic + result.nuclear;
    result.fluid_fraction = result.fluid / (real(1e-16) + result.total);
    constexpr real four_thirds_pi = 4.188790204786391;
    constexpr real one_third = 0.333333333333333333333333333333333333333;
    result.radius = pow(result.total / four_thirds_pi, one_third);
    result.nuclear_radius = pow(result.nuclear / four_thirds_pi, one_third);
    result.surface_area = (result.total / result.radius) * real(3);
    if (biomass_volume_rate > real(0) && result.total > real(0))
    {
        const auto volume = add_biomass_volume(
            result.total, result.fluid, result.nuclear, result.cytoplasmic,
            result.cytoplasmic_fluid, result.cytoplasmic_solid, biomass_volume_rate * dt);
        result.total = volume.total;
        result.fluid = volume.fluid;
        result.nuclear = volume.nuclear;
        result.cytoplasmic = volume.cytoplasmic;
        result.cytoplasmic_fluid = volume.cytoplasmic_fluid;
        result.cytoplasmic_solid = volume.cytoplasmic_solid;
        result.fluid_fraction = volume.fluid_fraction;
        result.radius = volume.radius;
        result.surface_area = volume.surface_area;
    }
    result.damage = input.damage;
    if (input.damage_rate > real(1e-8) || input.repair_rate > real(1e-8))
        result.damage = (result.damage + dt * input.damage_rate) / (real(1) + dt * input.repair_rate);
    return result;
}
}
