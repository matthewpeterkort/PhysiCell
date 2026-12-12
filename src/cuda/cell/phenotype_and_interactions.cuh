#pragma once

#include "../cell.h"
#include "random.cuh"

#include <cmath>
#include <cstdint>

namespace BioFVM
{
#if defined(__CUDACC__)
__host__ __device__
#endif
static gpu_phenotype_output update_phenotype_values(const gpu_phenotype_input& input, double dt)
{
    gpu_phenotype_output result{};
    result.fluid = input.fluid + dt * input.fluid_rate * (input.target_fluid * input.total - input.fluid);
    if (result.fluid < 0.0)
        result.fluid = 0.0;
    result.nuclear_fluid = (input.nuclear / (input.total + 1e-16)) * result.fluid;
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
    result.calcified = input.calcified + dt * input.calcification_rate * (1.0 - input.calcified);
    result.total = result.cytoplasmic + result.nuclear;
    result.fluid_fraction = result.fluid / (1e-16 + result.total);
    constexpr double four_thirds_pi = 4.188790204786391;
    constexpr double one_third = 0.333333333333333333333333333333333333333;
    result.radius = pow(result.total / four_thirds_pi, one_third);
    result.nuclear_radius = pow(result.nuclear / four_thirds_pi, one_third);
    result.surface_area = (result.total / result.radius) * 3.0;
    result.damage = input.damage;
    if (input.damage_rate > 1e-8 || input.repair_rate > 1e-8)
        result.damage = (result.damage + dt * input.damage_rate) / (1.0 + dt * input.repair_rate);
    return result;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
static int select_transformation(const gpu_transformation_cell& cell, const double* rates,
                                 double dt, unsigned int seed, std::uint64_t step)
{
    for (auto rate = cell.first_rate; rate < cell.end_rate; ++rate)
    {
        const auto type = rate - cell.first_rate;
        if (cell_random(seed, step, cell.id, 8, type) <= rates[rate] * dt)
            return static_cast<int>(type);
    }
    return -1;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
static gpu_lifecycle_result evaluate_lifecycle(const gpu_lifecycle_cell& cell, const gpu_cycle_link* links,
                                               const gpu_death_choice* deaths, double dt, unsigned int seed,
                                               std::uint64_t step)
{
    auto phase = cell.current_phase;
    auto rupture = cell.rupture_volume;
    gpu_lifecycle_result result{0.0, -1, -1, false, false};
    for (auto i = cell.first_death; i < cell.end_death; ++i)
    {
        const auto model = i - cell.first_death;
        if (cell_random(seed, step, cell.id, 2, model) < deaths[i].rate * dt)
        {
            result.death_model = static_cast<int>(model);
            phase = deaths[i].initial_phase;
            rupture = cell.total_volume * deaths[i].relative_rupture;
            break;
        }
    }
    result.elapsed = phase.elapsed + dt;
    for (auto i = phase.first_link; i < phase.end_link; ++i)
    {
        const auto& link = links[i];
        if (link.waits_for_rupture && cell.total_volume < rupture)
            continue;
        const auto transition = link.fixed_duration
            ? result.elapsed > (1.0 / link.rate) - 0.5 * dt
            : cell_random(seed, step, cell.id, 3, i - phase.first_link) < link.rate * dt;
        if (!transition)
            continue;
        result.divide = phase.divide;
        result.remove = phase.remove;
        if (!result.remove)
        {
            result.destination = link.destination;
            result.elapsed = 0.0;
        }
        break;
    }
    return result;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
static unsigned long long claim_key(unsigned int id, bool fusion)
{
    return 2ULL * id + static_cast<unsigned int>(fusion);
}

#if defined(__CUDACC__)
__host__ __device__
#endif
static void filter_interaction_claims(gpu_interaction_result& result, unsigned int id,
                                       const unsigned long long* claimed)
{
    if (result.ingest != gpu_no_contact && claimed[result.ingest] != claim_key(id, false))
        result.ingest = gpu_no_contact;
    if (result.fuse != gpu_no_contact && claimed[result.fuse] != claim_key(id, true))
        result.fuse = gpu_no_contact;
}
} // namespace BioFVM
