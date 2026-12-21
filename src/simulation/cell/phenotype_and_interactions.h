#pragma once

#include "gpu/host_device.h"

#include "simulation/cell.h"
#include "simulation/cell/biology_updates.h"
#include "simulation/cell/phase_duration.h"
#include "random.h"

#include <cmath>
#include <cstdint>

namespace BioFVM
{
PC_HOST_DEVICE
static gpu_phenotype_output update_phenotype_values(const gpu_phenotype_input& input, real dt,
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

template<class ReadRate>
PC_HOST_DEVICE
static int select_transformation_with_rates(const gpu_transformation_cell& cell, real dt,
                                            unsigned int seed, std::uint64_t step, ReadRate read_rate)
{
    for (auto rate = cell.first_rate; rate < cell.end_rate; ++rate)
    {
        const auto type = rate - cell.first_rate;
        if (event_occurs(read_rate(rate) * dt, seed, step, cell.id, 8, type, true))
            return static_cast<int>(type);
    }
    return -1;
}

PC_HOST_DEVICE
static int select_transformation(const gpu_transformation_cell& cell, const real* rates,
                                 real dt, unsigned int seed, std::uint64_t step)
{
    return select_transformation_with_rates(cell, dt, seed, step, [&](unsigned int i) { return rates[i]; });
}

struct live_cycle_control
{
    unsigned int blocked_link = ~0u, committed_link = ~0u, stress_death_model = ~0u;
    real stress_hazard{};
    unsigned int forced_death = ~0u;
};

template<bool modulated = false>
PC_HOST_DEVICE
static gpu_lifecycle_result evaluate_lifecycle(const gpu_lifecycle_cell& cell, const gpu_cycle_link* links,
                                               const gpu_death_choice* deaths, real dt, unsigned int seed,
                                               std::uint64_t step, real cycle_multiplier = 1,
                                               const real* cycle_entry_rate = nullptr,
                                               live_cycle_control control = {})
{
    auto phase = cell.current_phase;
    auto rupture = cell.rupture_volume;
    gpu_lifecycle_result result{0.0, -1, -1, false, false};
    for (auto i = cell.first_death; i < cell.end_death; ++i)
    {
        const auto model = i - cell.first_death;
        if (control.forced_death != ~0u && model != control.forced_death)
            continue;
        auto probability = deaths[i].rate * dt;
        if (model == control.stress_death_model && control.stress_hazard > 0 && probability < 1)
            probability += (1 - probability) * -expm1(-control.stress_hazard);
        if (model == control.forced_death || event_occurs(probability, seed, step, cell.id, 2, model))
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
        if ((result.death_model < 0 && i == control.blocked_link) ||
            (link.waits_for_rupture && cell.total_volume < rupture))
            continue;
        auto rate = link.rate;
        if (cycle_entry_rate && result.death_model < 0 && i == phase.first_link)
            rate = *cycle_entry_rate;
        if constexpr (modulated)
            if (cell.first_death != cell.end_death && result.death_model < 0)
                rate *= cycle_multiplier;
        const bool committed = result.death_model < 0 && i == control.committed_link;
        const auto transition = committed || (link.fixed_duration
            ? result.elapsed > (real(1) / rate) - real(0.5) * dt
            : event_occurs(phase_exit_probability(phase.elapsed, dt, rate, link.erlang_stages),
                           seed, step, cell.id, 3, i - phase.first_link));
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

PC_HOST_DEVICE
static void filter_interaction_claims(gpu_interaction_result& result, gpu_cell_id id,
                                       const unsigned long long* claimed)
{
    if (result.ingest != gpu_no_contact && claimed[result.ingest] != id)
        result.ingest = gpu_no_contact;
    // If one actor claims a target twice, ingestion takes precedence.
    if (result.fuse != gpu_no_contact && (result.fuse == result.ingest || claimed[result.fuse] != id))
        result.fuse = gpu_no_contact;
}
} // namespace BioFVM
