#pragma once

#include "simulation/cell/types.h"
#include "simulation/cell/fate/cycle/response.h"
#include "simulation/primitives/time/phase_duration.h"
#include "simulation/mechanics/motion/directions.h"
#include <cmath>
#include <cstdint>

namespace BioFVM
{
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
}
