#pragma once

#include "simulation/mechanics/plate/parameters.h"
#include "simulation/primitives/stochastic/draw.h"
#include "simulation/primitives/stochastic/two_state.h"

namespace BioFVM
{
struct basal_fiber_state
{
    unsigned char assembled{};

    PC_HOST_DEVICE static basal_fiber_state seed(const fiber_turnover_parameters& p, bool attached)
    {
        return {attached && p.initially_assembled};
    }

    PC_HOST_DEVICE real fraction(const fiber_turnover_parameters& p) const
    {
        return assembled ? real(1) : p.resting_fraction;
    }

    PC_HOST_DEVICE void advance(const fiber_turnover_parameters& p, real dt, unsigned int seed,
                                std::uint64_t epoch, std::uint64_t id)
    {
        const auto probability = assembled
            ? primitives::switch_probability(p.disassembly_per_min, p.assembly_per_min, dt)
            : primitives::switch_probability(p.assembly_per_min, p.disassembly_per_min, dt);
        if (primitives::event_occurs(probability, seed, epoch, id, 0x46494252u, 0))
            assembled = !assembled;
    }
};
}
