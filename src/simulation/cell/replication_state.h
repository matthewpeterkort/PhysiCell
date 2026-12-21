#pragma once

#include "chemistry_parameters.h"
#include "gpu/host_device.h"

#include <cmath>

namespace BioFVM
{
// Local to one diffusion step. Return only what left the free pool and
// compensate its rounding error on the next withdrawal from that pool.
struct replication_withdrawal
{
    real error{};

    PC_HOST_DEVICE real take(real& pool, real request)
    {
        if (!(request > 0))
            return 0;
        const auto before = pool;
        const real debit = fmin(before, fmax(real(0), request + error));
        pool -= debit;
        const auto taken = before - pool;
        error += request - taken;
        return taken;
    }
};

struct replication_withdrawals
{
    replication_withdrawal nucleotide, analog;
};

struct replication_state
{
    real incorporated{}, analog_incorporated{}, progress{}, stress{}, death_hazard{};
    bool arrested{};

    static PC_HOST_DEVICE replication_state seed(const replication_parameters& parameters, unsigned int phase)
    {
        replication_state state{};
        if (phase == parameters.phase)
            state.progress = parameters.initial_progress * parameters.target;
        state.stress = parameters.initial_stress;
        state.arrested = parameters.arrest > 0 && state.stress >= parameters.arrest;
        return state;
    }

    PC_HOST_DEVICE replication_increment synthesize(const replication_parameters& p, real& nucleotide,
                                                    real* analog, real dt, replication_withdrawals& step)
    {
        const auto attempts = p.rate * dt;
        const auto remaining = p.target - progress;
        const auto competition = analog ? *analog * p.analog_weight : real(0);
        const auto analog_fraction = competition > 0 ? real(1) / (real(1) + nucleotide / competition) : real(0);
        const auto normal_requested = attempts * (1 - analog_fraction);
        const real available = fmin(remaining, fmin(nucleotide, normal_requested));
        const bool completed = available >= remaining;
        // Stop both withdrawals as soon as the last normal site is filled.
        const auto demand = completed ? attempts * (remaining / normal_requested) : attempts;
        const real alternative = analog ? fmin(*analog, demand * analog_fraction) : real(0);
        const auto normal = step.nucleotide.take(nucleotide, available);
        const auto bound = analog ? step.analog.take(*analog, alternative) : real(0);
        progress = completed && normal > 0 ? p.target : real(fmin(p.target, progress + normal));
        incorporated += normal;
        analog_incorporated += bound;
        // Rounding is not a shortage of substrate.
        return {normal, bound, real(fmax(real(0), demand - available - alternative))};
    }

    PC_HOST_DEVICE bool advance_stress(const replication_parameters& p, replication_increment dna, real dt)
    {
        const auto initial = stress;
        const auto added = dna.analog * p.analog_stress + dna.shortage * p.shortage_stress;
        stress = (initial + added) / (1 + dt * p.repair);
        if (p.arrest > 0)
            arrested = arrested ? stress > p.recovery : stress >= p.arrest;
        death_hazard += (initial * real(0.5) + stress * real(0.5)) * dt * p.death_rate;
        return std::isfinite(incorporated) && std::isfinite(analog_incorporated) &&
               std::isfinite(stress) && std::isfinite(death_hazard);
    }

    PC_HOST_DEVICE void start_round()
    {
        progress = 0;
    }

    PC_HOST_DEVICE real consume_hazard()
    {
        const auto result = death_hazard;
        death_hazard = 0;
        return result;
    }

    PC_HOST_DEVICE bool blocks_exit(const replication_parameters& parameters) const
    {
        return progress < parameters.target || arrested;
    }

    PC_HOST_DEVICE void split()
    {
        incorporated *= real(0.5);
        analog_incorporated *= real(0.5);
        start_round();
        death_hazard = 0;
    }
};

}
