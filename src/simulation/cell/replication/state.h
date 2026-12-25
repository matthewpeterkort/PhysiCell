#pragma once

#include "simulation/cell/replication/parameters.h"
#include "simulation/primitives/reactions/term.h"
#include "gpu/host_device.h"

#include <cmath>

namespace BioFVM
{
// Return only what left the free pool. Carry rounding error to the next debit.
using chemical_term = primitives::StoichiometricTerm;

struct replication_withdrawal
{
    real error{};

    PC_HOST_DEVICE real take(real& pool, real request, real copied = 0)
    {
        if (!(request > 0))
            return 0;
        const auto before = pool;
        real debit = fmax(real(0), request + error);
        // Round the transfer on the coarser of the two balances. Otherwise
        // small debits can empty the supply before the copy reaches its target.
        if (copied > before && request < before)
            debit = (copied + debit) - copied;
        pool -= fmin(before, debit);
        const auto taken = before - pool;
        error += request - taken;
        return taken;
    }
};

// Each term specifies an internal column and the fmol required for a
// complete template. No sequence or per-cell bound amounts are stored.
struct template_nucleotides
{
    const chemical_term* terms{};
    real* pools{};
    real* closing{};
    unsigned int count{};
    real target{};

    PC_HOST_DEVICE real capacity(real request, real remaining) const
    {
        if (!count || !(request > 0))
            return request;
        const real fraction = remaining / target;
        for (unsigned int i = 0; i < count; ++i)
        {
            const auto& term = terms[i];
            const auto available = pools[term.species.value];
            if (!(available > 0))
                return 0;
            if (available < fraction * term.coefficient)
                request = fmin(request, (available / term.coefficient) * target);
        }
        return request;
    }

    PC_HOST_DEVICE bool pay(real length, real remaining, real next) const
    {
        const real tract = length / target;
        const real from = remaining / target;
        const real to = next / target;
        for (unsigned int i = 0; i < count; ++i)
        {
            const auto& term = terms[i];
            const auto before = pools[term.species.value];
            // With exact supply keep the free balance equal to the amount
            // still owed. Otherwise preserve free + copied at working precision.
            const real due = from * term.coefficient;
            const real future = to * term.coefficient;
            // Round each bound amount before adding or subtracting it so FMA
            // contraction cannot change the balance across successive steps.
            const volatile real previous = (tract - from) * term.coefficient;
            const volatile real bound = (tract - to) * term.coefficient;
            const real total = before + previous;
            if (next == 0 && before < due)
                return false;
            if (before <= due)
                closing[i] = fmax(real(0), future - (due - before));
            else
                closing[i] = fmax(real(0), total - bound);
            if (closing[i] >= before)
            {
                // The last debit may already be present in the rounded total.
                // Never credit a whole round that cannot move the free pool.
                if (next > 0 || total <= before || before + bound != total)
                    return false;
                closing[i] = before;
            }
        }
        // Commit only after every pool can pay its share.
        for (unsigned int i = 0; i < count; ++i)
            pools[terms[i].species.value] = closing[i];
        return true;
    }
};

struct replication_roundoff
{
    replication_withdrawal nucleotide, analog;
};

struct replication_withdrawals : replication_roundoff
{
    template_nucleotides additional{};

    PC_HOST_DEVICE replication_increment copy(real& pool, real* competitor, real normal, real alternative,
                                                real progress, real target)
    {
        auto remaining = pool;
        auto other = competitor ? *competitor : real(0);
        auto primary = nucleotide;
        auto substitute = analog;
        const real taken = primary.take(remaining, normal, progress);
        const real bound = competitor ? substitute.take(other, alternative) : real(0);
        if (additional.count && taken + bound > 0)
        {
            const real owed = target - progress;
            const bool last = normal + alternative == owed && (normal == 0 || taken > 0) &&
                              (alternative == 0 || bound > 0);
            const real next = last ? real(0) : real(fmax(real(0), target - (progress + (taken + bound))));
            if (!additional.pay(target, owed, next))
                return {};
        }
        pool = remaining;
        nucleotide = primary;
        if (competitor)
        {
            *competitor = other;
            analog = substitute;
        }
        return {taken, bound};
    }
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
        // An earlier rounded debit changes how much of this substep is
        // needed. It cannot substitute for an unavailable nucleotide.
        const real outstanding = fmax(real(0), remaining - step.nucleotide.error);
        const bool completed = nucleotide >= remaining && normal_requested > 0 && normal_requested >= outstanding;
        const real available = completed ? remaining : fmin(remaining, fmin(nucleotide, normal_requested));
        const auto demand = completed ? attempts * (outstanding / normal_requested) : attempts;
        if (completed)
            step.nucleotide.error = 0;
        const real alternative = analog ? fmin(*analog, demand * analog_fraction) : real(0);
        const auto normal = step.nucleotide.take(nucleotide, available);
        const auto bound = analog ? step.analog.take(*analog, alternative) : real(0);
        if (!nucleotide) step.nucleotide.error = 0;
        if (analog && !*analog) step.analog.error = 0;
        progress = completed && normal > 0 ? p.target : real(fmin(p.target, progress + normal));
        incorporated += normal;
        analog_incorporated += bound;
        // Rounding is not a shortage of substrate.
        const auto shortage = completed ? real(0) : real(fmax(real(0), demand - available - alternative));
        return {normal, bound, shortage};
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

    PC_HOST_DEVICE void segregate(replication_state& daughter, real daughter_share)
    {
        daughter = *this;
        daughter.incorporated *= daughter_share;
        daughter.analog_incorporated *= daughter_share;
        incorporated -= daughter.incorporated;
        analog_incorporated -= daughter.analog_incorporated;
        progress = daughter.progress = 0;
        death_hazard = daughter.death_hazard = 0;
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
