#pragma once

#include "simulation/primitives/stochastic/binomial.h"
#include "simulation/cell/fate/mitosis/parameters.h"
#include "simulation/cell/types.h"
#include "simulation/primitives/stochastic/draw.h"

namespace BioFVM
{
// U is unattached, M is merotelic, and the remaining fraction is correctly attached.
// Both attached states lose contact at the same rate. Correction moves M to correct.
struct spindle_interval
{
    double released{}, still_free{}, still_wrong{}, wrong_from_free{}, wrong_from_bound{};

    PC_HOST_DEVICE static double exposure(double rate, double dt)
    {
        return rate > 0 ? -::expm1(-rate * dt) / rate : dt;
    }

    PC_HOST_DEVICE static spindle_interval integrate(double on, double off, double error,
                                                      double correction, double dt)
    {
        const double a = on + off, b = off + correction;
        const double remaining = ::exp(-b * dt);
        if (!a) return {0, 1, remaining, 0, 0};
        const double unbound = off / a;
        const double relaxation = ::exp(-::fmin(a, b) * dt) * exposure(::fabs(a - b), dt);
        const double steady = exposure(b, dt);
        const double wrong = on * error;
        // Integrate dM/dt = on * error * U(t) - b * M(t), including equal rates.
        const double from_bound = wrong * unbound * (steady - relaxation);
        const double from_free = wrong * (unbound * steady + (on / a) * relaxation);
        return {off * exposure(a, dt), unbound + (on / a) * ::exp(-a * dt),
                remaining, from_free, from_bound};
    }
};

enum class mitotic_outcome : unsigned int { none, equal, missegregation, failed_cleavage, slippage };

struct mitotic_progression
{
    // One unit represents an equally sized group in the unreplicated genome.
    unsigned int units{}, unattached{}, merotelic{}, errors{}, daughter_units{};
    mitotic_outcome outcome{};
    real failure{};

    PC_HOST_DEVICE void enter(const mitosis_parameters& p)
    {
        unattached = units;
        merotelic = 0;
        failure = p.failure;
    }

    PC_HOST_DEVICE static mitotic_progression seed(const mitosis_parameters& p, unsigned int phase)
    {
        mitotic_progression state;
        state.units = p.reference_units;
        if (phase == p.phase) state.enter(p);
        return state;
    }

    PC_HOST_DEVICE real imbalance(const mitosis_parameters& p) const
    {
        return units > p.reference_units ? real(units - p.reference_units) : real(p.reference_units - units);
    }

    PC_HOST_DEVICE real target(const mitosis_parameters& p, real reference) const
    {
        return !p.enabled() || units == p.reference_units ? reference :
               real(double(reference) * units / p.reference_units);
    }

    PC_HOST_DEVICE bool advance(const spindle_interval& interval, real cleavage_failure,
                                unsigned int seed, std::uint64_t event, gpu_cell_id cell)
    {
        if (unattached + merotelic > units || !std::isfinite(cleavage_failure) ||
            !std::isfinite(interval.wrong_from_free + interval.wrong_from_bound))
            return false;
        failure = cleavage_failure;
        unsigned int free = 0, wrong = 0;
        const auto sample = [&](unsigned int count, double p_free, double p_wrong, unsigned int group) {
            if (!count) return;
            const auto released = static_cast<unsigned int>(cell_binomial(count, real(p_free), seed, event, cell, 171, group));
            free += released;
            const auto attached = count - released;
            if (attached && p_free < 1)
                wrong += static_cast<unsigned int>(cell_binomial(attached, real(p_wrong / (1 - p_free)),
                                                                 seed, event, cell, 172, group));
        };
        sample(unattached, interval.still_free, interval.wrong_from_free, 0);
        sample(merotelic, interval.released, interval.wrong_from_bound + interval.still_wrong, 1);
        sample(units - unattached - merotelic, interval.released, interval.wrong_from_bound, 2);
        unattached = free;
        merotelic = wrong;
        return true;
    }

    // Called only at a live division-phase exit, after the competing death decision.
    PC_HOST_DEVICE bool resolve(const mitosis_parameters& p, unsigned int seed, std::uint64_t event, gpu_cell_id cell)
    {
        if (!units || units > (1U << 23)) return false;
        errors = daughter_units = 0;
        if (unattached || primitives::event_occurs(failure, seed, event, cell, 173, 0))
        {
            outcome = unattached ? mitotic_outcome::slippage : mitotic_outcome::failed_cleavage;
            units *= 2;
        }
        else
        {
            errors = static_cast<unsigned int>(cell_binomial(merotelic, p.nondisjunction, seed, event, cell, 174, 0));
            const auto gains = static_cast<unsigned int>(cell_binomial(errors, p.daughter_gain, seed, event, cell, 175, 0));
            daughter_units = units - errors + 2 * gains;
            outcome = errors ? mitotic_outcome::missegregation : mitotic_outcome::equal;
        }
        unattached = merotelic = 0;
        return true;
    }

    PC_HOST_DEVICE bool divides() const
    {
        return outcome == mitotic_outcome::equal || outcome == mitotic_outcome::missegregation;
    }

    PC_HOST_DEVICE real split(mitotic_progression& daughter)
    {
        const auto total = 2 * units;
        daughter = *this;
        daughter.units = daughter_units;
        units = total - daughter_units;
        daughter_units = daughter.daughter_units = 0;
        return real(daughter.units) / real(total);
    }
};
} // namespace BioFVM
