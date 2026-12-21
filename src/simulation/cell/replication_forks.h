#pragma once

#include "replication_state.h"

namespace BioFVM
{
// The first initiation is discrete. Subsequent site counts are cohort means.
// An origin creates two forks. A restart changes state without creating one.
struct replication_forks
{
    real phosphorylated{}, fired{}, active{}, stalled{}, restarted{}, collapsed{}, completed{};
    real unresolved_bp{}, inherited_bp{}, repaired_bp{};
    double initiation_remaining{}, firing_time{-1}, synthesis_time{-1};

    static PC_HOST_DEVICE replication_forks seed(const fork_parameters& p, bool in_s)
    {
        replication_forks state;
        state.phosphorylated = p.initial_phosphorylated;
        if (in_s)
        {
            state.fired = p.initial_fired;
            state.active = 2 * state.fired;
        }
        return state;
    }

    PC_HOST_DEVICE real inherited_loci(const fork_parameters& p) const
    {
        return p.bp_per_collapse > 0 ? inherited_bp / p.bp_per_collapse : 0;
    }

    PC_HOST_DEVICE real available_target(const fork_parameters& p, const replication_parameters& r) const
    {
        return fmax(real(0), r.target - unresolved_bp * p.fmol_per_bp);
    }

    PC_HOST_DEVICE void fill_gaps(const fork_parameters& p, replication_state& dna, real& nucleotide,
                                  real dt, replication_withdrawal& withdrawal)
    {
        if (!(inherited_bp > 0 && p.fill_speed > 0))
            return;
        const real requested = fmin(inherited_bp, p.fill_speed * dt) * p.fmol_per_bp;
        const auto enough = nucleotide >= requested && inherited_bp <= p.fill_speed * dt;
        const real amount = withdrawal.take(nucleotide, fmin(nucleotide, requested));
        dna.incorporated += amount;
        const real filled = enough && amount > 0 ? inherited_bp : real(fmin(inherited_bp, amount / p.fmol_per_bp));
        repaired_bp += filled;
        inherited_bp -= filled;
    }

    // The phosphorylated fraction is an occupancy of unfired, licensed MCM.
    // Integrate its linear reversible kinetics for constant kinase activity.
    PC_HOST_DEVICE real firing_rate(const fork_parameters& p, const real* pools, real inverse_volume, real dt)
    {
        real rate = p.late == no_chemical_index ? 0 : p.late_rate * pools[p.late] * inverse_volume;
        if (p.early != no_chemical_index)
        {
            const auto forward = p.phosphorylate * pools[p.licensing] * inverse_volume;
            const auto total = forward + p.dephosphorylate;
            const auto before = phosphorylated;
            if (total > 0)
                phosphorylated += (forward / total - before) * -expm1(-total * dt);
            rate += p.early_rate * pools[p.early] * inverse_volume * ((before + phosphorylated) * real(0.5));
        }
        return rate;
    }

    PC_HOST_DEVICE void arm(double draw) { initiation_remaining = -log(draw); }

    PC_HOST_DEVICE bool initiate(const fork_parameters& p, real rate, real dt, double time)
    {
        if (firing_time >= 0 || inherited_bp > 0 || !(rate > 0))
            return false;
        const auto total = double(rate) * p.origins;
        if (initiation_remaining > total * dt)
        {
            initiation_remaining -= total * dt;
            return false;
        }
        firing_time = time + initiation_remaining / total;
        fired = 1;
        active = 2;
        return true;
    }

    PC_HOST_DEVICE void finish()
    {
        completed += active + stalled;
        active = stalled = 0;
    }

    PC_HOST_DEVICE replication_increment elongate(const fork_parameters& p, const replication_parameters& r,
                                                   replication_state& dna, real& nucleotide, real* analog,
                                                   real rate, real dt, double time, replication_withdrawals& step)
    {
        replication_increment change{};
        const real remaining = available_target(p, r) - dna.progress;
        if (remaining <= 0)
        {
            finish();
            return change;
        }
        const real new_origins = (p.origins - fired) * -expm1(-rate * dt);
        fired += new_origins;
        active += 2 * new_origins;
        const real request = fmin(remaining, active * p.speed * dt * p.fmol_per_bp);
        const real competitor = analog ? *analog * r.analog_weight : real(0);
        const real fraction = competitor > 0 ? real(1) / (real(1) + nucleotide / competitor) : real(0);
        const real alternative = analog ? fmin(*analog, request * fraction) : real(0);
        const real normal = fmin(nucleotide, request - alternative);
        change.synthesized = step.nucleotide.take(nucleotide, normal);
        change.analog = analog ? step.analog.take(*analog, alternative) : real(0);
        change.shortage = fmax(real(0), request - normal - alternative);
        const auto amount = change.synthesized + change.analog;
        dna.incorporated += change.synthesized;
        dna.analog_incorporated += change.analog;
        if (amount > 0 && synthesis_time < 0)
            synthesis_time = time + dt;
        dna.progress = fmin(available_target(p, r), dna.progress + amount);
        if (dna.progress >= available_target(p, r))
        {
            finish();
            return change;
        }

        // Competing first-order exits apply to the pre-existing stalled cohort.
        // Independently marked incorporations follow Poisson thinning per fork.
        const auto total = p.restart + p.collapse;
        const real leaving = stalled * -expm1(-total * dt);
        const real resumed = total > 0 ? leaving * (p.restart / total) : real(0);
        const real stalled_now = active > 0 ? active * -expm1(-p.stall * dt -
            p.stall_per_analog * change.analog * real(molecules_per_fmol) / active) : real(0);
        change.collapsed = leaving - resumed;
        restarted += resumed;
        collapsed += change.collapsed;
        active = (active - stalled_now) + resumed;
        stalled = (stalled - leaving) + stalled_now;
        if (change.collapsed > 0)
        {
            const auto newly_missing = change.collapsed * p.bp_per_collapse;
            const real remaining_bp = (available_target(p, r) - dna.progress) / p.fmol_per_bp;
            unresolved_bp += fmin(remaining_bp, newly_missing);
            if (newly_missing >= remaining_bp)
            {
                unresolved_bp = (r.target - dna.progress) / p.fmol_per_bp;
                finish();
            }
        }
        return change;
    }

    PC_HOST_DEVICE bool blocks_exit(const fork_parameters& p, const replication_parameters& r,
                                    const replication_state& dna) const
    {
        // Test the two material contributions together to avoid a subtraction
        // cancellation when the final tract is carried through mitosis.
        return dna.arrested || (dna.progress < r.target &&
            (unresolved_bp == 0 || unresolved_bp < (r.target - dna.progress) / p.fmol_per_bp));
    }

    PC_HOST_DEVICE replication_forks split(const fork_parameters& p, bool reverse)
    {
        const auto missing = inherited_bp + unresolved_bp;
        const auto fraction = reverse ? real(1) - p.daughter_fraction : p.daughter_fraction;
        auto sister = seed(p, false);
        *this = sister;
        sister.inherited_bp = missing * fraction;
        inherited_bp = missing - sister.inherited_bp;
        return sister;
    }

    PC_HOST_DEVICE bool finite() const
    {
        return std::isfinite(phosphorylated) && std::isfinite(fired) && std::isfinite(active) &&
               std::isfinite(stalled) && std::isfinite(restarted) && std::isfinite(collapsed) &&
               std::isfinite(unresolved_bp) && std::isfinite(inherited_bp) && std::isfinite(repaired_bp);
    }
};
}
