#pragma once

#include "simulation/cell/replication/forks/response.h"

namespace BioFVM
{
struct fork_exit_modulation
{
    real restart{1}, collapse{1};
};

struct dormant_origin_step
{
    real rate{};
    real* fired{};
};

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
                                  real dt, replication_withdrawals& step, const fork_response_step& response = {})
    {
        if (!(inherited_bp > 0 && p.fill_speed > 0))
            return;
        // Fractional collapsed cohorts can leave less than one float spacing
        // of free nucleotide to pay. Keep that debit with the other repair balances.
        if (response.state)
        {
            repaired_bp += response.fill(p, inherited_bp, p.fill_speed * dt, dna, nucleotide, step, true);
            return;
        }
        const real requested = fmin(inherited_bp, p.fill_speed * dt) * p.fmol_per_bp;
        const real remaining = inherited_bp * p.fmol_per_bp;
        const auto supported = step.additional.capacity(fmin(nucleotide, requested), remaining);
        const auto enough = supported >= requested && inherited_bp <= p.fill_speed * dt;
        const real amount = step.copy(nucleotide, nullptr, supported, 0, 0, remaining).synthesized;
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

    PC_HOST_DEVICE bool initiate(real licensed, real rate, real dt, double time)
    {
        if (firing_time >= 0 || inherited_bp > 0 || !(rate > 0) || licensed < 1)
            return false;
        const auto total = double(rate) * licensed;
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
        // A restart does not create a new front. Close the count from the
        // origins rather than accumulating rounding error over many releases.
        completed = fmax(real(0), 2 * fired - collapsed);
        active = stalled = 0;
    }

    PC_HOST_DEVICE void recycle(const fork_parameters& p, real licensed, real firing_fraction,
                                 real copied_fraction)
    {
        // Only turn over factors that new starts could actually use. When
        // there is spare capacity the current fronts can finish the template,
        // even if the kinase switches off before all licensed sites fire.
        const auto free = fmax(real(0), p.max_concurrent_forks - active - stalled);
        const auto demand = fmax(real(0), 2 * (licensed - fired) * firing_fraction - free);
        const auto released = fmin(fmin(active, demand), 2 * licensed * copied_fraction);
        active -= released;
        completed += released;
    }

    PC_HOST_DEVICE replication_increment elongate(const fork_parameters& p, const replication_parameters& r,
                                                   replication_state& dna, real& nucleotide, real* analog,
                                                   real licensed, real rate, real dt, double time, replication_withdrawals& step,
                                                   fork_exit_modulation modulation = {},
                                                   fork_recovery_state* recovery = nullptr, fork_recovery_step repair = {},
                                                   dormant_origin_step dormant = {}, fork_response_step response = {})
    {
        replication_increment change{};
        auto* label = repair.label;
        if (label && time <= p.label_at_min && p.label_at_min < time + dt)
            label->pulse(active);
        if (label && !label->labeled) label = repair.label = nullptr;
        auto* extra = response.state;
        response.cut_this_step = &change.cleaved;
        real target = available_target(p, r);
        const auto& enzyme = p.polymerase;
        const real stock = enzyme.enabled() ? response.pools[enzyme.enzyme] : 0;
        real completed_tracts{}, capacity = active * p.speed * dt;
        real spent{}, masked{};
        if (extra)
        {
            response.balance = &recovery->residual;
            if (p.delayed && extra->pending > 0)
                masked = response.mask(p, dna, nucleotide, dt, target, step, repair);
            if (enzyme.enabled() && extra->resected > 0)
                capacity = polymerase_flux::compete(p, active, stock, response.inverse_volume, nucleotide, 0).bp_per_min * dt;
            const real opening_capacity = capacity;
            const real paid = masked * p.primary_per_nt + response.synthesize(p, dna, nucleotide, target, dt, step, capacity, completed_tracts);
            change.synthesized = paid;
            if (paid > 0 && synthesis_time < 0) synthesis_time = time + dt;
            spent = fmax(real(0), opening_capacity - capacity);
            target -= extra->debt() * p.fmol_per_bp;
        }
        const real remaining = extra ? real(fmax(0.0, double(available_target(p, r)) - double(extra->debt()) * p.fmol_per_bp -
                                                    dna.progress - extra->progress_low)) : target - dna.progress;
        if (remaining <= 0 && (!extra || !extra->resected))
        {
            if (extra)
            {
                extra->bypasses += completed_tracts;
                extra->engaged -= completed_tracts;
                response.close(p);
                repair_balance::store(dna.progress, extra->progress_low,
                    fmax(0.0, double(available_target(p, r)) - double(extra->debt()) * p.fmol_per_bp));
            }
            finish();
            if (recovery)
                recovery->finish();
            return change;
        }
        real firing_fraction = -expm1(-rate * dt);
        real new_origins = fmax(real(0), licensed - fired) * firing_fraction;
        if (p.max_concurrent_forks > 0)
        {
            // Each bidirectional start binds two factors. Stalled forks retain theirs.
            const auto free = fmax(real(0), p.max_concurrent_forks - active - stalled);
            new_origins = fmin(new_origins, free * real(0.5));
        }
        // Local starts use spare licenses and unoccupied fork factors only.
        // An old stall remains blocked until its own repair or collapse.
        if (dormant.fired && dormant.rate > 0 && stalled > 0)
        {
            const real unused = fmax(real(0), licensed - fired - new_origins);
            const real nearby = fmin(unused, stalled * p.dormant_origins.sites_per_stalled_fork);
            const real requested = nearby * -expm1(-dormant.rate * dt);
            const real spare = p.max_concurrent_forks > 0 ?
                fmax(real(0), (p.max_concurrent_forks - active - stalled) * real(0.5) - new_origins) : unused;
            const real starts = fmin(spare, requested);
            *dormant.fired += starts;
            new_origins += starts;
            if (licensed > fired)
                firing_fraction = fmin(real(1), firing_fraction + requested / (licensed - fired));
        }
        if (label) label->new_origins += new_origins;
        fired += new_origins;
        active += 2 * new_origins;
        polymerase_flux flux{};
        if (enzyme.enabled())
            flux = polymerase_flux::compete(p, active, stock, response.inverse_volume, nucleotide, *analog);
        else
        {
            const real competitor = analog ? *analog * r.analog_weight : real(0);
            flux = {active * p.speed, competitor > 0 ? real(1) / (real(1) + nucleotide / competitor) : real(0)};
        }
        real request = fmin(remaining, fmax(real(0), flux.bp_per_min * dt - spent) * p.fmol_per_bp);
        const real fraction = flux.analog_fraction;
        // The mean distance to the first terminating incorporation truncates
        // the attempted tract. The effective legacy law leaves it intact.
        if (p.primary_per_nt > 0 && active > 0 && fraction > 0 && request > 0)
        {
            const real hazard = real(request * fraction * p.stall_per_analog * molecules_per_fmol / active);
            if (hazard > 0) request *= -expm1(-hazard) / hazard;
        }
        const real supported = step.additional.capacity(request, remaining);
        real supplied{};
        if (recovery)
        {
            const real demand = fmin(remaining,
                (active + recovery->shortage + recovery->analog_blocked) * p.speed * dt * p.fmol_per_bp);
            if (demand > 0)
                supplied = step.additional.capacity(fmin(demand, nucleotide), remaining) / demand;
        }
        const real alternative = analog ? fmin(*analog, supported * fraction) : real(0);
        const real normal = fmin(nucleotide, supported - alternative);
        const real extra_synthesis = change.synthesized;
        change = extra ? response.copy(dna, nucleotide, analog, normal, alternative, step.additional) :
                         step.copy(nucleotide, analog, normal, alternative, dna.progress, target);
        change.shortage = fmax(real(0), request - normal - alternative);
        const auto amount = change.synthesized + change.analog;
        if (!extra)
        {
            dna.incorporated += change.synthesized;
            dna.analog_incorporated += change.analog;
        }
        if (extra)
        {
            extra->nascent += change.synthesized;
            extra->nascent_analog += change.analog;
            extra->ordinary_bp += amount / p.fmol_per_bp;
            change.synthesized += extra_synthesis;
        }
        if (amount > 0 && synthesis_time < 0)
            synthesis_time = time + dt;
        // A fully supplied final request may round down by less than one
        // representable pool debit. Require a real withdrawal from every
        // requested pool. The material ledger always uses actual amounts.
        const bool last = supported == remaining && normal == supported - alternative &&
            (normal == 0 || change.synthesized > 0) && (alternative == 0 || change.analog > 0);
        if (!extra) dna.progress = last ? target : fmin(target, dna.progress + amount);
        if (extra && !extra->resected && amount >= remaining)
            repair_balance::store(dna.progress, extra->progress_low,
                fmax(0.0, double(available_target(p, r)) - double(extra->debt()) * p.fmol_per_bp));
        if (extra ? !extra->resected && amount >= remaining : dna.progress >= target)
        {
            if (extra)
            {
                extra->bypasses += completed_tracts;
                extra->engaged -= completed_tracts;
                response.close(p);
            }
            finish();
            if (recovery)
                recovery->finish();
            return change;
        }
        if (p.max_concurrent_forks > 0 && amount > 0)
        {
            const auto before = active;
            recycle(p, licensed, firing_fraction, amount / r.target);
            if (label) label->retire(before - active, before);
        }

        // Competing first-order exits apply to the pre-existing stalled cohort.
        // Independently marked incorporations follow Poisson thinning per fork.
        const auto restart = p.restart * modulation.restart;
        const auto collapse = p.collapse * modulation.collapse;
        const auto other = recovery ? fmax(real(0), stalled - recovery->shortage - recovery->analog_blocked - (extra ? response.waiting() : 0)) : stalled;
        if (response.handoff)
            response.spare_polymerases = real(fmax(0.0, stock * molecules_per_fmol - active));
        auto exits = extra ? fork_exits{} : fork_exits::competing(other, restart, collapse, dt);
        fork_label::population opening{};
        if (label)
        {
            opening = label->moving;
            label->moving = {};
            label->exit(label->basal, other, exits.restarted, exits.collapsed);
        }
        real stalled_now = active > 0 ? active * -expm1(-p.stall * dt -
            p.stall_per_analog * change.analog * real(molecules_per_fmol) / active) : real(0);
        if (recovery)
        {
            const auto recovered = extra ?
                response.transitions(p, *recovery, repair, other, restart, collapse, supplied, dt, dna,
                                     nucleotide, fmax(real(0), remaining - amount) / p.fmol_per_bp, completed_tracts) :
                recovery->recover(p.recovery, repair, supplied, dt, dna, nucleotide);
            exits.restarted += recovered.restarted;
            exits.collapsed += recovered.collapsed;
            exits.leaving += recovered.leaving;
            const real bound = p.primary_per_nt > 0 ? fmin(active, real(change.analog * molecules_per_fmol * p.stall_per_analog)) :
                active > 0 ? active * -expm1(-p.stall_per_analog *
                change.analog * real(molecules_per_fmol) / active) : real(0);
            const real basal = (active - bound) * -expm1(-p.stall * dt);
            const real starved = request > 0 ? fmax(real(0), active - bound - basal) * (change.shortage / request) : real(0);
            if (label)
            {
                if (masked > 0)
                    label->analog.add(extra->pending_label.take(masked / extra->pending));
                label->stop(p.delayed ? extra->pending_label : label->analog, opening, active, bound);
                label->stop(label->basal, opening, active - bound, basal);
                label->stop(label->shortage, opening, active - bound - basal, starved);
            }
            if (p.delayed)
            {
                extra->pending = fmax(real(0), extra->pending - masked) + bound;
                recovery->analog_blocked += masked;
            }
            else recovery->analog_blocked += bound;
            recovery->shortage += starved;
            stalled_now = bound + basal + starved;
        }
        else if (label)
            label->stop(label->basal, opening, active, stalled_now);
        if (label) label->moving.add(opening);
        change.collapsed = exits.collapsed;
        restarted += exits.restarted;
        collapsed += change.collapsed;
        active = (active - stalled_now) + exits.restarted;
        stalled = (stalled - exits.leaving) + stalled_now;
        if (recovery)
            stalled = fmax(stalled, recovery->shortage + recovery->analog_blocked + (extra ? response.waiting() : 0));
        if (change.collapsed > 0)
        {
            const auto newly_missing = change.collapsed * p.bp_per_collapse;
            const real remaining_bp = fmax(real(0), (available_target(p, r) - dna.progress) / p.fmol_per_bp -
                                                       (extra ? extra->debt() : 0));
            unresolved_bp += fmin(remaining_bp, newly_missing);
            if (newly_missing >= remaining_bp)
            {
                if (!extra) unresolved_bp = (r.target - dna.progress) / p.fmol_per_bp;
                else response.close(p);
                finish();
                if (recovery)
                    recovery->finish();
            }
        }
        return change;
    }

    PC_HOST_DEVICE bool blocks_exit(const fork_parameters& p, const replication_parameters& r,
                                    const replication_state& dna, const fork_response_state* response = nullptr) const
    {
        if (response)
        {
            if (response->resected > 0 || (response->gaps > 0 && !p.repriming.carry)) return true;
            return dna.arrested || real(double(dna.progress) + response->progress_low +
                double(response->gaps) * p.fmol_per_bp) < available_target(p, r);
        }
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
