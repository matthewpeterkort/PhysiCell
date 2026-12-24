#pragma once

#include "simulation/cell/replication/forks/polymerase.h"
#include "simulation/cell/replication/repair/recovery.h"

namespace BioFVM
{
// Tracts are expressed in template bp. Only material synthesized this round
// is available to a nuclease. A skipped tract is never an incorporation.
struct fork_response_state
{
    real residual[fork_parameters::auxiliary_count]{};
    real progress_low{}, cleaved{}, pending{}, masked{}, terminal_repairs{};
    fork_label::population pending_label{};
    real engaged{}, recruited{}, bypasses{}, aborts{}, bypass_bp{};
    real reprimed{}, gaps{}, inherited{}, filled{}, resynthesized{}, resected{};
    real reversed{}, protected_count{}, restored{}, cleared{}, degraded{}, accessible{};
    real nascent{}, nascent_analog{}, released_analog{}, ordinary_bp{};
    fork_label::population polymerase_label{}, reverse_label{};

    PC_HOST_DEVICE void retain_gaps()
    {
        fork_response_state next{};
        next.inherited = inherited + gaps;
        for (unsigned int i = 0; i < fork_parameters::auxiliary_count; ++i)
            next.residual[i] = residual[i];
        *this = next;
    }

    PC_HOST_DEVICE real debt() const { return gaps + resected; }
    PC_HOST_DEVICE real waiting() const { return engaged + reversed + pending; }

    template<class Share>
    PC_HOST_DEVICE fork_response_state split(const fork_parameters& f, Share share)
    {
        fork_response_state sister{};
        sister.inherited = (inherited + gaps) / 2;
        auto retained = sister;
        for (unsigned i = 0; i < f.auxiliary_count; ++i)
        {
            sister.residual[i] = residual[i] * share(f.auxiliary[i]);
            retained.residual[i] = residual[i] - sister.residual[i];
        }
        *this = retained;
        return sister;
    }

    PC_HOST_DEVICE bool finite() const
    {
        return std::isfinite(waiting() + debt() + accessible + bypass_bp + filled + degraded + nascent) &&
               protected_count >= 0 && protected_count <= reversed && inherited >= 0;
    }
};

struct fork_competition
{
    real scale{};
    PC_HOST_DEVICE fork_competition(real n, real total, real dt)
        : scale(total > 0 && n > 0 ? real(n * -expm1(-total * dt) / total) : real(0)) {}
    PC_HOST_DEVICE real take(real rate) const { return rate * scale; }
};

// The opening signals are frozen. Enzymes, energy and bases are debited
// against live post-reaction amounts, including other work in this step.
struct fork_response_step
{
    fork_response_state* state{};
    real* pools{};
    const chemical_term* terms{};
    real inverse_volume{}, recruit{1}, extend{1}, prime{1}, remodel{1};

    repair_balance* balance{};
    real cleavage_activity{1};
    real* cut_this_step{};
    real terminal_request{};
    fork_handoff_state* handoff{};
    real spare_polymerases{};

    PC_HOST_DEVICE real waiting() const
    {
        return state->waiting() + (handoff ? handoff->waiting : 0);
    }

    // The unrounded increment is also the budget for additional bases.
    // Even a single bp must be payable in a multi-fmol cell. Never round
    // the amount to the spacing of the largest participating pool.
    PC_HOST_DEVICE replication_increment copy(replication_state& dna, real& free, real* drug,
        real normal, real alternative, const template_nucleotides& bases, bool inherited = false) const
    {
        auto& s = *state;
        auto& low = *balance;
        double primary = fmin(double(normal), double(free) + low.nucleotide);
        double substitute = drug ? fmin(double(alternative), double(*drug) + s.residual[3]) : 0;
        const double request = primary + substitute;
        if (!(request > 0)) return {};
        double amount = request;
        for (unsigned i = 0; i < bases.count; ++i)
        {
            const auto& b = bases.terms[i];
            const double available = double(bases.pools[b.species.value]) + s.residual[i];
            amount = fmin(amount, available * bases.target / b.coefficient);
        }
        if (!(amount > 0)) return {};
        primary *= amount / request;
        substitute *= amount / request;
        for (unsigned i = 0; i < bases.count; ++i)
        {
            const auto& b = bases.terms[i];
            auto& pool = bases.pools[b.species.value];
            repair_balance::store(pool, s.residual[i],
                fmax(0.0, double(pool) + s.residual[i] - amount * b.coefficient / bases.target));
        }
        repair_balance::store(free, low.nucleotide, fmax(0.0, double(free) + low.nucleotide - primary));
        repair_balance::store(dna.incorporated, low.incorporated, double(dna.incorporated) + low.incorporated + primary);
        if (drug)
        {
            repair_balance::store(*drug, s.residual[3], fmax(0.0, double(*drug) + s.residual[3] - substitute));
            repair_balance::store(dna.analog_incorporated, low.analog, double(dna.analog_incorporated) + low.analog + substitute);
        }
        if (!inherited)
            repair_balance::store(dna.progress, s.progress_low, double(dna.progress) + s.progress_low + amount);
        return {real(primary), real(substitute)};
    }

    PC_HOST_DEVICE real molecules(unsigned int column) const
    {
        return real(pools[column] * molecules_per_fmol);
    }

    PC_HOST_DEVICE real transfer(unsigned int from, unsigned int to, real requested) const
    {
        const real count = fmin(molecules(from), requested);
        if (!(count > 0)) return 0;
        const real paid = real(count / molecules_per_fmol);
        pools[from] = fmax(real(0), pools[from] - paid);
        pools[to] += paid;
        return count;
    }

    PC_HOST_DEVICE real energy(const fork_remodeling_parameters& m, real count, real price) const
    {
        if (!(price > 0 && count > 0)) return count;
        auto& pool = pools[m.energy_pool];
        auto& low = state->residual[4];
        const double available = double(pool) + low;
        const double paid = fmin(available, double(count) * price / molecules_per_fmol);
        repair_balance::store(pool, low, available - paid);
        pools[m.spent_energy_pool] += real(paid);
        return real(paid * molecules_per_fmol / price);
    }

    PC_HOST_DEVICE void close(const fork_parameters& f) const
    {
        auto& s = *state;
        if (const auto& t = f.tolerance; t.enabled())
        {
            transfer(t.bound_polymerase, t.polymerase, molecules(t.bound_polymerase));
            s.aborts += s.engaged;
        }
        if (const auto& m = f.remodeling; m.enabled())
            transfer(m.bound_protector, m.protector, molecules(m.bound_protector));
        s.reversed = s.protected_count = s.accessible = s.engaged = 0;
        if (handoff) handoff->close();
        s.pending = 0;
        s.pending_label = s.polymerase_label = s.reverse_label = {};
    }

    PC_HOST_DEVICE real fill(const fork_parameters& f, real& debt, real capacity,
                             replication_state& dna, real& free, replication_withdrawals& step,
                             bool inherited = false) const
    {
        if (!(debt > 0 && capacity > 0)) return 0;
        const real due = debt * f.fmol_per_bp;
        const real wanted = fmin(debt, capacity) * f.fmol_per_bp;
        const auto amount = copy(dna, free, nullptr, wanted, 0, step.additional, inherited).synthesized;
        if (!(amount > 0)) return 0;
        const real paid = amount == due ? debt : real(fmin(debt, amount / f.fmol_per_bp));
        debt -= paid;
        if (!inherited) state->nascent += amount;
        return paid;
    }

    PC_HOST_DEVICE void fill_inherited(const fork_parameters& f, replication_state& dna, real& free,
                                        real dt, replication_withdrawals& step) const
    {
        const auto& g = f.repriming;
        if (g.enabled() && state->inherited > 0)
            state->filled += fill(f, state->inherited, molecules(g.fill_enzyme) * g.fill_bp_per_min * dt,
                                  dna, free, step, true);
    }

    // Masking consumes one nucleotide per converted front, averaged over
    // the configured strand composition. Only the exposed end can be excised.
    PC_HOST_DEVICE real mask(const fork_parameters& f, replication_state& dna, real& free, real dt,
                             real target, replication_withdrawals& step, fork_recovery_step repair)
    {
        auto& s = *state;
        if (!(s.pending > 0)) return 0;
        const auto& m = f.remodeling;
        const bool available = !m.enabled() || (pools[m.nuclease] > 0 && m.nuclease_turnover_per_min > 0);
        const real rate = available && repair.excised_analog && free > 0 ?
                          f.recovery.analog_repair * repair.repair_activity : 0;
        const fork_competition exits(s.pending, rate + f.extension_per_min, dt);
        // Reserve competing fronts now. Excision draws from the same live
        // nuclease budget as immediate termination, after tract degradation.
        terminal_request = exits.take(rate);
        const double space = double(target) - dna.progress - s.progress_low - double(s.debt()) * f.fmol_per_bp;
        const real requested = real(fmin(fmax(0.0, space), double(exits.take(f.extension_per_min)) * f.primary_per_nt));
        const real paid = copy(dna, free, nullptr, requested, 0, step.additional).synthesized;
        const real extended = fmax(real(0), fmin(s.pending - terminal_request, paid / f.primary_per_nt));
        s.masked += extended;
        s.nascent += paid;
        return extended;
    }

    PC_HOST_DEVICE real synthesize(const fork_parameters& f, replication_state& dna, real& free,
                                    real remaining, real dt, replication_withdrawals& step,
                                    real& ordinary_capacity, real& completed) const
    {
        auto& s = *state;
        const auto& g = f.repriming;
        const double before = double(dna.progress) + s.progress_low;
        if (g.enabled() && s.gaps > 0)
            s.filled += fill(f, s.gaps, molecules(g.fill_enzyme) * g.fill_bp_per_min * dt, dna, free, step);
        if (s.resected > 0)
        {
            const real paid = fill(f, s.resected, ordinary_capacity, dna, free, step);
            s.resynthesized += paid;
            ordinary_capacity = fmax(real(0), ordinary_capacity - paid);
        }
        const auto& t = f.tolerance;
        const real room = fmax(real(0), remaining - dna.progress - f.fmol_per_bp * s.debt());
        if (s.engaged > 0 && room > 0)
        {
            // Aggregate, exponentially distributed tract completion. A front
            // earns a return only from nucleotide-funded extension.
            const real fraction = -expm1(-extend * t.speed_bp_per_min * dt / t.tract_bp);
            const real wanted = fmin(room, s.engaged * fraction * t.tract_bp * f.fmol_per_bp);
            const auto amount = copy(dna, free, nullptr, wanted, 0, step.additional).synthesized;
            s.nascent += amount;
            s.bypass_bp += amount / f.fmol_per_bp;
            completed = fmin(s.engaged, amount / (f.fmol_per_bp * t.tract_bp));
        }
        return real(double(dna.progress) + s.progress_low - before);
    }

    PC_HOST_DEVICE void erode(const fork_parameters& f, real dt, real& capacity,
                              replication_state& dna, real& cleared) const
    {
        const auto& m = f.remodeling;
        auto& s = *state;
        const real exposed = fmax(real(0), s.reversed - s.protected_count);
        if (!(exposed > 0 && capacity > 0 && s.accessible > 0)) return;
        const real bp = fmin(fmin(s.accessible * (exposed / s.reversed),
            exposed * m.degradation_bp_per_min * dt), real(capacity / (molecules_per_fmol * f.fmol_per_bp)));
        const bool terminal = m.obstruction == fork_obstruction::analog;
        const real loss = fmin(fmin(dna.progress, s.nascent + s.nascent_analog), bp * f.fmol_per_bp);
        if (!(loss > 0)) return;
        const real terminals = terminal ? fmin(exposed, s.reversed - cleared) : real(0);
        const real analog = fmin(dna.analog_incorporated, fmin(s.nascent_analog,
            fmax(real(terminals / molecules_per_fmol), loss - s.nascent)));
        const real drug = fmin(loss, analog);
        const real normal = loss - drug;
        const real length = loss / f.fmol_per_bp;
        s.nascent = fmax(real(0), s.nascent - normal);
        s.nascent_analog -= drug;
        repair_balance::store(dna.progress, s.progress_low, fmax(0.0, double(dna.progress) + s.progress_low - loss));
        repair_balance::store(dna.incorporated, balance->incorporated, fmax(0.0, double(dna.incorporated) + balance->incorporated - normal));
        repair_balance::store(dna.analog_incorporated, balance->analog, fmax(0.0, double(dna.analog_incorporated) + balance->analog - drug));
        pools[m.primary_product] += normal;
        if (drug > 0) pools[m.analog_product] += drug;
        for (unsigned i = 0; i < f.nucleotide_count; ++i)
        {
            const auto& product = terms[m.extra_products + i];
            pools[product.species.value] += length * product.coefficient;
        }
        s.released_analog += drug;
        s.degraded += length;
        s.resected += length;
        s.accessible = fmax(real(0), s.accessible - length);
        capacity = fmax(real(0), capacity - real(loss * molecules_per_fmol));
        cleared += fmin(terminals, real(drug * molecules_per_fmol));
    }

    PC_HOST_DEVICE fork_exits transitions(const fork_parameters& f, fork_recovery_state& recovery,
        fork_recovery_step repair, real basal, real restart, real collapse, real supplied, real dt,
        replication_state& dna, real& free, real remaining_bp, real completed) const
    {
        auto& s = *state;
        const auto& t = f.tolerance;
        const auto& g = f.repriming;
        const auto& m = f.remodeling;
        const auto& p = f.recovery;
        auto* label = repair.label;
        fork_exits exits{};
        real aborted{}, restored{}, restored_clear{}, reversed{}, engaged{}, reprime{};
        real capacity = m.enabled() ? molecules(m.nuclease) * m.nuclease_turnover_per_min * dt : largest_real;
        if (s.engaged > 0 || (handoff && handoff->waiting > 0))
        {
            aborted = (s.engaged - completed) * -expm1(-t.release_per_min * dt);
            if (handoff)
                exits.restarted = handoff->exchange(spare_polymerases, inverse_volume, t.handoff_per_mM_min,
                                                    dt, s.engaged, completed, s.polymerase_label, label);
            else
            {
                exits.restarted = completed;
                if (label) label->exit(s.polymerase_label, s.engaged, completed, 0);
            }
            if (label && aborted > 0)
                label->analog.add(s.polymerase_label.take(aborted / (s.engaged - completed)));
            transfer(t.bound_polymerase, t.polymerase, exits.restarted + aborted);
            s.engaged = fmax(real(0), s.engaged - completed - aborted);
            s.bypasses += completed;
            s.aborts += aborted;
        }
        fork_label::population restored_labels{};
        if (s.reversed > 0)
        {
            const real restore = m.restore_per_mM_min * pools[m.restorer] * inverse_volume;
            const real bind = m.binding_per_mM_min * pools[m.protector] * inverse_volume;
            const real exposed = s.reversed - s.protected_count;
            const auto& cut = f.cleavage;
            const real enzyme = cut.enzyme == no_chemical_index ? real(0) : pools[cut.enzyme];
            const real cleavage = cut.rate * cleavage_activity * enzyme * inverse_volume;
            const fork_competition bare(exposed, restore + bind + m.collapse_per_min + cleavage, dt);
            const fork_competition held(s.protected_count, restore + m.release_per_min + m.collapse_per_min, dt);
            const real cut_count = fmin(bare.take(cleavage), real(enzyme * molecules_per_fmol * cut.turnover * dt));
            s.cleaved += cut_count;
            if (cut_this_step) *cut_this_step = cut_count;
            const real lost = bare.take(m.collapse_per_min) + held.take(m.collapse_per_min) + cut_count;
            const real request = bare.take(restore) + held.take(restore);
            restored = energy(m, request, m.atp_per_restoration);
            const real detached = held.take(m.release_per_min) + held.take(m.collapse_per_min) +
                (request > 0 ? held.take(restore) * (restored / request) : 0);
            const real bound = transfer(m.protector, m.bound_protector, bare.take(bind));
            transfer(m.bound_protector, m.protector, detached);
            const real fraction = fmin(real(1), (restored + lost) / s.reversed);
            restored_clear = restored * (s.cleared / s.reversed);
            if (label)
            {
                label->exit(s.reverse_label, s.reversed, restored_clear, lost);
                if (restored > restored_clear)
                    restored_labels = s.reverse_label.take((restored - restored_clear) /
                                                            (s.reversed - lost - restored_clear));
            }
            s.cleared *= 1 - fraction;
            s.accessible *= 1 - fraction;
            s.reversed = fmax(real(0), s.reversed - restored - lost);
            s.protected_count = fmin(s.reversed, fmax(real(0), s.protected_count - detached + bound));
            s.restored += restored;
            exits.collapsed += lost;
            exits.restarted += restored_clear;
            erode(f, dt, capacity, dna, s.cleared);
        }
        if (terminal_request > 0)
        {
            const real resumed = recovery.residual.replace(fmin(terminal_request, capacity), dna, free,
                                                           *repair.excised_analog);
            const real exchanged = fmin(s.nascent_analog, real(resumed / molecules_per_fmol));
            s.nascent_analog -= exchanged;
            s.nascent += exchanged;
            if (label) label->exit(s.pending_label, s.pending, resumed, 0);
            s.pending = fmax(real(0), s.pending - resumed);
            s.terminal_repairs += resumed;
            exits.restarted += resumed;
        }
        const real binding = t.enabled() ? recruit * t.recruitment_per_mM_min * pools[t.polymerase] * inverse_volume : 0;
        const real priming = g.enabled() ? prime * g.recruitment_per_mM_min * pools[g.primase] * inverse_volume : 0;
        const real reversal = m.enabled() ? remodel * m.reversal_per_mM_min * pools[m.remodeler] * inverse_volume : 0;
        for (int i = 0; i != 3; ++i)
        {
            const auto kind = static_cast<fork_obstruction>(i);
            const bool analog = kind == fork_obstruction::analog;
            const bool shortage = kind == fork_obstruction::shortage;
            auto& group = analog ? recovery.analog_blocked : shortage ? recovery.shortage : basal;
            const real repair_rate = !f.delayed && repair.excised_analog && free > 0 ? p.analog_repair * repair.repair_activity : 0;
            const real start = analog ? repair_rate : shortage ? supplied * p.shortage_restart : restart;
            const real fail = analog ? p.analog_collapse : shortage ? (1 - supplied) * p.shortage_collapse : collapse;
            const real reverse = kind == m.obstruction ? reversal : real(0);
            const fork_competition compete(group, start + fail + reverse + (analog ? binding + priming : 0), dt);
            real resumed = compete.take(start);
            const real lost = compete.take(fail);
            if (analog)
            {
                if (resumed > 0)
                {
                    resumed = recovery.residual.replace(fmin(resumed, capacity), dna, free, *repair.excised_analog);
                    const real exchanged = fmin(s.nascent_analog, real(resumed / molecules_per_fmol));
                    s.nascent_analog -= exchanged;
                    s.nascent += exchanged;
                }
                if (binding > 0) engaged = transfer(t.polymerase, t.bound_polymerase, compete.take(binding));
                if (priming > 0)
                {
                    reprime = fmin(fmin(compete.take(priming), molecules(g.primase)), remaining_bp / g.gap_bp);
                    s.gaps += reprime * g.gap_bp;
                    s.reprimed += reprime;
                    resumed += reprime;
                }
            }
            const real turned = reverse > 0 ? energy(m, compete.take(reverse), m.atp_per_reversal) : real(0);
            reversed += turned;
            if (label)
            {
                auto& marks = analog ? label->analog : shortage ? label->shortage : label->basal;
                label->exit(marks, group, resumed, lost);
                const real left = group - resumed - lost;
                if (turned > 0 && left > 0) s.reverse_label.add(marks.take(turned / left));
                if (analog && engaged > 0 && left > turned)
                    s.polymerase_label.add(marks.take(engaged / (left - turned)));
                if (kind == m.obstruction) marks.add(restored_labels);
            }
            group = fmax(real(0), group - resumed - lost - turned - (analog ? engaged : 0));
            if (kind == m.obstruction) group += fmax(real(0), restored - restored_clear);
            exits.restarted += resumed;
            exits.collapsed += lost;
        }
        s.recruited += engaged;
        s.engaged += engaged;
        recovery.analog_blocked += aborted;
        s.reversed += reversed;
        s.accessible = fmin(s.accessible + reversed * m.accessible_bp, (s.nascent + s.nascent_analog) / f.fmol_per_bp);
        exits.leaving = exits.restarted + exits.collapsed;
        return exits;
    }
};
}
