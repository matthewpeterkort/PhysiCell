#pragma once

#include "simulation/primitives/allocation/policy.h"

#include "simulation/cell/replication/origins/licensing.h"

#include "simulation/primitives/allocation/requests.h"

#include "simulation/cell/expression/variation.h"

#include "simulation/intracellular/device/counted_binding.h"
#include "simulation/cell/expression/translation.h"

#include <cstddef>

namespace BioFVM
{
using primitives::chemical_workspace;

struct reaction_batch
{
    const chemical_reaction* reactions;
    const chemical_term* terms;
    unsigned int count, species;
    origin_licensing loading;
    const primitives::AllocationPolicy allocation;

    PC_HOST_DEVICE reaction_batch(const chemical_reaction* records, const chemical_term* coefficients,
                                  unsigned int size, unsigned int pools, origin_licensing origins,
                                  primitives::AllocationPolicy policy)
        : reactions(records), terms(coefficients), count(size), species(pools), loading(origins), allocation(policy) {}

    PC_HOST_DEVICE primitives::Requests<chemical_reaction> requests() const
    {
        return {reactions, terms, count, species};
    }
};

struct synthesis_step
{
    atp_budget energy;
    real capacity{}, structural_residues{};

    PC_HOST_DEVICE bool whole_counted_events(const reaction_batch& batch, chemical_workspace w,
                                             const protein_synthesis_program& program,
                                             unsigned int seed, std::uint64_t event, gpu_cell_id cell)
    {
        bool outstanding = false;
        for (unsigned int r = 0; r < batch.count; ++r)
        {
            const auto& reaction = batch.reactions[r];
            if (!reaction.counted)
                continue;
            const auto requested = static_cast<std::uint64_t>(w.counted_requested[r]);
            auto granted = requested;
            if (reaction.action != production_action::turnover && reaction.action != production_action::transcript_decay &&
                !molecule_events::floor_grant(w.requests[r], requested, granted))
                return false;
            w.counted_requested[r] = real(requested - granted);
            const real used = real(double(granted) / molecules_per_fmol);
            // share() already paid all consumers together. Refund only the
            // unusable fraction. Summing rounded extents a second time can
            // recreate or overdraw the last representable unit in another pool.
            const real refund = w.requests[r] - used;
            if (refund > 0)
                for (auto i = reaction.first; i < reaction.products; ++i)
                {
                    const auto& term = batch.terms[i];
                    w.remaining[term.species.value] += refund * term.coefficient;
                }
            w.requests[r] = used;
            outstanding |= requested > granted;
        }
        if (!outstanding)
            return true;

        real remaining_capacity = program.translates() ? capacity : real(0);
        if (program.translates())
        {
            for (unsigned int r = 0; r < batch.count; ++r)
                if (batch.reactions[r].action == production_action::synthesis)
                    remaining_capacity -= w.requests[r] * batch.reactions[r].residues;
            if (remaining_capacity < 0 && remaining_capacity > -8 * std::numeric_limits<real>::epsilon() * capacity)
                remaining_capacity = 0;
            if (remaining_capacity < 0)
                return false;
        }

        // Resources only decrease. Grant all feasible residual events in priority order.
        while (true)
        {
            unsigned int selected = batch.count;
            std::uint64_t selected_key{};
            for (unsigned int r = 0; r < batch.count; ++r)
            {
                if (w.counted_requested[r] <= 0)
                    continue;
                const auto& reaction = batch.reactions[r];
                const auto key = cell_random_bits(seed, event, cell,
                    molecule_events::competition_purpose, reaction.count_key);
                if (selected == batch.count || reaction.priority < batch.reactions[selected].priority ||
                    (reaction.priority == batch.reactions[selected].priority && key < selected_key))
                {
                    selected = r;
                    selected_key = key;
                }
            }
            if (selected == batch.count)
                break;
            const auto& reaction = batch.reactions[selected];
            auto quantity = static_cast<std::uint64_t>(w.counted_requested[selected]);
            w.counted_requested[selected] = 0;
            const auto bound = [&](real available, real cost) {
                const double events = double(available) * molecules_per_fmol / cost;
                if (events < quantity)
                    quantity = static_cast<std::uint64_t>(events * (1 + 4 * std::numeric_limits<real>::epsilon()));
            };
            if (reaction.action == production_action::synthesis)
                bound(remaining_capacity, reaction.residues);
            for (auto i = reaction.first; i < reaction.products; ++i)
            {
                const auto& term = batch.terms[i];
                const bool pair = reaction.law == chemical_rate::mass_action &&
                                  batch.terms[reaction.first].species.value == batch.terms[reaction.first + 1].species.value;
                bound(w.remaining[term.species.value], pair ? real(2) : term.coefficient);
            }
            if (!quantity)
                continue;
            const double extent = double(quantity) / molecules_per_fmol;
            w.requests[selected] += real(extent);
            remaining_capacity = real(fmax(0., remaining_capacity - extent * reaction.residues));
            for (auto i = reaction.first; i < reaction.products; ++i)
            {
                const auto& term = batch.terms[i];
                auto& free = w.remaining[term.species.value];
                free = real(fmax(0., free - extent * term.coefficient));
            }
        }
        return true;
    }

    PC_HOST_DEVICE bool allocate(const reaction_batch& batch, chemical_workspace w,
                                 const protein_synthesis_program& program, const reaction_inputs& inputs,
                                 const chemical_regulator* regulators, real dt, real volume, real atp_rate,
                                 unsigned int seed = 0, std::uint64_t event = 0, gpu_cell_id cell = 0,
                                 production_variation_state* variation = nullptr, unsigned int variation_width = 0)
    {
        const real size = program.enabled() ? volume / program.reference_volume : real(1);
        for (unsigned int s = 0; s < batch.species; ++s)
            w.remaining[s] = w.opening[s];
        for (unsigned int r = 0; r < batch.count; ++r)
        {
            const auto& reaction = batch.reactions[r];
            w.requests[r] = production_request(reaction, inputs, batch.terms, regulators, dt, size);
            if (reaction.variation.column != no_chemical_index)
            {
                if (!variation || reaction.variation.column >= variation_width)
                    return false;
                auto& state = variation[reaction.variation.column];
                if (!state.initialized)
                    return false;
                if (reaction.variation.activity)
                {
                    if (state.activity.advance(reaction.variation, dt) < 0)
                        return false;
                    w.requests[r] *= state.activity.interval_fraction;
                }
                w.requests[r] *= state.capacity.multiplier;
                state.requested_fmol += w.requests[r];
                if (!std::isfinite(state.requested_fmol) || state.requested_fmol > largest_real)
                    return false;
            }
            if (program.counted && reaction.counted &&
                (reaction.action == production_action::synthesis || reaction.action == production_action::transcription))
            {
                const auto expected = w.requests[r];
                std::uint64_t requested{};
                if (!molecule_events::production(expected, seed, event, cell, reaction.count_key,
                                                 requested, w.requests[r]))
                    return false;
                w.counted_requested[r] = real(requested);
            }
            else if (program.counted && reaction.counted &&
                     (reaction.action == production_action::turnover || reaction.action == production_action::transcript_decay))
            {
                const auto opening = inputs.pools[reaction.driver];
                const auto hazard = reaction.action == production_action::turnover ?
                    reaction.rate * inputs.modulation(regulators, reaction.regulators) * dt :
                    (opening > 0 ? w.requests[r] / opening : real(0));
                std::uint64_t requested{};
                if (!molecule_events::degradation(opening, hazard, seed, event, cell,
                                                  reaction.count_key, requested, w.requests[r]))
                    return false;
                w.counted_requested[r] = real(requested);
            }
            else if (reaction.counted && reaction.action == production_action::none)
            {
                std::uint64_t requested{};
                if (!counted_binding::sample(reaction, batch.terms, w.opening, w.requests[r],
                                             seed, event, cell, requested))
                    return false;
                w.counted_requested[r] = real(requested);
            }
            if (program.counted && !reaction.counted)
                w.counted_requested[r] = 0;
            if (!std::isfinite(w.requests[r]) || w.requests[r] < 0)
                return false;
        }
        batch.loading.constrain(w.opening, w.requests);
        if (batch.allocation == primitives::AllocationPolicy::proportional)
            return batch.requests().legacy(w);
        if (program.coupled())
        {
            energy = atp_budget::reserve(w.opening[program.energy], w.opening[program.spent], atp_rate * dt,
                                         program.max_recharges * dt, program.maintenance * size * dt);
            if (!std::isfinite(energy.potential) || !std::isfinite(energy.available) || !std::isfinite(energy.unmet))
                return false;
            w.remaining[program.energy] = energy.available;
        }
        if (program.translates())
        {
            capacity = program.capacity * size * inputs.modulation(regulators, program.capacity_regulators) * dt;
            if (!reserve_translation(batch.reactions, batch.count, w.requests, capacity))
                return false;
        }
        // Disconnected proportional consumers pay once. Negative extents
        // remain frozen until share() restores all signs at completion.
        if (batch.allocation == primitives::AllocationPolicy::mixed && !batch.requests().legacy<true>(w))
            return false;
        if (!batch.requests().share(w))
            return false;
        return !program.counted || whole_counted_events(batch, w, program, seed, event, cell);
    }

    PC_HOST_DEVICE bool products(const reaction_batch& batch, chemical_workspace w,
                                 const protein_synthesis_program& program)
    {
        auto* generated = w.demand;
        for (unsigned int s = 0; s < batch.species; ++s)
            generated[s] = 0;
        double spent = 0;
        for (unsigned int r = 0; r < batch.count; ++r)
        {
            const auto& reaction = batch.reactions[r];
            const real amount = w.requests[r];
            if (reaction.structural)
                structural_residues +=
                    amount * (reaction.action == production_action::synthesis ? reaction.residues : -reaction.residues);
            real cost = 0;
            if (program.coupled())
                for (auto i = reaction.first; i < reaction.products; ++i)
                    if (batch.terms[i].species.value == program.energy)
                        cost += batch.terms[i].coefficient;
            spent += double(cost) * amount;
            for (auto i = reaction.products; i < reaction.end; ++i)
            {
                const auto& term = batch.terms[i];
                // Paired ADP is already credited by close. New carrier enters after recharge.
                const real net = term.species.value == program.spent ? term.coefficient - cost : term.coefficient;
                generated[term.species.value] += amount * net;
            }
        }
        if (program.coupled())
        {
            w.remaining[program.energy] = w.opening[program.energy];
            if (!energy.close(w.remaining[program.energy], w.remaining[program.spent], spent))
                return false;
        }
        for (unsigned int s = 0; s < batch.species; ++s)
        {
            w.remaining[s] = fmax(real(0), w.remaining[s]) + generated[s];
            if (!std::isfinite(w.remaining[s]) || w.remaining[s] < 0)
                return false;
        }
        return std::isfinite(structural_residues);
    }
};
} // namespace BioFVM
