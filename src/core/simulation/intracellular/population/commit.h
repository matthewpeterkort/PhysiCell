#pragma once

#include "simulation/intracellular/state/resident.h"
#include "simulation/intracellular/device/allocation.h"
#include "simulation/population/lifecycle/lineage/events.h"

namespace BioFVM
{
struct reaction_environment
{
    real volume, atp_rate;
};

KOKKOS_INLINE_FUNCTION bool react(const resident_chemistry& chemistry, const chemical_profile& profile,
                           cell_slot slot, const intracellular_pool_row& membrane, const reaction_inputs& inputs,
                           real dt, real inverse_step, chemical_workspace w, reaction_environment environment,
                           unsigned int seed, std::uint64_t event, gpu_cell_id cell)
{
    const auto& tables = chemistry.persistent.reaction_tables;
    const auto& program = profile.synthesis;
    const reaction_batch batch{profile.reaction_count ? tables.reactions + profile.reaction_first : nullptr,
                               tables.terms, profile.reaction_count, profile.species_count, profile.forks.loading,
                               profile.allocation};
    synthesis_step step;
    auto* variation = chemistry.persistent.production_variation.row(slot);
    if (!step.allocate(batch, w, program, inputs, tables.regulators, dt, environment.volume, environment.atp_rate,
                       seed, event, cell, variation, chemistry.persistent.production_variation.columns()) ||
        !step.products(batch, w, program))
        return false;
    for (unsigned int i = 0; program.counted && i < profile.species_count; ++i)
        if (tables.species[profile.species_first + i].counted)
        {
            std::uint64_t count{};
            if (!molecule_events::molecules(w.remaining[i], count) ||
                !molecule_events::amount(count, w.remaining[i]))
                return false;
        }
    if (profile.flux_first != no_chemical_index)
    {
        for (unsigned int r = 0; r < batch.count; ++r)
            if (!chemistry.persistent.fluxes.record_extent(slot, profile.flux_first + r, w.requests[r], inverse_step))
                return false;
        if (program.enabled())
        {
            const auto& budget = step.energy;
            const real amounts[]{budget.recharged, budget.potential - budget.recharged,
                                 budget.paid, budget.unmet, step.capacity};
            for (unsigned int i = 0; i < 5; ++i)
                if (!chemistry.persistent.fluxes.record_extent(slot, profile.flux_first + batch.count + i, amounts[i], inverse_step))
                    return false;
        }
    }
    if (!chemistry.persistent.protein_synthesis.advance(slot, program, step.structural_residues, step.energy, dt))
        return false;
    for (unsigned int s = 0; s < profile.species_count; ++s)
        chemistry.pool(slot, profile.species_first + s, membrane) = w.remaining[s];
    return true;
}
}
