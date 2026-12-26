#pragma once

#include "simulation/intracellular/state/resident.h"
#include "simulation/intracellular/device/allocation.h"
#include "simulation/population/lifecycle/lineage/events.h"
#include "simulation/intracellular/population/clock.h"

namespace BioFVM
{
KOKKOS_INLINE_FUNCTION bool advance_replication(const resident_chemistry& chemistry, const chemical_profile& profile,
                                         cell_slot slot, const intracellular_pool_row& membrane,
                                         const reaction_inputs& inputs, real dt, replication_withdrawals& withdrawals,
                                         const chemistry_clock& clock, replication_increment& dna)
{
    const auto& persistent = chemistry.persistent;
    const auto& tables = persistent.reaction_tables;
    const auto p = chemistry.round_parameters(slot, profile);
    auto& state = persistent.replication.at(slot);
    auto& nucleotide = chemistry.pool(slot, profile.species_first + p.nucleotide, membrane);
    real* analog = p.analog == no_chemical_index ? nullptr :
                   &chemistry.pool(slot, profile.species_first + p.analog, membrane);
    if (!(p.target > 0)) return state.advance_stress(p, {}, dt);
    const auto& f = profile.forks;
    if (f.enabled())
    {
        auto& sites = persistent.replication_forks.at(slot);
        fork_response_step response;
        if (f.responds())
        {
            response = {&persistent.fork_response.at(slot), &chemistry.internal(slot, 0), tables.terms, inputs.inverse_volume,
                inputs.modulation(tables.regulators, f.tolerance.regulators),
                inputs.modulation(tables.regulators, f.tolerance.extension_regulators),
                inputs.modulation(tables.regulators, f.repriming.regulators),
                inputs.modulation(tables.regulators, f.remodeling.regulators),
                &persistent.fork_recovery.at(slot).residual,
                inputs.modulation(tables.regulators, f.cleavage.regulators)};
            if (f.tolerance.handoff) response.handoff = &persistent.fork_handoff.at(slot);
        }
        else if (f.polymerase.enabled())
        {
            response.pools = &chemistry.internal(slot, 0);
            response.inverse_volume = inputs.inverse_volume;
        }
        if (inputs.phase == f.entry || inputs.phase == p.phase)
        {
            const auto licensed = f.loading.enabled() ?
                f.loading.available(chemistry.internal(slot, f.loading.loaded_column), f.origins) : f.origins;
            const auto rate = sites.firing_rate(f, inputs.pools, inputs.inverse_volume, dt) *
                              inputs.modulation(tables.regulators, f.firing_regulators);
            if (!Kokkos::isfinite(rate))
                return false;
            if (inputs.phase == f.entry)
            {
                sites.fill_gaps(f, state, nucleotide, dt, withdrawals, response);
                if (response.state) response.fill_inherited(f, state, nucleotide, dt, withdrawals);
                if ((!response.state || !response.state->inherited) && licensed >= f.loading.minimum && sites.initiate(licensed, rate, dt, clock.time))
                    clock.lineage.record_timed(clock.id, lineage_event_kind::origin_firing, sites.firing_time);
            }
            else if (!sites.blocks_exit(f, p, state, response.state))
            {
                if (response.state) response.close(f);
                sites.finish();
                if (f.recovery.enabled)
                    persistent.fork_recovery.at(slot).finish();
            }
            else
            {
                const bool first = sites.synthesis_time < 0;
                fork_exit_modulation modulation;
                if (sites.stalled > 0)
                    modulation = {inputs.modulation(tables.regulators, f.restart_regulators),
                                  inputs.modulation(tables.regulators, f.collapse_regulators)};
                auto* recovery = f.recovery.enabled ? &persistent.fork_recovery.at(slot) : nullptr;
                fork_recovery_step repair;
                if (f.label_at_min >= 0) repair.label = &persistent.fork_labels.at(slot);
                if (recovery && (recovery->analog_blocked > 0 || (f.delayed && response.state->pending > 0)) &&
                    f.recovery.excised_analog != no_chemical_index)
                {
                    repair.excised_analog = &chemistry.pool(slot, profile.species_first + f.recovery.excised_analog,
                                                           membrane);
                    repair.repair_activity = inputs.modulation(tables.regulators, f.recovery.repair_regulators);
                }
                dormant_origin_step dormant;
                if (const auto& local = f.dormant_origins; local.enabled() && sites.stalled > 0)
                {
                    dormant.rate = local.firing_per_mM_min * inputs.pools[local.kinase] * inputs.inverse_volume *
                                   inputs.modulation(tables.regulators, local.regulators);
                    if (!Kokkos::isfinite(dormant.rate))
                        return false;
                    dormant.fired = &persistent.dormant_origins.at(slot);
                }
                dna = sites.elongate(f, p, state, nucleotide, analog, licensed, rate, dt, clock.time, withdrawals,
                                     modulation, recovery, repair, dormant, response);
                if (response.state && !response.state->finite()) return false;
                if (response.handoff && !response.handoff->finite()) return false;
                if (repair.label && !sites.active && !sites.stalled) repair.label->finish();
                if (recovery && (!recovery->finite() ||
                    (repair.excised_analog && !Kokkos::isfinite(*repair.excised_analog))))
                    return false;
                if (first && sites.synthesis_time >= 0)
                    clock.lineage.record_timed(clock.id, lineage_event_kind::synthesis_onset, sites.synthesis_time);
            }
        }
        if (!sites.finite())
            return false;
    }
    else if (inputs.phase == p.phase && state.progress < p.target)
        dna = state.synthesize(p, nucleotide, analog, dt, withdrawals);
    return state.advance_stress(p, dna, dt);
}
}
