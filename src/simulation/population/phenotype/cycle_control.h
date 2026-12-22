#pragma once

#include "simulation/cell/phenotype_and_interactions.h"
#include "simulation/population/storage/chemistry.h"

namespace BioFVM
{
static KOKKOS_FUNCTION live_cycle_control molecular_cycle_control(
    const resident_chemistry& chemistry, cell_slot slot, unsigned int type, unsigned int phase, real volume)
{
    live_cycle_control control;
    if (chemistry.checkpoints)
    {
        const auto& gate = chemistry.profiles[type].checkpoint;
        if (phase == gate.phase)
        {
            const auto decision = chemistry.checkpoints[slot].observe(
                gate, chemistry.internal(slot, gate.activity_column), volume);
            if (decision == entry_decision::wait)
                control.blocked_link = gate.link;
            else if (decision == entry_decision::commit)
                control.committed_link = gate.link;
        }
    }
    if (chemistry.replication)
    {
        const auto& replication = chemistry.profiles[type].replication;
        auto& state = chemistry.replication[slot];
        const auto& origins = chemistry.profiles[type].forks;
        if (phase == origins.entry)
        {
            if (chemistry.forks[slot].firing_time >= 0)
                control.committed_link = origins.link;
            else
                control.blocked_link = origins.link;
        }
        if (phase == replication.phase)
        {
            const bool hold = origins.enabled() ? chemistry.forks[slot].blocks_exit(origins, replication, state,
                origins.responds() ? &chemistry.response[slot] : nullptr) :
                                                  state.blocks_exit(replication);
            if (hold)
                control.blocked_link = replication.exit_link;
            else if (origins.enabled())
                control.committed_link = replication.exit_link;
        }
        control.stress_hazard = state.consume_hazard();
        control.stress_death_model = replication.death_model;
    }
    if (chemistry.apoptosis)
        control.forced_death = chemistry.apoptosis[slot].consume(chemistry.profiles[type].apoptosis);
    return control;
}
}
