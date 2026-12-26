#pragma once

#include "simulation/cell/fate/cycle/transitions.h"
#include "simulation/population/storage/volume.h"
#include "simulation/intracellular/state/resident.h"
#include "simulation/population/lifecycle/lineage/events.h"

namespace BioFVM
{
static KOKKOS_FUNCTION live_cycle_control molecular_cycle_control(
    const resident_chemistry& chemistry, cell_slot slot, unsigned int type, unsigned int phase, real volume, real nuclear)
{
    live_cycle_control control;
    if (chemistry.persistent.checkpoints.enabled())
    {
        const auto& gate = chemistry.profiles()[type].checkpoint;
        if (phase == gate.phase)
        {
            const auto decision = chemistry.persistent.checkpoints.at(slot).observe(
                gate, chemistry.internal(slot, gate.activity_column), volume, nuclear);
            if (decision == entry_decision::wait)
                control.blocked_link = gate.link;
            else if (decision == entry_decision::commit)
                control.committed_link = gate.link;
        }
    }
    if (chemistry.persistent.replication.enabled())
    {
        const auto& profile = chemistry.profiles()[type];
        const auto replication = chemistry.round_parameters(slot, profile);
        auto& state = chemistry.persistent.replication.at(slot);
        const auto& origins = chemistry.profiles()[type].forks;
        if (phase == origins.entry)
        {
            if (chemistry.persistent.replication_forks.at(slot).firing_time >= 0)
                control.committed_link = origins.link;
            else
                control.blocked_link = origins.link;
        }
        if (phase == replication.phase)
        {
            const bool hold = origins.enabled()
                ? chemistry.persistent.replication_forks.at(slot).blocks_exit(
                      origins, replication, state, origins.responds() ? &chemistry.persistent.fork_response.at(slot) : nullptr)
                : state.blocks_exit(replication);
            if (hold)
                control.blocked_link = replication.exit_link;
            else if (origins.enabled())
                control.committed_link = replication.exit_link;
        }
        const auto& m = profile.mitosis;
        if (m.enabled())
        {
            const auto& spindle = chemistry.persistent.mitosis.at(slot);
            if (phase == m.phase && spindle.unattached)
            {
                const bool escape = m.cyclin_column != no_chemical_index &&
                    chemistry.internal(slot, m.cyclin_column) < m.slip_below * (volume * real(1e-3));
                if (escape) control.committed_link = m.link;
                else control.blocked_link = m.link;
            }
            if (phase == m.g1 && !spindle.units)
                control.blocked_link = m.g1_link;
        }
        control.stress_hazard = state.consume_hazard();
        control.stress_death_model = replication.death_model;
    }
    if (chemistry.persistent.apoptosis.enabled())
        control.forced_death = chemistry.persistent.apoptosis.at(slot).consume(chemistry.profiles()[type].apoptosis);
    return control;
}

static KOKKOS_FUNCTION bool resolve_mitotic_exit(
    const resident_chemistry& chemistry, const resident_lineage& lineage, const resident_volume& volume,
    cell_slot slot, unsigned int type, gpu_cell_id id, unsigned int seed, std::uint64_t epoch,
    gpu_lifecycle_result& decision)
{
    const auto& p = chemistry.profiles()[type].mitosis;
    if (!p.enabled()) return true;
    auto& spindle = chemistry.persistent.mitosis.at(slot);
    if (!spindle.resolve(p, seed, epoch, id)) return false;
    if (spindle.divides())
    {
        if (spindle.errors)
            lineage.record_fate(id, lineage_event_kind::missegregation, spindle.errors);
    }
    else
    {
        const bool slip = spindle.outcome == mitotic_outcome::slippage;
        decision.divide = false;
        chemistry.retain_genome(slot, type, seed, id, epoch);
        volume.retain(chemistry.persistent.mitosis, slot);
        lineage.record_fate(id, slip ? lineage_event_kind::mitotic_slippage :
                                      lineage_event_kind::cytokinesis_failure, 0);
    }
    return true;
}
} // namespace BioFVM
