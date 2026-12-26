#pragma once

#include "simulation/intracellular/state/owners.h"
#include "gpu/execution.h"

namespace BioFVM
{
struct resident_chemistry
{
    chemistry_state persistent;

    PC_HOST_DEVICE const chemical_profile* profiles() const { return persistent.reaction_tables.type_profiles(); }
    explicit operator bool() const { return profiles() != nullptr; }

    PC_HOST_DEVICE real& internal(cell_slot slot, unsigned column) const
    {
        return persistent.pools.internal(slot, column);
    }

    PC_HOST_DEVICE replication_parameters round_parameters(cell_slot slot, const chemical_profile& profile) const
    {
        auto p = profile.replication;
        if (persistent.mitosis.enabled())
            p.target = persistent.mitosis.target(slot, profile.mitosis, p.target);
        return p;
    }

    KOKKOS_FUNCTION void record_membrane_loss(unsigned substrate, real amount) const
    {
        const auto dest = persistent.removal_ledger.cumulative();
        if (dest.totals && amount > 0)
            accumulate(dest.totals + persistent.pools.columns() + substrate, double(amount), dest.distributed);
    }

    KOKKOS_FUNCTION void record_removal(cell_slot slot, unsigned type, const resident_intracellular_pools& membrane,
                                        removal_destination destination) const
    {
        persistent.removal_ledger.inventory(slot, type, membrane, persistent.pools, persistent.fluxes,
            persistent.lesions, persistent.replication, profiles(), persistent.fork_response, persistent.fork_recovery,
            [&](unsigned column, double amount) {
                accumulate(destination.totals + column, amount, destination.distributed);
            });
    }

    KOKKOS_FUNCTION void record_removal(cell_slot slot, unsigned type, const resident_intracellular_pools& membrane) const
    {
        record_removal(slot, type, membrane, persistent.removal_ledger.cumulative());
    }

    PC_HOST_DEVICE real& pool(cell_slot slot, unsigned int index, const intracellular_pool_row& membrane) const
    {
        const auto& item = persistent.reaction_tables.species_at(index);
        return item.membrane ? membrane.at(item.column) : internal(slot, item.column);
    }

    PC_HOST_DEVICE void reset_checkpoint(cell_slot slot, unsigned int type, unsigned int phase, real volume, real nuclear) const
    {
        if (persistent.checkpoints.enabled())
            persistent.checkpoints.reset(slot, {profiles()[type].checkpoint, persistent.pools, phase, volume, nuclear});
    }

    PC_HOST_DEVICE void enter_phase(cell_slot slot, unsigned int type, unsigned int phase, real volume, real nuclear) const
    {
        reset_checkpoint(slot, type, phase, volume, nuclear);
        if (!profiles()) return;
        const phase_entry entry{profiles()[type], phase};
        persistent.mitosis.enter(slot, entry);
        persistent.replication.enter(slot, entry);
    }

    PC_HOST_DEVICE void stop_cycle(cell_slot slot) const
    {
        persistent.replication.stop(slot);
        persistent.checkpoints.stop(slot);
    }

    PC_HOST_DEVICE void seed(cell_slot slot, unsigned int type, unsigned int phase, real volume,
                             unsigned int seed, gpu_cell_id id, real nuclear) const
    {
        if (!profiles())
            return;
        const auto& profile = profiles()[type];
        const chemical_birth input{persistent.reaction_tables, type, seed, id};
        persistent.production_variation.seed(slot, input);
        persistent.pools.seed(slot, input);
        persistent.fluxes.seed(slot);
        persistent.mitosis.seed(slot, {profile, phase});
        persistent.replication.seed(slot, {profile, phase});
        persistent.replication_forks.seed(slot, {{profile, phase}, seed, id});
        persistent.chromatin.seed(slot, profile);
        persistent.lesions.seed(slot, profile);
        persistent.fork_labels.seed(slot);
        persistent.fork_response.seed(slot);
        persistent.fork_handoff.seed(slot);
        persistent.dormant_origins.seed(slot);
        persistent.fork_recovery.seed(slot);
        persistent.apoptosis.seed(slot, input);
        persistent.protein_synthesis.seed(slot);
        persistent.membrane_contacts.seed(slot);
        persistent.dna_damage.seed(slot, profile);
        persistent.checkpoints.seed(slot, {profile.checkpoint, persistent.pools, phase, volume, nuclear});
    }

    // No new lifetime, volume split, protein draw or apoptosis reset on a failed division.
    PC_HOST_DEVICE void retain_genome(cell_slot slot, unsigned int type, unsigned int seed,
                                     gpu_cell_id id, std::uint64_t event) const
    {
        const auto& profile = profiles()[type];
        persistent.replication.retain_genome(slot);
        persistent.chromatin.retain_genome(slot);
        const auto& f = profile.forks;
        if (!f.enabled()) return;
        persistent.replication_forks.retain_genome(slot, {f, persistent.pools, seed, id, event});
        persistent.fork_labels.retain_genome(slot);
        persistent.fork_response.retain_genome(slot);
        persistent.fork_handoff.retain_genome(slot);
        persistent.dormant_origins.retain_genome(slot);
        persistent.fork_recovery.retain_genome(slot);
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, unsigned int type,
                               unsigned int seed, gpu_cell_id birth) const
    {
        const auto* profiles = this->profiles();
        if (!profiles) return;
        const chemical_birth input{persistent.reaction_tables, type, seed, birth};
        const auto& forks = profiles[type].forks;
        persistent.replication_forks.unload(from, forks, persistent.pools);
        persistent.pools.divide(from, to, input);
        persistent.fluxes.divide(from, to);
        persistent.production_variation.divide(from, to, input);
        const auto partition = persistent.mitosis.divide(from, to, profiles[type].mitosis);
        persistent.replication.divide(from, to, partition);
        persistent.protein_synthesis.divide(from, to);
        const bool reverse = persistent.replication_forks.reverse_partition(forks, seed, birth);
        persistent.dna_damage.divide(from, to, {profiles[type].damage.daughter_fraction, reverse});
        persistent.replication_forks.divide(from, to, {forks, reverse});
        persistent.chromatin.divide(from, to);
        persistent.lesions.divide(from, to, {profiles[type], persistent.pools, reverse});
        persistent.fork_labels.divide(from, to);
        persistent.dormant_origins.divide(from, to);
        const fork_partition repair{forks, persistent.pools};
        persistent.fork_response.divide(from, to, repair);
        persistent.fork_handoff.divide(from, to);
        persistent.fork_recovery.divide(from, to, repair);
        persistent.apoptosis.divide(from, to, input);
        persistent.replication_forks.renew(from, to, forks, seed, birth);
        persistent.membrane_contacts.divide(from, to);
        persistent.checkpoints.divide(from, to);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        persistent.pools.relocate(from, to);
        persistent.fluxes.relocate(from, to);
        persistent.lesions.relocate(from, to);
        persistent.production_variation.relocate(from, to);
        persistent.replication.relocate(from, to);
        persistent.mitosis.relocate(from, to);
        persistent.dna_damage.relocate(from, to);
        persistent.checkpoints.relocate(from, to);
        persistent.apoptosis.relocate(from, to);
        persistent.membrane_contacts.relocate(from, to);
        persistent.replication_forks.relocate(from, to);
        persistent.chromatin.relocate(from, to);
        persistent.fork_labels.relocate(from, to);
        persistent.fork_response.relocate(from, to);
        persistent.fork_handoff.relocate(from, to);
        persistent.dormant_origins.relocate(from, to);
        persistent.fork_recovery.relocate(from, to);
        persistent.protein_synthesis.relocate(from, to);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        persistent.replication.checkpoint_error(stream, count);
        persistent.pools.checkpoint(stream, count);
        persistent.replication.checkpoint(stream, count);
        persistent.fluxes.checkpoint(stream, count);
        persistent.removal_ledger.checkpoint(stream);
        persistent.dna_damage.checkpoint(stream, count);
        persistent.checkpoints.checkpoint(stream, count);
        persistent.replication_forks.checkpoint(stream, count);
        persistent.apoptosis.checkpoint(stream, count);
        persistent.membrane_contacts.checkpoint(stream, count);
        persistent.protein_synthesis.checkpoint(stream, count);
        persistent.chromatin.checkpoint(stream, count);
        persistent.lesions.checkpoint(stream, count);
        persistent.fork_labels.checkpoint(stream, count);
        persistent.fork_response.checkpoint(stream, count);
        persistent.fork_handoff.checkpoint(stream, count);
        persistent.dormant_origins.checkpoint(stream, count);
        persistent.fork_recovery.checkpoint(stream, count);
        persistent.mitosis.checkpoint(stream, count);
        persistent.production_variation.checkpoint(stream, count);
    }
};
}
