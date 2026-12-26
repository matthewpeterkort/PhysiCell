#pragma once

#include "simulation/intracellular/state/owners.h"
#include "gpu/execution.h"

namespace BioFVM
{
struct resident_chemistry
{
    replication_forks* forks{};
    fork_recovery_state* fork_recovery{};
    chemistry_state persistent;
    fork_label* labels{};
    fork_response_state* response{};
    fork_handoff_state* handoff{};
    real* dormant_origins{};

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
            persistent.lesions, persistent.replication, profiles(), fork_recovery, response,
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

    // Fork initiation is keyed to birth, independent of the first active substep.
    PC_HOST_DEVICE void arm_forks(cell_slot slot, unsigned int type, unsigned int seed,
                                  gpu_cell_id birth, unsigned int sister) const
    {
        if (forks && profiles()[type].forks.enabled())
        {
            const auto bits = cell_random_bits(seed, 0, birth, 41, sister);
            forks[slot].arm((double(bits >> 32) + 0.5) * 0x1.0p-32);
        }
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
        if (forks)
            forks[slot] = replication_forks::seed(profile.forks, phase == profile.replication.phase);
        persistent.chromatin.seed(slot, profile);
        persistent.lesions.seed(slot, profile);
        if (labels) labels[slot] = {};
        if (response) response[slot] = {};
        if (handoff) handoff[slot] = {};
        if (dormant_origins)
            dormant_origins[slot] = 0;
        if (fork_recovery)
            fork_recovery[slot] = {};
        persistent.apoptosis.seed(slot, input);
        persistent.protein_synthesis.seed(slot);
        persistent.membrane_contacts.seed(slot);
        arm_forks(slot, type, seed, id, 0);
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
        if (f.loading.enabled())
            f.loading.unload(internal(slot, f.loading.free_column), internal(slot, f.loading.loaded_column));
        auto& sites = forks[slot];
        const auto missing = sites.inherited_bp + sites.unresolved_bp;
        sites = replication_forks::seed(f, false);
        sites.inherited_bp = missing;
        const auto bits = cell_random_bits(seed, event, id, 176, 0);
        sites.arm((double(bits >> 32) + 0.5) * 0x1.0p-32);
        if (labels) labels[slot] = {};
        if (dormant_origins) dormant_origins[slot] = 0;
        if (response) response[slot].retain_gaps();
        if (handoff) handoff[slot] = {};
        if (fork_recovery) fork_recovery[slot].finish();
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, unsigned int type,
                               unsigned int seed, gpu_cell_id birth) const
    {
        const auto* profiles = this->profiles();
        if (!profiles) return;
        const chemical_birth input{persistent.reaction_tables, type, seed, birth};
        if (forks)
        {
            const auto& loading = profiles[type].forks.loading;
            if (loading.enabled())
                loading.unload(internal(from, loading.free_column), internal(from, loading.loaded_column));
        }
        persistent.pools.divide(from, to, input);
        persistent.fluxes.divide(from, to);
        persistent.production_variation.divide(from, to, input);
        const auto partition = persistent.mitosis.divide(from, to, profiles[type].mitosis);
        persistent.replication.divide(from, to, partition);
        persistent.protein_synthesis.divide(from, to);
        const bool reverse = forks && profiles[type].forks.enabled() && cell_random(seed, 0, birth, 43, 0) < real(0.5);
        persistent.dna_damage.divide(from, to, {profiles[type].damage.daughter_fraction, reverse});
        if (forks)
            forks[to] = forks[from].split(profiles[type].forks, reverse);
        persistent.chromatin.divide(from, to);
        persistent.lesions.divide(from, to, {profiles[type], persistent.pools, reverse});
        if (labels) labels[from] = labels[to] = {};
        if (dormant_origins)
            dormant_origins[from] = dormant_origins[to] = 0;
        if (fork_recovery)
        {
            const auto& repair = profiles[type].forks.recovery;
            const auto share = [&](unsigned int column) {
                if (column == no_chemical_index) return real(0.5);
                const auto sum = internal(from, column) + internal(to, column);
                return sum > 0 ? internal(to, column) / sum : real(0.5);
            };
            if (response) response[to] = response[from].split(profiles[type].forks, share);
            if (handoff) handoff[to] = handoff[from] = {};
            fork_recovery[from].finish();
            fork_recovery[to] = {};
            fork_recovery[to].residual = fork_recovery[from].residual.split(
                repair.membrane_free ? real(0.5) : share(repair.free_column), share(repair.product_column));
        }
        persistent.apoptosis.divide(from, to, input);
        arm_forks(from, type, seed, birth, 1);
        arm_forks(to, type, seed, birth, 0);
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
        if (forks)
            forks[to] = forks[from];
        persistent.chromatin.relocate(from, to);
        if (labels) labels[to] = labels[from];
        if (response) response[to] = response[from];
        if (handoff) handoff[to] = handoff[from];
        if (dormant_origins)
            dormant_origins[to] = dormant_origins[from];
        if (fork_recovery)
            fork_recovery[to] = fork_recovery[from];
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
        if (forks)
            stream.column(forks, count);
        persistent.apoptosis.checkpoint(stream, count);
        persistent.membrane_contacts.checkpoint(stream, count);
        persistent.protein_synthesis.checkpoint(stream, count);
        persistent.chromatin.checkpoint(stream, count);
        persistent.lesions.checkpoint(stream, count);
        if (labels) stream.column(labels, count);
        if (response) stream.column(response, count);
        if (handoff) stream.column(handoff, count);
        if (dormant_origins)
            stream.column(dormant_origins, count);
        if (fork_recovery)
            stream.column(fork_recovery, count);
        persistent.mitosis.checkpoint(stream, count);
        persistent.production_variation.checkpoint(stream, count);
    }
};
}
