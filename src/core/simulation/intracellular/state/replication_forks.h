#pragma once

#include "simulation/intracellular/state/column.h"
#include "simulation/intracellular/state/pools.h"

namespace BioFVM
{
class resident_replication_forks final : public optional_column<resident_replication_forks_snapshot>
{
    PC_HOST_DEVICE void arm(cell_slot slot, unsigned seed, gpu_cell_id birth, unsigned sister) const
    {
        const auto bits = cell_random_bits(seed, 0, birth, 41, sister);
        write(slot).arm((double(bits >> 32) + 0.5) * 0x1.0p-32);
    }

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_replication_forks_snapshot;
    struct seed_input
    {
        phase_entry entry;
        unsigned seed;
        gpu_cell_id id;
    };
    struct division_input
    {
        const fork_parameters& parameters;
        bool reverse;
    };
    struct retention_input
    {
        const fork_parameters& parameters;
        const resident_pools& pools;
        unsigned seed;
        gpu_cell_id id;
        std::uint64_t event;
    };

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& input) const
    {
        if (!enabled()) return;
        const auto& [profile, phase] = input.entry;
        write(slot) = replication_forks::seed(profile.forks, phase == profile.replication.phase);
        if (profile.forks.enabled()) arm(slot, input.seed, input.id, 0);
    }

    PC_HOST_DEVICE void unload(cell_slot slot, const fork_parameters& f, resident_pools pools) const
    {
        const auto& loading = f.loading;
        if (enabled() && loading.enabled())
            loading.unload(pools.internal(slot, loading.free_column), pools.internal(slot, loading.loaded_column));
    }

    PC_HOST_DEVICE void retain_genome(cell_slot slot, const retention_input& input) const
    {
        const auto& [f, pools, seed, id, event] = input;
        if (!enabled() || !f.enabled()) return;
        unload(slot, f, pools);
        auto& sites = write(slot);
        const auto missing = sites.inherited_bp + sites.unresolved_bp;
        sites = replication_forks::seed(f, false);
        sites.inherited_bp = missing;
        const auto bits = cell_random_bits(seed, event, id, 176, 0);
        sites.arm((double(bits >> 32) + 0.5) * 0x1.0p-32);
    }

    PC_HOST_DEVICE bool reverse_partition(const fork_parameters& f, unsigned seed, gpu_cell_id birth) const
    {
        return enabled() && f.enabled() && cell_random(seed, 0, birth, 43, 0) < real(0.5);
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const division_input& input) const
    {
        if (!enabled()) return;
        write(to) = write(from).split(input.parameters, input.reverse);
    }

    PC_HOST_DEVICE void renew(cell_slot from, cell_slot to, const fork_parameters& f,
                              unsigned seed, gpu_cell_id birth) const
    {
        if (!enabled() || !f.enabled()) return;
        arm(from, seed, birth, 1);
        arm(to, seed, birth, 0);
    }
};
}
