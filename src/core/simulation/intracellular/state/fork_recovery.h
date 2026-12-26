#pragma once

#include "simulation/intracellular/state/column.h"
#include "simulation/intracellular/state/pools.h"

namespace BioFVM
{
// Fractions are computed after pool partition, including stochastic draws.
struct fork_partition
{
    const fork_parameters& parameters;
    const resident_pools& pools;

    PC_HOST_DEVICE real share(cell_slot from, cell_slot to, unsigned column) const
    {
        if (column == no_chemical_index) return real(0.5);
        const auto total = pools.internal(from, column) + pools.internal(to, column);
        return total > 0 ? pools.internal(to, column) / total : real(0.5);
    }
};

class resident_fork_labels final : public optional_column<resident_fork_labels_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    using snapshot_type = resident_fork_labels_snapshot;

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const { seed(slot); }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const { seed(from); seed(to); }
};

class resident_fork_response final : public optional_column<resident_fork_response_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    using snapshot_type = resident_fork_response_snapshot;
    using division_input = fork_partition;

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const
    {
        if (enabled()) at(slot).retain_gaps();
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const division_input& input) const
    {
        if (enabled())
            at(to) = at(from).split(input.parameters, [&](unsigned column) {
                return input.share(from, to, column);
            });
    }

    template<class Credit>
    PC_HOST_DEVICE void inventory(cell_slot slot, const fork_parameters& f, Credit credit) const
    {
        if (!enabled()) return;
        for (unsigned i = 0; i < fork_parameters::auxiliary_count; ++i)
            if (const auto remainder = at(slot).residual[i]; remainder > 0)
                credit(f.auxiliary[i], remainder);
    }
};

class resident_fork_handoff final : public optional_column<resident_fork_handoff_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    using snapshot_type = resident_fork_handoff_snapshot;

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const { seed(slot); }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const { seed(from); seed(to); }
};

class resident_dormant_origins final : public optional_column<resident_dormant_origins_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    using snapshot_type = resident_dormant_origins_snapshot;

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const { seed(slot); }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const { seed(from); seed(to); }
};

class resident_fork_recovery final : public optional_column<resident_fork_recovery_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    using snapshot_type = resident_fork_recovery_snapshot;
    using division_input = fork_partition;

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const
    {
        if (enabled()) at(slot).finish();
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const division_input& input) const
    {
        if (!enabled()) return;
        at(from).finish();
        at(to) = {};
        const auto& repair = input.parameters.recovery;
        at(to).residual = at(from).residual.split(
            repair.membrane_free ? real(0.5) : input.share(from, to, repair.free_column),
            input.share(from, to, repair.product_column));
    }

    template<class Credit>
    PC_HOST_DEVICE void inventory(cell_slot slot, const fork_parameters& f, unsigned width,
                                  unsigned offset, Credit credit) const
    {
        if (!enabled()) return;
        const auto& low = at(slot).residual;
        const auto& p = f.recovery;
        if (low.nucleotide) credit((p.membrane_free ? width : 0) + p.free_column, low.nucleotide);
        if (low.product) credit(p.product_column, low.product);
        if (low.incorporated) credit(offset, low.incorporated);
        if (low.analog) credit(offset + 1, low.analog);
    }
};
}
