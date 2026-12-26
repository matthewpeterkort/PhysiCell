#pragma once

#include "simulation/intracellular/state/pools.h"

namespace BioFVM
{
// All optional fork columns relocate and serialize whole rows. Only their
// division and failed-division policies differ.
template<class Snapshot, class Binding> class fork_column
{
    friend Binding;
    using Row = typename Snapshot::row_type;
    Row* rows{};

  public:
    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE Row& at(cell_slot slot) const { return rows[slot]; }
    PC_HOST_DEVICE void seed(cell_slot slot) const { if (rows) rows[slot] = {}; }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { if (rows) rows[to] = rows[from]; }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (rows) stream.column(rows, count);
    }

    template<class Download> void capture(Snapshot& snapshot, cell_slot count, Download download) const
    {
        snapshot.resize(enabled(), count);
        if (!snapshot.values.empty()) download(snapshot.values.data(), rows, count * sizeof(*rows));
    }
};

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

class resident_fork_labels final : public fork_column<resident_fork_labels_snapshot, struct fork_labels_binding>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    using snapshot_type = resident_fork_labels_snapshot;

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const { seed(slot); }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const { seed(from); seed(to); }

    template<class Archive> void check_format(Archive& archive) const
    {
        if (enabled()) archive.template expect<std::uint32_t>(0x4c424c31, "labels format");
    }
};

class resident_fork_response final : public fork_column<resident_fork_response_snapshot, struct fork_response_binding>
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

    template<class Archive> void check_format(Archive& archive) const
    {
        if (enabled()) archive.template expect<std::uint32_t>(0x46525303, "response format");
    }
};

class resident_fork_handoff final : public fork_column<resident_fork_handoff_snapshot, struct fork_handoff_binding>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    using snapshot_type = resident_fork_handoff_snapshot;

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const { seed(slot); }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const { seed(from); seed(to); }

    template<class Archive> void check_format(Archive& archive) const
    {
        if (enabled()) archive.template expect<std::uint32_t>(0x484f4601, "fork handoff format");
    }
};

class resident_dormant_origins final : public fork_column<resident_dormant_origins_snapshot, struct dormant_origins_binding>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    using snapshot_type = resident_dormant_origins_snapshot;

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const { seed(slot); }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const { seed(from); seed(to); }

    template<class Archive> void check_format(Archive& archive) const
    {
        if (enabled()) archive.template expect<std::uint32_t>(0x444f5231, "dormant origin format");
    }
};

class resident_fork_recovery final : public fork_column<resident_fork_recovery_snapshot, struct fork_recovery_binding>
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

    template<class Archive> void check_format(Archive& archive) const
    {
        if (enabled()) archive.template expect<std::uint32_t>(0x46524b32, "fork recovery format");
    }
};
}
