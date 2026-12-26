#pragma once

#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/reaction_tables.h"

namespace BioFVM
{
class resident_replication
{
    friend struct replication_binding;
    replication_state* rows{};
    replication_roundoff* roundoff{};

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = true;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_replication_snapshot;
    using seed_input = phase_entry;
    using division_input = genome_partition;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE replication_state& at(cell_slot slot) const { return rows[slot]; }

    PC_HOST_DEVICE replication_roundoff* error(cell_slot slot) const { return roundoff ? roundoff + slot : nullptr; }
    PC_HOST_DEVICE void stop(cell_slot slot) const { if (roundoff) roundoff[slot] = {}; }

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& input) const
    {
        if (rows) rows[slot] = replication_state::seed(input.profile.replication, input.phase);
        stop(slot);
    }

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const
    {
        if (rows) rows[slot].start_round();
        stop(slot);
    }

    PC_HOST_DEVICE void enter(cell_slot slot, const phase_entry& input) const
    {
        if (input.phase == input.profile.replication.phase) retain_genome(slot);
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, division_input partition) const
    {
        if (!rows) return;
        if (partition.segregated)
            rows[from].segregate(rows[to], partition.daughter_share);
        else
        {
            rows[from].split();
            rows[to] = rows[from];
        }
        stop(from);
        stop(to);
    }

    template<class Archive, class Stream, class Fill>
    static void replication_error(Archive& archive, Stream& stream, replication_roundoff* state, cell_slot rows, Fill fill)
    {
        // The older stream starts here with an aligned column byte count.
        // An odd tag cannot be mistaken for its low word.
        constexpr std::uint32_t tag = 0x524e4401;
        if (archive.loading() && !archive.next_is(tag))
        {
            if (rows) fill(state, 0, sizeof(*state) * rows);
            return;
        }
        archive.expect(tag, "replication roundoff format");
        stream.column(state, rows);
    }

    template<class Stream> void checkpoint_error(Stream& stream, cell_slot count) const
    {
        if (roundoff) stream.replication_error(roundoff, count);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (rows) rows[to] = rows[from];
        if (roundoff) roundoff[to] = roundoff[from];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (rows) stream.column(rows, count);
    }

    template<class Download> void capture(snapshot_type& snapshot, cell_slot count, Download download) const
    {
        snapshot.enabled = enabled();
        auto& values = snapshot.values;
        values.resize(enabled() ? count : 0);
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(replication_state));
    }
};
}
