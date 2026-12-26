#pragma once

#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"

namespace BioFVM
{
struct damage_partition
{
    real share;
    bool reverse;
};

class resident_dna_damage
{
    friend struct dna_damage_binding;
    dna_damage_state* rows{};

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_dna_damage_snapshot;
    using division_input = damage_partition;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE dna_damage_state& at(cell_slot slot) const { return rows[slot]; }

    PC_HOST_DEVICE void seed(cell_slot slot, const chemical_profile& profile) const
    {
        if (rows) rows[slot] = {profile.damage.initial};
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, division_input partition) const
    {
        if (rows) rows[to] = rows[from].split(partition.reverse ? real(1) - partition.share : partition.share);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (rows) rows[to] = rows[from];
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
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(dna_damage_state));
    }
};
}
