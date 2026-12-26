#pragma once

#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/pools.h"

namespace BioFVM
{
struct checkpoint_entry
{
    const checkpoint_parameters& gate;
    const resident_pools& pools;
    unsigned phase;
    real volume, nuclear;
};

class resident_checkpoints
{
    friend struct checkpoints_binding;
    molecular_checkpoint* rows{};

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_checkpoints_snapshot;
    using seed_input = checkpoint_entry;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE molecular_checkpoint& at(cell_slot slot) const { return rows[slot]; }

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& entry) const { reset(slot, entry); }

    PC_HOST_DEVICE void reset(cell_slot slot, const seed_input& entry) const
    {
        if (!rows) return;
        const auto& gate = entry.gate;
        rows[slot] = entry.phase == gate.phase ?
            molecular_checkpoint::seed(gate, entry.pools.internal(slot, gate.activity_column),
                                        entry.volume, entry.nuclear) : molecular_checkpoint{};
    }

    PC_HOST_DEVICE void stop(cell_slot slot) const { if (rows) rows[slot] = {}; }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const { relocate(from, to); }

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
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(molecular_checkpoint));
    }
};
}
