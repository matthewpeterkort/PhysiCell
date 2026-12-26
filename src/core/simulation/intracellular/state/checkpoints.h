#pragma once

#include "simulation/intracellular/state/column.h"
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

class resident_checkpoints final : public optional_column<resident_checkpoints_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_checkpoints_snapshot;
    using seed_input = checkpoint_entry;

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& entry) const { reset(slot, entry); }

    PC_HOST_DEVICE void reset(cell_slot slot, const seed_input& entry) const
    {
        if (!enabled()) return;
        const auto& gate = entry.gate;
        write(slot) = entry.phase == gate.phase ?
            molecular_checkpoint::seed(gate, entry.pools.internal(slot, gate.activity_column),
                                       entry.volume, entry.nuclear) : molecular_checkpoint{};
    }

    PC_HOST_DEVICE void stop(cell_slot slot) const { if (enabled()) write(slot) = {}; }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const { relocate(from, to); }
};
}
