#pragma once

#include "simulation/intracellular/state/column.h"
#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"

namespace BioFVM
{
struct damage_partition
{
    real share;
    bool reverse;
};

class resident_dna_damage final : public optional_column<resident_dna_damage_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_dna_damage_snapshot;
    using division_input = damage_partition;

    PC_HOST_DEVICE void seed(cell_slot slot, const chemical_profile& profile) const
    {
        if (enabled()) write(slot) = {profile.damage.initial};
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, division_input partition) const
    {
        if (enabled()) write(to) = write(from).split(partition.reverse ? real(1) - partition.share : partition.share);
    }
};
}
