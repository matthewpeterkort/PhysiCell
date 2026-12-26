#pragma once

#include "simulation/intracellular/state/column.h"
#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"

namespace BioFVM
{
class resident_membrane_contacts final : public optional_column<resident_membrane_contacts_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_membrane_contacts_snapshot;

    PC_HOST_DEVICE unsigned* begin(cell_slot slot) const
    {
        if (!enabled()) return nullptr;
        write(slot) = 0;
        return &write(slot);
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const
    {
        seed(from);
        seed(to);
    }
};
}
