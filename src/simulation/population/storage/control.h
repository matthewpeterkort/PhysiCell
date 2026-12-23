#pragma once

#include "gpu/host_device.h"

#include "simulation/cell/types.h"

namespace BioFVM
{
struct resident_control
{
    cell_slot count, interaction_removals;
    gpu_cell_id next_id;
    unsigned int population_events, position_error{};
    unsigned int exhausted{};
    bool ids_exhausted;

    // Slots can be reused after a removal, IDs cannot. The all-ones value
    // marks an empty interaction key and must never be assigned to a daughter.
    PC_HOST_DEVICE
    constexpr bool reserve_daughters(cell_slot capacity, cell_slot births)
    {
        if (exhausted)
            return false;
        ids_exhausted = births > gpu_no_cell - next_id;
        if (ids_exhausted || count > capacity || births > capacity - count)
        {
            exhausted = true;
            return false;
        }
        count += births;
        next_id += births;
        return true;
    }
};

static_assert(sizeof(resident_control) == (sizeof(cell_slot) == 8 ? 40 : 32));
} // namespace BioFVM
