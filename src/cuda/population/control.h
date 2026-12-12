#pragma once

#include "../cell.h"

namespace BioFVM
{
struct resident_control
{
    unsigned int count, next_id, population_events, interaction_removals;
    bool exhausted, ids_exhausted;

    // Slots can be reused after a removal, IDs cannot. The all-ones value
    // denotes a missing link and must never be assigned to a daughter.
#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr bool reserve_daughters(unsigned int capacity, unsigned int births)
    {
        if (exhausted)
            return false;
        ids_exhausted = births > gpu_no_contact - next_id;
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

static_assert(sizeof(resident_control) == 20);
} // namespace BioFVM
