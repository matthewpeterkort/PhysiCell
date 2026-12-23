#pragma once

#include "simulation/cell/types.h"

namespace BioFVM
{
// Dense indices store offsets. On sparse grids only the first row with
// a given key owns that voxel, and the next different key ends its run.
template<bool sorted_keys>
struct exchange_voxel
{
    unsigned int voxel;
    cell_slot first, limit;

    PC_HOST_DEVICE bool contains(cell_slot index, const cell_slot* ranges) const
    {
        return index < limit && (!sorted_keys || ranges[index] == voxel);
    }

    static PC_HOST_DEVICE exchange_voxel locate(std::uint64_t row, const cell_slot* ranges,
                                               cell_slot count, unsigned int voxels)
    {
        if constexpr (sorted_keys)
        {
            if (row >= count || ranges[row] >= voxels || (row && ranges[row - 1] == ranges[row]))
                return {};
            return {static_cast<unsigned int>(ranges[row]), static_cast<cell_slot>(row), count};
        }
        if (row >= voxels)
            return {};
        return {static_cast<unsigned int>(row), ranges[row], ranges[row + 1]};
    }
};
}
