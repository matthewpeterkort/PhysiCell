#pragma once

#include "forces.cuh"

#include <cstddef>
#include <type_traits>

namespace BioFVM
{
template<bool implicit_bins = false, class Cell, class Position, class Reach>
static __global__ void write_pair_contacts(pair_geometry<Cell, Position, Reach> view, std::size_t count,
                                           const unsigned int* offsets, unsigned int* contacts,
                                           unsigned int first = 0, unsigned int end = gpu_no_contact)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto row = std::is_same_v<Position, spatial_xyz> ? view.voxel_cells[i] : i;
    if (row >= first && row < end && offsets[row] != offsets[row + 1])
    {
        gpu_pair_result result{};
        visit_pairs<true, implicit_bins>(view, i, result, contacts + (offsets[row] - offsets[first]));
    }
}
} // namespace BioFVM
