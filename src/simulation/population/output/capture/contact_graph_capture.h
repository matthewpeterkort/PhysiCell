#pragma once

#include "simulation/cell/mechanics/contact/forces.h"

#include <cstddef>
#include <type_traits>

namespace BioFVM
{
template<bool implicit_bins = false, class Cell, class Position, class Reach>
static void write_pair_contacts(std::size_t work_items, pair_geometry<Cell, Position, Reach> view, cell_slot count,
                                           const unsigned int* offsets, unsigned int* contacts,
                                           cell_slot first = 0, cell_slot end = gpu_no_contact)
{
    Kokkos::parallel_for("write_pair_contacts", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto i = static_cast<cell_slot>(flat);
        if (i >= count)
            return;
        const auto row = std::is_same_v<Position, spatial_xyz> ? view.voxel_cells[i] : i;
        if (row >= first && row < end && offsets[row] != offsets[row + 1])
        {
            gpu_pair_result result{};
            visit_pairs<true, implicit_bins>(view, i, result, contacts + (offsets[row] - offsets[first]));
        }
    });
}
} // namespace BioFVM
