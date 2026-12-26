#pragma once

#include "simulation/mechanics/population/contacts/pair_geometry.h"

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

// A saved pair uses the reach and axial geometry seen by the mechanics kernel.
// Current rule and affinity rows may already describe different cells.
template<class Cell, class Position, class Reach>
struct contact_writer
{
    pair_geometry<Cell, Position, Reach> pairs;

    void operator()(const resident_contact_geometry& saved, unsigned int count, const unsigned int* offsets,
                    unsigned int* targets, unsigned int first, unsigned int end) const
    {
        constexpr bool implicit = std::is_same_v<Position, spatial_xyz>;
        auto view = pairs;
        if constexpr (!implicit)
        {
            view.positions = saved.locations;
            view.voxel_heads = saved.heads;
            view.linked_members = saved.members;
        }
        view.saved_reach = saved.reach;
        view.axial = saved.axial;
        const auto work = static_cast<std::size_t>(resident_blocks(count)) * resident_block;
        write_pair_contacts<implicit>(work, view, count, offsets, targets, first, end);
    }
};

template<class Capture>
void with_contact_writer(gpu_resident_cells& p, Capture capture)
{
    if (p.spatial.implicit_mechanics_bins)
        with_spatial_cells(p, [&](const auto* cells) {
            auto pairs = resident_fine_pairs(p, p.keys.sorted_positions, cells);
            pairs.rule_rates = {};
            pairs.affinity_overrides = nullptr;
            capture(contact_writer{pairs});
        });
    else
    {
        const resident_pair_view pairs{p.execution.motion.mechanics_grid, p.spatial.pairs.data(), nullptr, p.spatial.centers.data(),
            p.spatial.voxel_reach.data(), p.keys.mechanics_index.ranges, p.keys.mechanics_index.sorted_slots,
            p.spatial.neighbor_offsets.data(), p.spatial.neighbors.data(), p.adhesion.table(), nullptr, p.view.cycle.types_count,
            nullptr, nullptr, p.history.extent(), p.view.cycle.types, p.adhesion.pairs()};
        capture(contact_writer{pairs});
    }
}
} // namespace BioFVM
