#pragma once

#include "row_exchange.h"

#include "gpu/algorithms.h"
#include "gpu/sort.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace BioFVM
{
struct voxel_partitions
{
    unsigned int voxels, parts;
    cell_slot rows;
    cell_slot warps() const { return rows / 32 + (rows % 32 != 0); }

    KOKKOS_FUNCTION unsigned int owner(unsigned int key) const
    {
        // Include the sentinel for inactive rows in the last range.
        return static_cast<unsigned int>(static_cast<std::uint64_t>(key) * parts / (voxels + 1ULL));
    }
};

// One row per input, with a stable prefix per destination and group of 32.
template <bool scatter>
static void partition_rows(const ExecutionSpace& space, std::size_t first, std::size_t count, voxel_partitions plan,
                           resident_view view, row_exchange exchange, cell_slot* offsets, const cell_slot* keys,
                           cell_slot* out_keys, cell_slot* out_slots)
{
    const auto warps = plan.warps();
    Kokkos::parallel_for("partition_rows", RowRange(space, first, first + count),
        KOKKOS_LAMBDA(std::size_t row) {
            const auto group = row / 32;
            if (group >= warps || (scatter && row >= plan.rows))
                return;
            const auto target = scatter ? plan.owner(keys[row]) : static_cast<unsigned int>(row % 32);
            if (target >= plan.parts)
                return;
            const auto end = scatter ? row : Kokkos::min<std::size_t>(plan.rows, (group + 1) * 32);
            cell_slot rank = 0;
            for (auto i = group * 32; i < end; ++i)
                rank += plan.owner(keys[i]) == target;
            auto& start = offsets[static_cast<std::size_t>(target) * warps + group];
            if (scatter)
            {
                const auto index = start + rank;
                out_keys[index] = keys[row];
                out_slots[index] = exchange.send(view, row, index);
            }
            else
                start = rank;
        });
}

static void prepare_partitions(gpu_resident_cells& p)
{
    auto& group = p.execution.field.devices;
    if (!group.multiple() || group.size() > 32 ||
        p.view.runtime.capacity / group.size() < minimum_rows_per_device)
        return;
    auto& work = p.keys.partitions;
    const auto parts = group.size();
    work.minimum_rows = parts * minimum_rows_per_device;
    work.boundaries.resize(parts + 1);
}

static void sort_partitions(gpu_resident_cells& p, unsigned int voxels, resident_bin_index& bin)
{
    auto& devices = p.execution.field.devices;
    const auto exchange = prepare_exchange(p, bin);
    const voxel_partitions plan{voxels, devices.size(), p.execution.work_rows};
    const auto warps = plan.warps();
    auto* counts = bin.slots[0];
    const auto split = [&](auto scatter) {
        devices.dispatch(warps, [&](const ExecutionSpace& space, auto first, auto blocks) {
            partition_rows<decltype(scatter)::value>(space, std::size_t(first) * 32, std::size_t(blocks) * 32,
                plan, p.view, exchange, counts, p.keys.moved_slots, p.keys.bin_keys, bin.slots[1]);
        });
    };
    split(std::false_type{});
    scan_rows<cell_slot>("partition_offsets", std::size_t(warps) * plan.parts,
        KOKKOS_LAMBDA(std::size_t i, cell_slot& sum, bool final) {
            const auto count = counts[i];
            if (final)
                counts[i] = sum;
            sum += count;
        });
    auto& starts = p.keys.partitions.boundaries;
    for (unsigned int part = 0; part < plan.parts; ++part)
        download_bytes(&starts[part], counts + std::size_t(part) * warps, sizeof(cell_slot));
    starts.back() = plan.rows;
    split(std::true_type{});
    devices.dispatch(plan.parts, [&](const ExecutionSpace& space, unsigned int part, unsigned int) {
        const auto begin = starts[part];
        gpu::stable_sort_by_key(space, p.keys.bin_keys + begin, bin.slots[1] + begin, starts[part + 1] - begin);
    });
    bin.staged = exchange.pairs || exchange.secretion;
    if (bin.staged)
        finish_exchange(p, exchange, bin.slots[1], p.keys.moved_slots);
}
} // namespace BioFVM
