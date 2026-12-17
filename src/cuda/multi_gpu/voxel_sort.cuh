#pragma once

#include "row_exchange.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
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

    __device__ unsigned int owner(unsigned int key) const
    {
        // Include the sentinel for inactive rows in the last range.
        return static_cast<unsigned int>(static_cast<std::uint64_t>(key) * parts / (voxels + 1ULL));
    }
};

// Keep the row sequence within each voxel. A prefix over (destination, warp)
// gives every source warp a distinct output interval, even at a partition edge.
template<bool scatter>
static __global__ void partition_rows(unsigned int first, voxel_partitions plan, cell_slot warps,
    resident_view view, row_exchange exchange,
    cell_slot* offsets, const cell_slot* keys, cell_slot* out_keys, cell_slot* out_slots)
{
    const auto thread_row = (static_cast<std::uint64_t>(first) + blockIdx.x) * blockDim.x + threadIdx.x;
    const auto warp = thread_row / 32;
    if (warp >= warps)
        return;
    const auto row = static_cast<cell_slot>(thread_row);
    const auto lane = static_cast<unsigned int>(thread_row % 32);
    const bool active = thread_row < plan.rows;
    const auto key = active ? keys[row] : cell_slot{0};
    const auto owner = active ? plan.owner(static_cast<unsigned int>(key)) : plan.parts;
#ifdef PHYSICELL_SYCL
    // Use a 32-item work-group so the partition layout is independent of
    // the subgroup width selected by the Intel compiler.
    const auto group = intel_gpu::item().get_group();
    const auto target = scatter ? owner : lane;
    cell_slot rank = 0;
    for (unsigned int i = 0; i < 32; ++i)
    {
        const auto other = sycl::group_broadcast(group, owner, i);
        rank += other == target && (!scatter || i < lane);
    }
    if constexpr (scatter)
    {
        if (active)
        {
            const auto index = offsets[static_cast<std::size_t>(owner) * warps + warp] + rank;
            out_keys[index] = key;
            out_slots[index] = exchange.send(view, row, index);
        }
    }
    else if (lane < plan.parts)
        offsets[static_cast<std::size_t>(lane) * warps + warp] = rank;
#else
    if constexpr (scatter)
    {
        const auto mask = __match_any_sync(0xffffffffu, owner);
        if (active)
        {
            const auto rank = static_cast<cell_slot>(__popc(mask & ((1u << lane) - 1)));
            const auto index = offsets[static_cast<std::size_t>(owner) * warps + warp] + rank;
            out_keys[index] = key;
            out_slots[index] = exchange.send(view, row, index);
        }
    }
    else
    {
        for (unsigned int part = 0; part < plan.parts; ++part)
        {
            const auto mask = __ballot_sync(0xffffffffu, owner == part);
            if (lane == part)
                offsets[static_cast<std::size_t>(part) * warps + warp] = __popc(mask);
        }
    }
#endif
}

static void prepare_partitions(gpu_resident_cells& p)
{
    auto& group = p.field.devices;
    if (!group.multiple() || group.size() > 32 ||
        p.view.capacity / group.size() < minimum_rows_per_device)
        return;
    auto& work = p.partitions;
    const auto capacity = p.view.capacity;
    const auto parts = group.size();
    work.minimum_rows = parts * minimum_rows_per_device;
    const auto words = ((static_cast<std::size_t>(capacity) + 31) / 32) * parts;
    work.boundaries.resize(parts + 1);
    cell_slot* counts = p.diffusion_index.slots.front();
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, work.scan_bytes, counts, counts, words));

    // Each independent CUB invocation gets local, page-aligned scratch.
    const auto bytes = std::max(p.mechanics_index.sort_bytes, p.diffusion_index.sort_bytes);
    const auto page = group.page_size();
    work.stride = ((bytes + page - 1) / page) * page;
    work.radix.distribute(group);
    work.radix.reserve(work.stride * parts);
}

static void sort_partitions(gpu_resident_cells& p, unsigned int voxels, resident_bin_index& bin,
    cub::DoubleBuffer<cell_slot>& keys, cub::DoubleBuffer<cell_slot>& rows)
{
    auto& work = p.partitions;
    auto& devices = p.field.devices;
    const auto exchange = prepare_exchange(p, bin);
    const voxel_partitions plan{voxels, devices.size(), p.work_rows};
    const auto warps = plan.warps();
    // Source slots are implicit in thread rank. Borrow their distributed
    // array for one count per destination and warp. Scatter writes the
    // alternate array, then local sorts can reuse both after the join.
    auto* counts = rows.Current();
    const auto split = [&](auto scatter) {
#ifdef PHYSICELL_SYCL
        constexpr unsigned int threads = 32;
#else
        constexpr unsigned int threads = resident_block;
#endif
        devices.dispatch((plan.rows - 1) / threads + 1, [&](auto first, auto blocks) {
            partition_rows<decltype(scatter)::value><<<blocks, threads>>>(
                first, plan, warps, p.view, exchange, counts, keys.Current(), keys.Alternate(), rows.Alternate());
        });
    };
    split(std::false_type{});
    auto available = p.select_scratch.capacity();
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(p.select_scratch.data(), available, counts, counts,
        static_cast<std::size_t>(warps) * plan.parts));
    auto& starts = work.boundaries;
    CUDA_CHECK(cudaMemcpy2D(starts.data(), sizeof(cell_slot), counts, warps * sizeof(cell_slot),
        sizeof(cell_slot), plan.parts, cudaMemcpyDeviceToHost));
    starts.back() = plan.rows;
    split(std::true_type{});

    int selected = -1;
    devices.dispatch(plan.parts, [&](unsigned int part, unsigned int) {
        const auto begin = starts[part];
        const auto length = starts[part + 1] - begin;
        if (!length)
            return;
        cub::DoubleBuffer<cell_slot> local_keys(keys.Alternate() + begin, keys.Current() + begin);
        cub::DoubleBuffer<cell_slot> local_rows(rows.Alternate() + begin, rows.Current() + begin);
        auto bytes = work.stride;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(work.radix.data() + part * work.stride, bytes,
            local_keys, local_rows, length, 0, bin.key_bits));
        // A small partition can use a different number of passes. Normalize
        // those results so downstream kernels see a single contiguous index.
        if (selected < 0)
            selected = local_keys.selector;
        if (local_keys.selector != selected)
        {
            const auto size = length * sizeof(cell_slot);
            CUDA_CHECK(cudaMemcpyAsync(local_keys.Alternate(), local_keys.Current(), size, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(local_rows.Alternate(), local_rows.Current(), size, cudaMemcpyDeviceToDevice));
        }
    });
    keys.selector = rows.selector = 1 - selected;
    bin.staged = exchange.pairs || exchange.secretion;
    if (bin.staged)
        finish_exchange(p, exchange, rows.Current(), keys.Alternate());
}
} // namespace BioFVM
