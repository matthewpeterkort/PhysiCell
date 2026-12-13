#pragma once

#include "lifecycle.cuh"
#include "../parallel/voxel_sort.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <limits>
#include <stdexcept>
#include <thrust/iterator/reverse_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace BioFVM
{
static __device__ unsigned int stencil_axis_prefix(unsigned int coordinate)
{
    return coordinate == 0 ? 0 : 3 * coordinate - 1;
}

static __global__ void resident_build_stencil(gpu_motion_grid grid, unsigned int voxels,
    gpu_pair_voxel_center* centers, unsigned int* offsets, unsigned int* neighbors, unsigned int neighbor_count)
{
    const auto voxel = blockIdx.x * blockDim.x + threadIdx.x;
    if (voxel >= voxels)
        return;
    const auto nx = grid.extent[0], ny = grid.extent[1];
    const auto x = voxel % nx, y = voxel / nx % ny, z = voxel / nx / ny;
    const unsigned int coordinate[]{x, y, z};
    unsigned int lower[3], upper[3];
    for (unsigned int axis = 0; axis < 3; ++axis)
    {
        lower[axis] = coordinate[axis] == 0 ? 0 : coordinate[axis] - 1;
        upper[axis] = min(coordinate[axis] + 1, grid.extent[axis] - 1);
        centers[voxel].center[axis] = __dadd_rn(grid.minimum[axis],
            __dmul_rn(coordinate[axis] + 0.5, grid.spacing[axis]));
    }

    // The count over earlier voxels factors into the three axis stencils.
    const auto x_count = 3 * nx - 2, y_count = 3 * ny - 2;
    const auto y_width = upper[1] - lower[1] + 1, z_width = upper[2] - lower[2] + 1;
    auto out = stencil_axis_prefix(z) * y_count * x_count +
        z_width * (stencil_axis_prefix(y) * x_count + y_width * stencil_axis_prefix(x));
    offsets[voxel] = out;
    neighbors[out++] = voxel;
    for (auto i = lower[0]; i <= upper[0]; ++i)
        for (auto j = lower[1]; j <= upper[1]; ++j)
            for (auto k = lower[2]; k <= upper[2]; ++k)
                if (i != x || j != y || k != z)
                    neighbors[out++] = (k * ny + j) * nx + i;
    if (voxel == 0)
        offsets[voxels] = neighbor_count;
}

static unsigned int resident_grid_size(const gpu_motion_grid& grid, bool stencil)
{
    unsigned int result = 1;
    for (const auto extent : grid.extent)
    {
        if (!extent)
            throw std::invalid_argument("Resident mechanics grid requires nonzero extents");
        const auto width = stencil ? 3ULL * extent - 2 : extent;
        if (width > std::numeric_limits<unsigned int>::max() / result)
            throw std::length_error("Resident mechanics grid exceeds the CUDA voxel index range");
        result *= static_cast<unsigned int>(width);
    }
    return result;
}

static bool resident_configure_mechanics_bins(gpu_motion_grid& grid, bool linked, unsigned int bin_width)
{
    if (linked || bin_width == 30)
        return false;
    const double spacing = static_cast<double>(bin_width);
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto extent = std::ceil(1e-16 + (grid.maximum[axis] - grid.minimum[axis]) / spacing);
        if (!(extent >= 1.0 && extent <= std::numeric_limits<int>::max()))
            throw std::length_error("Resident mechanics grid exceeds the CUDA voxel index range");
        grid.extent[axis] = static_cast<unsigned int>(extent);
        grid.spacing[axis] = spacing;
    }
    if (resident_grid_size(grid, false) > static_cast<unsigned int>(std::numeric_limits<int>::max()))
        throw std::length_error("Resident mechanics grid exceeds the CUDA voxel index range");
    return true;
}

static __global__ void resident_mark_bin_offsets(unsigned int first, const unsigned int* keys, unsigned int count,
    unsigned int voxels, unsigned int* offsets, occupied_bins occupied)
{
    const auto row = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const auto key = keys[row];
    if (row == 0 || keys[row - 1] != key)
        offsets[occupied.rank(key)] = row;
    if (row == count - 1 && key != voxels)
        offsets[occupied.rank(voxels)] = count;
}

struct resident_occupied_count
{
    __host__ __device__ unsigned int operator()(unsigned int bits) const
    {
        return occupied_bins::popcount(bits);
    }
};

static void resident_scan_masks(resident_bin_index& index, void* scratch)
{
    const auto counts = thrust::make_transform_iterator(index.masks.data(), resident_occupied_count{});
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch, index.scan_bytes,
        counts, index.prefixes.data(), index.masks.capacity()));
}

struct resident_min_offset
{
    __host__ __device__ unsigned int operator()(unsigned int a, unsigned int b) const
    {
        return a < b ? a : b;
    }
};

static __global__ void resident_pack_diffusion_keys(unsigned int first, resident_view view, unsigned int voxels,
    unsigned int* keys, unsigned int* slots)
{
    const auto row = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= view.capacity)
        return;
    const auto voxel = row < view.control->count ? resident_secretion_voxel(view, row) : -1;
    keys[row] = voxel < 0 ? voxels : static_cast<unsigned int>(voxel);
    if (slots)
        slots[row] = row;
}

static void resident_prepare_index(gpu_resident_cells& p, resident_bin_index& index,
    std::array<device_buffer<unsigned int>, 2>& row_buffers, unsigned int voxels, bin_layout layout)
{
    index.layout = layout;
    const auto slots = p.view.capacity;
    const auto offset_count = static_cast<std::size_t>(voxels) + 1;
    for (std::size_t i = 0; i < row_buffers.size(); ++i)
        index.slots[i] = row_buffers[i].data();
    index.key_bits = std::bit_width(voxels);
    cub::DoubleBuffer<unsigned int> keys(p.moved_slots, p.bin_keys);
    cub::DoubleBuffer<unsigned int> rows(index.slots[0], index.slots[1]);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, index.sort_bytes, keys, rows, slots, 0, index.key_bits));
    if (layout == bin_layout::sorted_keys)
        return;
    if (layout == bin_layout::occupied)
    {
        const auto words = voxels / 32 + 1;
        index.masks.reserve(words);
        index.prefixes.reserve(words);
        resident_scan_masks(index, nullptr);
        return;
    }
    if (offset_count > row_buffers.front().capacity())
        index.offsets.reserve(offset_count);
    auto* offsets = index.offsets.data() ? index.offsets.data() : index.slots[0];
    const auto reverse = thrust::make_reverse_iterator(offsets + offset_count);
    CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr, index.scan_bytes, reverse, reverse,
        resident_min_offset{}, offset_count));
}

static void resident_prepare_indices(gpu_resident_cells& p)
{
    // Stable sort consumes one of the two row buffers. Its alternate is
    // free for ranges. A snapshot may need the mechanics ranges and rows
    // through several subsequent rounds of secretion.
    const auto capacity = static_cast<std::size_t>(p.view.capacity);
    const bool linked = p.view.members != nullptr;
    const auto voxels = static_cast<std::size_t>(p.mechanics_voxels);
    const bool sparse = p.implicit_mechanics_bins && voxels > capacity + capacity / 2;
    const auto mechanics_rows = !linked && !sparse && voxels < 2 * capacity ?
        std::max(capacity, voxels) : capacity;
    auto& mechanics = p.capture_contacts ? p.snapshot_bin_rows : p.bin_rows;
    // A full warp can contribute up to 32 destination counts. Pad the
    // partial warp so even a 32-device partition fits in the input rows.
    const auto rows = p.field.devices.multiple() ? ((capacity + 31) / 32) * 32 : capacity;
    if (!linked)
        for (auto& buffer : mechanics)
            buffer.reserve(std::max(mechanics_rows + 1, rows), p.columns.occupied_rows());
    for (auto& buffer : p.bin_rows)
        buffer.reserve(std::max(capacity + 1, rows), p.columns.occupied_rows());
    resident_prepare_index(p, p.diffusion_index, p.bin_rows, p.field.p.nv,
        p.field.p.nv > capacity ? bin_layout::sorted_keys : bin_layout::offsets);
    if (!linked)
        resident_prepare_index(p, p.mechanics_index, mechanics, p.mechanics_voxels,
            sparse ? bin_layout::occupied : bin_layout::offsets);
    prepare_partitions(p);
}

static void resident_build_index(gpu_resident_cells& p, resident_bin_index& index,
    unsigned int voxels, unsigned int blocks)
{
    const auto slots = p.work_rows;
    const auto offset_count = static_cast<std::size_t>(voxels) + 1;
    cub::DoubleBuffer<unsigned int> keys(p.moved_slots, p.bin_keys);
    cub::DoubleBuffer<unsigned int> rows(index.slots[0], index.slots[1]);
    // Stable sort preserves dense simulation row order within each voxel.
    index.staged = false;
    if (p.partitions.active(slots))
        sort_partitions(p, voxels, index, keys, rows);
    else
    {
        auto available = p.select_scratch.capacity();
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(p.select_scratch.data(), available,
            keys, rows, slots, 0, index.key_bits));
    }
    index.sorted_slots = rows.Current();
    auto* offsets = index.offsets.data() ? index.offsets.data() : rows.Alternate();
    index.ranges = offsets;
    if (index.layout == bin_layout::sorted_keys)
    {
        CUDA_CHECK(cudaMemcpyAsync(offsets, keys.Current(), slots * sizeof(*offsets), cudaMemcpyDeviceToDevice));
        return;
    }
    if (index.layout == bin_layout::occupied)
        resident_scan_masks(index, p.select_scratch.data());
    else if (index.layout == bin_layout::offsets)
        CUDA_CHECK(cudaMemsetAsync(offsets, 0xff, offset_count * sizeof(*offsets)));
    p.field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto length) {
        resident_mark_bin_offsets<<<length, resident_block>>>(
            first, keys.Current(), slots, voxels, offsets, index.occupied());
    });
    if (index.layout != bin_layout::offsets)
        return;
    const auto reverse = thrust::make_reverse_iterator(offsets + offset_count);
    CUDA_CHECK(cub::DeviceScan::InclusiveScan(p.select_scratch.data(), index.scan_bytes,
        reverse, reverse, resident_min_offset{}, offset_count));
}

struct resident_moved_voxel
{
    resident_view view;

    __device__ bool operator()(unsigned int row) const
    {
        return row < view.control->count && view.members[row].voxel != view.locations[row].mechanics_voxel;
    }
};

static __global__ void resident_commit_moved_bins(resident_view view, const unsigned int* rows, const unsigned int* count)
{
    for (unsigned int i = 0; i < *count; ++i)
        resident_commit_bin(view, rows[i]);
}
} // namespace BioFVM
