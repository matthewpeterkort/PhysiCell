#include "spatial_index.h"
#include "bin_membership.h"
#include "voxel_sort.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace BioFVM
{
static KOKKOS_FUNCTION unsigned int stencil_axis_prefix(unsigned int coordinate)
{
    return coordinate == 0 ? 0 : 3 * coordinate - 1;
}

void resident_build_stencil(std::size_t work_items, gpu_motion_grid grid, unsigned int voxels,
    gpu_pair_voxel_center* centers, unsigned int* offsets, unsigned int* neighbors, unsigned int neighbor_count)
{
    Kokkos::parallel_for("resident_build_stencil", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread_voxel = static_cast<std::uint64_t>(flat);
        if (thread_voxel >= voxels)
            return;
        const auto voxel = static_cast<unsigned int>(thread_voxel);
        const auto nx = grid.extent[0], ny = grid.extent[1];
        const auto x = voxel % nx, y = voxel / nx % ny, z = voxel / nx / ny;
        const unsigned int coordinate[]{x, y, z};
        unsigned int lower[3], upper[3];
        for (unsigned int axis = 0; axis < 3; ++axis)
        {
            lower[axis] = coordinate[axis] == 0 ? 0 : coordinate[axis] - 1;
            upper[axis] = Kokkos::min(coordinate[axis] + 1, grid.extent[axis] - 1);
            const real index = coordinate[axis] + real(0.5);
            const volatile real distance = index * grid.spacing[axis];
            centers[voxel].center[axis] = grid.minimum[axis] + distance;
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
    });
}

static void resident_mark_bin_offsets(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                      const cell_slot* keys, cell_slot count, unsigned int voxels, cell_slot* offsets,
                                      occupied_bins occupied)
{
    Kokkos::parallel_for("resident_mark_bin_offsets", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread_row = static_cast<std::uint64_t>(first) * resident_block + static_cast<std::uint64_t>(flat);
        if (thread_row >= count)
            return;
        const auto row = static_cast<cell_slot>(thread_row);
        const auto key = keys[row];
        if (row == 0 || keys[row - 1] != key)
            offsets[occupied.rank(static_cast<unsigned int>(key))] = row;
        if (row == count - 1 && key != voxels)
            offsets[occupied.rank(voxels)] = count;
    });
}

static void resident_scan_masks(resident_bin_index& index)
{
    const auto* masks = index.masks.data();
    auto* prefixes = index.prefixes.data();
    Kokkos::parallel_scan("occupied_bins", RowRange(ExecutionSpace{}, 0, index.masks.capacity()),
        KOKKOS_LAMBDA(std::size_t i, unsigned int& total, bool final) {
            if (final)
                prefixes[i] = total;
            total += occupied_bins::popcount(masks[i]);
        });
}

// Scan in reverse so an empty voxel inherits its next occupied offset.
struct fill_offsets
{
    using value_type = cell_slot;
    cell_slot* offsets;
    std::size_t last;
    KOKKOS_FUNCTION void init(cell_slot& value) const { value = gpu_no_contact; }
    KOKKOS_FUNCTION void join(cell_slot& a, const cell_slot& b) const { a = Kokkos::min(a, b); }
    KOKKOS_FUNCTION void operator()(std::size_t i, cell_slot& value, bool final) const
    {
        value = Kokkos::min(value, offsets[last - i]);
        if (final)
            offsets[last - i] = value;
    }
};

void resident_pack_diffusion_keys(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                         resident_view view, unsigned int voxels, cell_slot* keys, cell_slot* slots)
{
    Kokkos::parallel_for("resident_pack_diffusion_keys", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread_row = static_cast<std::uint64_t>(first) * resident_block + static_cast<std::uint64_t>(flat);
        if (thread_row >= view.capacity)
            return;
        const auto row = static_cast<cell_slot>(thread_row);
        const auto voxel = row < view.control->count ? resident_secretion_voxel(view, row) : -1;
        keys[row] = voxel < 0 ? voxels : static_cast<unsigned int>(voxel);
        if (slots)
            slots[row] = row;
    });
}

static void resident_prepare_index(gpu_resident_cells& p, resident_bin_index& index,
    std::array<device_buffer<cell_slot>, 2>& row_buffers, unsigned int voxels, bin_layout layout)
{
    index.layout = layout;
    index.key_bits = std::bit_width(voxels);
    const auto offset_count = static_cast<std::size_t>(voxels) + 1;
    for (std::size_t i = 0; i < row_buffers.size(); ++i)
        index.slots[i] = row_buffers[i].data();
    if (layout == bin_layout::sorted_keys)
        return;
    if (layout == bin_layout::occupied)
    {
        const auto words = voxels / 32 + 1;
        index.masks.reserve(words);
        index.prefixes.reserve(words);
        return;
    }
    if (offset_count > row_buffers.front().capacity())
        index.offsets.reserve(offset_count);

}

void resident_prepare_indices(gpu_resident_cells& p)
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
    if (!p.field.devices.multiple())
    {
        const auto bits = std::max(p.diffusion_index.key_bits, p.mechanics_index.key_bits);
        p.voxel_sort.reserve(p.moved_slots, p.bin_keys, p.diffusion_index.slots[0],
                             p.diffusion_index.slots[1], capacity, bits);
    }
    prepare_partitions(p);
}

void resident_build_index(gpu_resident_cells& p, resident_bin_index& index,
    unsigned int voxels, unsigned int blocks)
{
    const auto slots = p.work_rows;
    const auto offset_count = static_cast<std::size_t>(voxels) + 1;
    auto* keys = p.moved_slots;
    auto* rows = index.slots[0];
    auto* alternate = index.slots[1];
    index.staged = false;
    if (p.partitions.active(slots))
    {
        sort_partitions(p, voxels, index);
        keys = p.bin_keys;
        std::swap(rows, alternate);
    }
    else if (p.field.devices.multiple())
        gpu::stable_sort_by_key(ExecutionSpace{}, keys, rows, slots);
    else
        p.voxel_sort.sort(ExecutionSpace{}, keys, p.bin_keys, rows, alternate, slots, index.key_bits);
    index.sorted_slots = rows;
    auto* offsets = index.offsets.data() ? index.offsets.data() : alternate;
    index.ranges = offsets;
    if (index.layout == bin_layout::sorted_keys)
    {
        copy_device(offsets, keys, slots * sizeof(*offsets));
        return;
    }
    if (index.layout == bin_layout::occupied)
        resident_scan_masks(index);
    else if (index.layout == bin_layout::offsets)
        fill_bytes(offsets, 0xff, offset_count * sizeof(*offsets));
    p.field.devices.dispatch(p.cell_scope, blocks,
                             [&](const ExecutionSpace& space, auto first, auto length)
                             {
                                 resident_mark_bin_offsets(space, static_cast<std::size_t>(length) * resident_block,
                                                           first, keys, slots, voxels, offsets, index.occupied());
                             });
    if (index.layout != bin_layout::offsets)
        return;
    Kokkos::parallel_scan("fill_offsets", RowRange(ExecutionSpace{}, 0, offset_count), fill_offsets{offsets, offset_count - 1});
}

void resident_commit_moved_bins(resident_view view, const cell_slot* rows, const cell_slot* count)
{
    Kokkos::parallel_for("resident_commit_moved_bins", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        for (cell_slot i = 0; i < *count; ++i)
            resident_commit_bin(view, rows[i]);
    });
}
} // namespace BioFVM
