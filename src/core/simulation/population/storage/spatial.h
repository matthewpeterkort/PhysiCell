#pragma once

#include "gpu/voxel_sort_workspace.h"
#include "simulation/cell/types.h"
#include "simulation/mechanics/contact/forces.h"
#include "simulation/population/storage/column_storage.h"
#include "simulation/contracts/binding.h"

namespace BioFVM
{
struct resident_spatial_membership
{
    cell_slot* heads{};
    cell_slot* tails{};
    mechanics_membership_link* members{};

    KOKKOS_FUNCTION void generate(cell_slot slot, int voxel, bool distributed) const
    {
        if (!members) return;
        members[slot] = {gpu_no_contact, gpu_no_contact, voxel};
        if (voxel >= 0) members[slot].next = exchange_slot(heads + voxel, slot, distributed);
    }

    KOKKOS_FUNCTION void replace_bin_slot(cell_slot slot, mechanics_membership_link link) const
    {
        if (link.voxel < 0)
            return;
        if (link.previous == gpu_no_contact)
            heads[link.voxel] = slot;
        else
            members[link.previous].next = slot;
        if (link.next == gpu_no_contact)
            tails[link.voxel] = slot;
        else
            members[link.next].previous = slot;
    }

    KOKKOS_FUNCTION void relocate_bin(cell_slot tail, cell_slot slot) const
    {
        if (!members) return;
        const auto member = members[tail];
        members[slot] = member;
        replace_bin_slot(slot, member);
    }

    KOKKOS_FUNCTION void remove_from_bin(cell_slot slot) const
    {
        if (!members)
            return;
        auto& member = members[slot];
        if (member.voxel < 0)
            return;
        const auto tail = tails[member.voxel];
        const auto previous = members[tail].previous;
        tails[member.voxel] = previous;
        if (previous == gpu_no_contact)
            heads[member.voxel] = gpu_no_contact;
        else
            members[previous].next = gpu_no_contact;
        if (tail != slot)
        {
            members[tail] = member;
            replace_bin_slot(tail, member);
        }
        member = {gpu_no_contact, gpu_no_contact, -1};
    }

    KOKKOS_FUNCTION void append_to_bin(cell_slot slot, int voxel) const
    {
        if (!members)
            return;
        if (voxel < 0)
        {
            members[slot] = {gpu_no_contact, gpu_no_contact, -1};
            return;
        }
        const auto previous = tails[voxel];
        members[slot] = {gpu_no_contact, previous, voxel};
        if (previous == gpu_no_contact)
            heads[voxel] = slot;
        else
            members[previous].next = slot;
        tails[voxel] = slot;
    }

    void checkpoint(auto& stream, cell_slot rows, unsigned voxels) const
    {
        stream.column(heads, voxels);
        stream.column(tails, voxels);
        stream.column(members, rows);
    }
};

static_assert(DeviceRecord<resident_spatial_membership>);
static_assert(sizeof(spatial_xyz) == 3 * sizeof(coordinate));

enum class bin_layout { offsets, occupied, sorted_keys };

struct bin_key_writer
{
    cell_slot* keys{};
    cell_slot* slots{};
    unsigned int* masks{};

    KOKKOS_FUNCTION void write(cell_slot row, int voxel, unsigned int voxels, bool distributed) const
    {
        const auto bin = voxel < 0 ? voxels : static_cast<unsigned int>(voxel);
        keys[row] = bin;
        if (slots) slots[row] = row;
        if (masks && voxel >= 0)
            set_bits(masks + bin / 32, 1u << (bin % 32), distributed);
    }
};

struct resident_bin_index
{
    bin_layout layout = bin_layout::offsets;
    int key_bits = 0;
    device_buffer<cell_slot> offsets;
    device_buffer<unsigned int> masks, prefixes;
    const cell_slot* ranges = nullptr;
    std::array<cell_slot*, 2> slots{};
    const cell_slot* sorted_slots = nullptr;
    bool staged = false;

    occupied_bins occupied() const { return {masks.data(), prefixes.data()}; }
};

struct partition_workspace
{
    std::vector<cell_slot> boundaries;

    // A partitioned sort needs two scatters, a scan, and a host read of
    // the partition boundaries before the local sorts.
    cell_slot minimum_rows = 0;
    bool active(cell_slot rows) const { return minimum_rows && rows >= minimum_rows; }
};

struct resident_removals
{
    cell_slot* slots;
    cell_slot* indices;

    KOKKOS_FUNCTION void retarget(cell_slot from, cell_slot to) const
    {
        const auto rank = indices[from];
        slots[rank] = to;
        indices[to] = rank;
    }
};

struct spatial_storage
{
    device_buffer<real> voxel_reach;
    device_buffer<float> block_reach;
    device_buffer<gpu_pair_voxel_center> centers;
    device_buffer<resident_pair_cell> pairs;
    single_type_radius* radii{};
    device_buffer<unsigned int> neighbor_offsets, neighbors;
    device_buffer<cell_slot> heads, tails;
    device_buffer<mechanics_membership_link> members;
    unsigned int mechanics_voxels{};
    bool implicit_mechanics_bins{};

    void initialize_membership(const gpu_pair_membership& membership, cell_slot count, cell_slot capacity, bool generated)
    {
        members.reserve(capacity);
        if (generated)
        {
            heads.reserve(mechanics_voxels);
            tails.reserve(mechanics_voxels);
            fill_bytes(heads.data(), 0xff, mechanics_voxels * sizeof(cell_slot));
            fill_bytes(tails.data(), 0xff, mechanics_voxels * sizeof(cell_slot));
            return;
        }
        std::vector<mechanics_membership_link> initial_members(count, {gpu_no_contact, gpu_no_contact, -1});
        std::vector<cell_slot> initial_heads(mechanics_voxels, gpu_no_contact), initial_tails = initial_heads;
        for (unsigned int voxel = 0; voxel < mechanics_voxels; ++voxel)
        {
            const auto begin = membership.offsets[voxel];
            const auto end = membership.offsets[voxel + 1];
            for (auto i = begin; i < end; ++i)
            {
                const auto slot = membership.cells[i];
                initial_members[slot] = {i + 1 == end ? gpu_no_contact : membership.cells[i + 1],
                    i == begin ? gpu_no_contact : membership.cells[i - 1], static_cast<int>(voxel)};
            }
            if (begin != end)
            {
                initial_heads[voxel] = membership.cells[begin];
                initial_tails[voxel] = membership.cells[end - 1];
            }
        }
        heads.upload(initial_heads);
        tails.upload(initial_tails);
        members.upload(initial_members);
    }

    resident_spatial_membership bind() { return {heads.data(), tails.data(), members.data()}; }

    void checkpoint(auto& stream, cell_slot count)
    {
        bind().checkpoint(stream, count, mechanics_voxels);
        stream.column(voxel_reach.data(), mechanics_voxels);
    }

    void distribute(auto spread)
    {
        spread(pairs, voxel_reach, block_reach, centers, neighbor_offsets, neighbors, heads, tails, members);
    }
};

struct spatial_workspace_storage
{
    using host_lifetime = population_workspace;
    device_buffer<unsigned char> spatial_scratch;
    spatial_xyz* sorted_positions{};
    device_buffer<cell_slot> moved_count;
    std::array<device_buffer<cell_slot>, 2> key_storage;
    gpu::voxel_sort_workspace voxel_sort;
    cell_slot* moved_slots{};
    cell_slot* bin_keys{};
    std::array<device_buffer<cell_slot>, 2> bin_rows, snapshot_bin_rows;
    resident_bin_index mechanics_index, diffusion_index, sheet_rule_index;
    partition_workspace partitions;
    bool diffusion_index_dirty = true;

    // Scratch aliases are valid only until the next index build. History
    // keeps its own row buffers across diffusion passes.
    void reset() { diffusion_index_dirty = true; }

    bin_key_writer begin_index(resident_bin_index& index, cell_slot rows)
    {
        if (index.masks.data())
            fill_bytes(index.masks.data(), 0, index.masks.capacity() * sizeof(unsigned int));
        return {moved_slots, partitions.active(rows) ? nullptr : index.slots.front(), index.masks.data()};
    }

    void distribute(auto spread)
    {
        spread(spatial_scratch);
        for (auto* index : {&diffusion_index, &mechanics_index})
            spread(index->offsets, index->masks, index->prefixes);
        for (auto* columns : {&key_storage, &bin_rows, &snapshot_bin_rows})
            spread(columns->front(), columns->back());
    }

    void reserve(column_storage& columns, cell_slot capacity, bool implicit, bool history, bool multiple)
    {
        const auto occupied = columns.occupied_rows();
        moved_count.reserve(1);
        const bool reuse = implicit && !history && !multiple;
        if (implicit && history && columns.paged())
            sorted_positions = columns.allocate<spatial_xyz>(capacity);
        else if (implicit)
        {
            const auto stride = reuse ? std::max(sizeof(spatial_xyz), 2 * sizeof(cell_slot)) : sizeof(spatial_xyz);
            spatial_scratch.reserve(capacity * stride, occupied * stride);
            sorted_positions = reinterpret_cast<spatial_xyz*>(spatial_scratch.data());
        }
        if (reuse)
        {
            moved_slots = reinterpret_cast<cell_slot*>(spatial_scratch.data());
            bin_keys = moved_slots + capacity;
        }
        else
        {
            for (auto& keys : key_storage)
                keys.reserve(static_cast<std::size_t>(capacity) + 1, occupied);
            moved_slots = key_storage[0].data();
            bin_keys = key_storage[1].data();
        }
    }

    // Commit follows sorting. Its reverse index borrows the dead radix keys.
    resident_removals removals() const { return {moved_slots, bin_keys}; }
};
}
