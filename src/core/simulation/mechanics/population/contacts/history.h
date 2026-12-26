#pragma once

#include "simulation/mechanics/contact/geometry.h"
#include "simulation/mechanics/contact/axial_extent.h"
#include "simulation/mechanics/contact/records.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

namespace BioFVM
{
struct resident_contact_geometry
{
    gpu_cell_location* locations;
    mechanics_membership_link* members;
    cell_slot* heads;
    cell_slot* population;
    gpu_cell_id* ids;
    unsigned int voxels;
    real* reach;
    axial_extent* axial;
};

// The spatial workspace lends these columns until the next mechanics pass.
struct contact_pair_columns
{
    resident_pair_cell* pairs;
    single_type_radius* radii;
    spatial_xyz* positions;
};

struct history_requirements
{
    bool snapshots, host_columns, implicit, linked, vertical, variable_reach;
    unsigned int voxels;
};

template<class T> class device_buffer;
template<template<class> class Buffer = device_buffer>
class history_storage
{
    template<template<class> class> friend struct history_binding;
    // The mapped prefix can exceed the live count recorded by the pack kernel.
    // Neither follows slot compaction between mechanics passes.
    cell_slot scheduled{};
    unsigned int voxels{};
    unsigned int* degrees{};
    gpu_cell_id* ids{};
    real* reach{};
    axial_extent* axis{};
    Buffer<gpu_cell_location> locations;
    Buffer<mechanics_membership_link> members;
    Buffer<cell_slot> heads, population;
    Buffer<real> maximum_extent;
    Buffer<float> compact_maximum_extent;

    resident_contact_geometry geometry() const
    {
        return {locations.data(), members.data(), heads.data(), population.data(), ids, voxels, reach, axis};
    }

  public:
    using snapshot_type = contact_snapshot;

    void distribute(auto spread) { spread(locations, members, heads); }
    bool enabled() const { return population.data() != nullptr; }
    cell_slot rows() const { return scheduled; }
    unsigned int* counts() const { return degrees; }
    axial_extent* axial() const { return axis; }
    real* extent() const { return maximum_extent.data(); }
    float* compact_extent() const { return compact_maximum_extent.data(); }

    resident_contact_geometry begin(cell_slot work_rows)
    {
        if (enabled()) scheduled = work_rows;
        return geometry();
    }

    // This earlier segment controls page mapping before any column is restored.
    void checkpoint_rows(auto& archive) { archive.value(scheduled); }

    template<class Archive, class Stream, class Index, class Download, class Upload>
    void checkpoint(Archive& archive, Stream& stream, std::uint64_t epoch, cell_slot limit,
                    contact_pair_columns geometry, Index& index, Download download, Upload upload)
    {
        if (!enabled() || !epoch) return;
        const auto read_scalar = [&]<class T>(const T* source) {
            T value{};
            download(&value, source, sizeof(T));
            return value;
        };
        cell_slot count = archive.loading() ? 0 : read_scalar(population.data());
        archive.value(count);
        if (count > scheduled || scheduled > limit)
            throw std::runtime_error("Invalid checkpoint contact population");
        if (archive.loading())
            upload(population.data(), &count, sizeof(count));

        stream.column(degrees, count);
        stream.column(ids, count);
        if (reach)
            stream.column(reach, count);
        if (axis)
        {
            archive.template expect<std::uint32_t>(0x41584901, "axial contact format");
            stream.column(axis, count);
        }
        stream.column(locations.data(), count);
        stream.column(heads.data(), voxels);
        stream.column(members.data(), count);
        stream.column(geometry.pairs, count);
        stream.column(geometry.radii, count);
        stream.column(geometry.positions, count);
        stream.column(maximum_extent.data(), 1);
        stream.column(compact_maximum_extent.data(), 1);
        if (members.data())
            return;

        auto* slots = index.slots[0];
        auto* ranges = index.offsets.data() ? index.offsets.data() : index.slots[1];
        stream.range(index.sorted_slots, slots, count);
        std::size_t bins = voxels;
        if (index.layout == decltype(index.layout)::occupied)
        {
            const auto words = index.masks.capacity();
            stream.column(index.masks.data(), words);
            stream.column(index.prefixes.data(), words);
            bins = static_cast<std::size_t>(read_scalar(index.prefixes.data() + words - 1)) +
                   std::popcount(read_scalar(index.masks.data() + words - 1));
            if (bins > count || bins > voxels)
                throw std::runtime_error("Invalid occupied bin count in checkpoint");
        }
        stream.range(index.ranges, ranges, bins + 1);
        if (archive.loading())
        {
            index.sorted_slots = slots;
            index.ranges = ranges;
        }
    }

    template<class Download, class Upload, class Write>
    void capture(snapshot_type& snapshot, unsigned int current, std::uint64_t epoch, cell_slot capacity,
                 unsigned int* offsets, unsigned int* targets, Download download, Upload upload, Write write) const
    {
        snapshot.ids.clear();
        snapshot.offsets.clear();
        snapshot.targets.clear();
        if (!current || !enabled() || !epoch) return;

        cell_slot previous{};
        download(&previous, population.data(), sizeof(previous));
        if (previous > scheduled || previous > std::numeric_limits<std::int32_t>::max())
            throw std::length_error("Invalid previous mechanics population");
        const auto count = static_cast<unsigned int>(previous);
        std::vector<unsigned int> sizes(count);
        if (count) download(sizes.data(), degrees, count * sizeof(unsigned int));
        snapshot.offsets.reserve(std::size_t(count) + 1);
        snapshot.offsets.push_back(0);
        for (const auto size : sizes)
        {
            const auto end = std::uint64_t(snapshot.offsets.back()) + size;
            if (end > std::numeric_limits<unsigned int>::max())
                throw std::length_error("Too many contacts in resident CUDA snapshot");
            snapshot.offsets.push_back(static_cast<unsigned int>(end));
        }
        const std::size_t total = snapshot.offsets.back();
        if (total > snapshot.targets.capacity() || total < snapshot.targets.capacity() / 2)
        {
            std::vector<unsigned int>{}.swap(snapshot.targets);
            snapshot.targets.reserve(total + total / 4);
        }
        snapshot.targets.resize(total);
        if (!total) return;
        snapshot.ids.resize(count);
        download(snapshot.ids.data(), ids, count * sizeof(gpu_cell_id));
        const auto& csr = snapshot.offsets;
        upload(offsets, csr.data(), csr.size() * sizeof(unsigned int));
        for (unsigned int first = 0; first < count;)
        {
            const auto limit = static_cast<std::size_t>(csr[first]) + capacity;
            const auto last = std::upper_bound(csr.begin() + first, csr.end(), limit);
            const auto end = static_cast<unsigned int>(last - csr.begin() - 1);
            if (first == end) throw std::logic_error("Contact row exceeds population capacity");
            write(geometry(), count, offsets, targets, first, end);
            download(snapshot.targets.data() + csr[first], targets, (csr[end] - csr[first]) * sizeof(unsigned int));
            first = end;
        }
    }
};

template<template<class> class Buffer = device_buffer>
struct history_binding
{
    using storage_type = history_storage<Buffer>;
    using requirements_type = history_requirements;
    static void bind(const requirements_type& plan, storage_type& storage, auto& columns, cell_slot slots)
    {
        storage.voxels = plan.voxels;
        if (plan.implicit) storage.compact_maximum_extent.reserve(1);
        else storage.maximum_extent.reserve(1);
        if (plan.vertical) storage.axis = columns.template allocate<axial_extent>(slots);
        if (!plan.snapshots) return;
        storage.degrees = columns.template allocate<unsigned int>(slots, plan.host_columns);
        if (!plan.implicit) storage.locations.reserve(slots);
        if (plan.linked)
        {
            storage.members.reserve(slots);
            storage.heads.reserve(plan.voxels);
        }
        storage.ids = columns.template allocate<gpu_cell_id>(slots, plan.host_columns);
        if (plan.variable_reach) storage.reach = columns.template allocate<real>(slots);
        storage.population.reserve(1);
    }
};
}
