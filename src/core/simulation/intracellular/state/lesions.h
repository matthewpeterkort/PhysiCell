#pragma once

#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/pools.h"
#include "simulation/cell/replication/repair/lesions.h"

namespace BioFVM
{
struct lesion_partition
{
    const chemical_profile& profile;
    const resident_pools& pools;
    bool reverse;
};

class resident_lesions
{
    template<template<class> class> friend struct lesions_binding;
    lesion_value* rows{};
    unsigned int width{};
    const lesion_parameters* classes{};
    const repair_parameters* routes{};

    PC_HOST_DEVICE lesion_value* write_row(cell_slot slot) const
    {
        return width ? rows + static_cast<std::size_t>(slot) * width : nullptr;
    }

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    using snapshot_type = resident_lesions_snapshot;
    using division_input = lesion_partition;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE unsigned columns() const { return width; }
    PC_HOST_DEVICE const lesion_value* row(cell_slot slot) const { return write_row(slot); }
    PC_HOST_DEVICE lesion_value* row(cell_slot slot) { return write_row(slot); }

    PC_HOST_DEVICE const lesion_parameters* parameters() const { return classes; }

    PC_HOST_DEVICE lesion_ledger ledger(cell_slot slot, const chemical_profile& p) const
    {
        return {classes + p.lesion_first, routes, write_row(slot), p.lesion_end - p.lesion_first};
    }

    PC_HOST_DEVICE void seed(cell_slot slot, const chemical_profile& profile) const
    {
        if (!rows) return;
        for (unsigned i = 0; i < width; ++i) write_row(slot)[i] = {};
        ledger(slot, profile).seed();
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const division_input& input) const
    {
        if (!rows) return;
        const auto& [profile, pools, reverse] = input;
        for (unsigned i = 0; i < width; ++i) write_row(to)[i] = {};
        auto current = ledger(from, profile);
        current.divide(write_row(to), reverse);
        current.carriers([&](unsigned pool, unsigned low) {
            const double total = double(pools.internal(from, pool)) + pools.internal(to, pool);
            auto& remaining = write_row(from)[low].count;
            write_row(to)[low].count = remaining * (total > 0 ? pools.internal(to, pool) / total : 0.5);
            remaining -= write_row(to)[low].count;
        });
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned i = 0; i < width; ++i)
            write_row(to)[i] = row(from)[i];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (rows) stream.column(rows, static_cast<std::size_t>(count) * width);
    }

    template<class Archive> void check_format(Archive& archive) const
    {
        if (!enabled()) return;
        archive.template expect<std::uint32_t>(0x4c455302, "lesion class format");
        archive.template expect<std::uint32_t>(width, "lesion columns");
    }

    template<class Download> void capture(snapshot_type& snapshot, cell_slot count, Download download) const
    {
        auto& values = snapshot.values;
        values.resize(enabled() ? static_cast<std::size_t>(count) * width : 0);
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(lesion_value));
    }
};
}
