#pragma once

#include "phenotype.h"
#include "simulation/extensions/dispatch.h"

#include <algorithm>
#include <cstddef>

namespace BioFVM
{
// The slot remains global even when only a batch of its volume column
// is on device. Cell IDs, rates, positions and RNG keys use that slot.
template<class Rule>
static void update_host_volumes(const ExecutionSpace& owner, gpu_resident_cells& p, real dt, real time,
                                cell_slot first, cell_slot end, Rule rule)
{
    auto& pipeline = p.volume_staging.local_pipeline(owner);
    pipeline.ready.record(pipeline.owner);
    std::size_t submitted = 0;
    while (first < end)
    {
        const auto rows = std::min<cell_slot>(volume_pipeline::batch_size, end - first);
        const auto index = submitted % pipeline.buffers.size();
        const auto& space = pipeline.spaces[index];
        if (submitted < pipeline.spaces.size())
            pipeline.ready.wait(space);
        auto* host = p.view.volumes.tail + (first - p.view.volumes.first_host);
        auto* device = pipeline.buffers[index].data();
        Kokkos::View<volume_components*, Kokkos::SharedHostPinnedSpace, Kokkos::MemoryUnmanaged> source(host, rows);
        Kokkos::View<volume_components*, DeviceSpace, Kokkos::MemoryUnmanaged> staging(device, rows);
        Kokkos::deep_copy(space, staging, source);
        auto view = p.view;
        view.volumes = {.tail = device, .first_host = first};
        resident_phenotype(space, rows,
            0, view, p.field.concentrations.data(), p.field.p.nv, dt, p.phenotype_epoch, first, rows, rule,
            p.field.p.nx, p.field.p.ny, p.field.p.nz, p.spacing, time);
        Kokkos::deep_copy(space, source, staging);
        ++submitted;
        first += rows;
    }

    for (std::size_t i = 0; i < std::min(submitted, pipeline.spaces.size()); ++i)
    {
        pipeline.completed[i].record(pipeline.spaces[i]);
        pipeline.completed[i].wait(pipeline.owner);
    }
}

template<class Rule>
static void dispatch_phenotype_rows(gpu_resident_cells& p, real dt, real time, Rule rule)
{
    static_assert(std::is_trivially_copyable_v<Rule>, "Device rules must be passed by value");
    auto& field = p.field;
    auto& group = field.devices;
    const auto split = p.view.volumes.first_host;
    // Directly mapped access is sufficient for small tails. Avoid a count
    // read and skip allocating copy queues until enough rows are active.
    const bool stage = p.view.volumes.tail && p.work_rows > split &&
        p.work_rows - split > static_cast<cell_slot>(group.size()) * volume_pipeline::batch_size;
    const auto active = stage ? resident_cell_count(p) : p.work_rows;
    const auto prefix = stage ? std::min(split, active) : active;
    group.dispatch(p.cell_scope, resident_blocks(prefix),
                   [&](const ExecutionSpace& space, auto first, auto count)
                   {
                       resident_phenotype(space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                          field.concentrations.data(), field.p.nv, dt, p.phenotype_epoch, 0, prefix,
                                          rule, field.p.nx, field.p.ny, field.p.nz, p.spacing, time);
                   });
    if (prefix == active)
        return;
    group.dispatch(resident_blocks(active - prefix), [&](const ExecutionSpace& space, auto first, auto blocks) {
        const auto first_block = static_cast<cell_slot>(first);
        const auto end = std::min<cell_slot>(active, split +
            (first_block + blocks) * resident_block);
        update_host_volumes(space, p, dt, time, split + first_block * resident_block, end, rule);
    });
}
static void update_phenotype_rows(gpu_resident_cells& p, real dt, real time)
{
    if (p.extensions)
        dispatch_phenotype_rows(p, dt, time, p.extensions->phenotype());
    else
        dispatch_phenotype_rows(p, dt, time, extensions::NoPhenotype{});
}
} // namespace BioFVM
