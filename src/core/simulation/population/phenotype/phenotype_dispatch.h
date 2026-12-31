#pragma once

#include "phenotype.h"

#include <algorithm>
#include <cstddef>

namespace BioFVM
{
// The slot remains global even when only a batch of its volume column
// is on device. Cell IDs, rates, positions and RNG keys use that slot.
static void update_host_volumes(const ExecutionSpace& owner, gpu_resident_cells& p, real dt, real time,
                                cell_slot first, cell_slot end)
{
    auto& pipeline = p.volume.staging.local_pipeline(owner);
    pipeline.ready.record(pipeline.owner);
    std::size_t submitted = 0;
    while (first < end)
    {
        const auto rows = std::min<cell_slot>(volume_pipeline::batch_size, end - first);
        const auto index = submitted % pipeline.buffers.size();
        const auto& space = pipeline.spaces[index];
        if (submitted < pipeline.spaces.size())
            pipeline.ready.wait(space);
        auto* host = p.view.volume.host_tail() + (first - p.view.volume.split());
        auto* device = pipeline.buffers[index].data();
        Kokkos::View<volume_components*, Kokkos::SharedHostPinnedSpace, Kokkos::MemoryUnmanaged> source(host, rows);
        Kokkos::View<volume_components*, DeviceSpace, Kokkos::MemoryUnmanaged> staging(device, rows);
        Kokkos::deep_copy(space, staging, source);
        auto view = p.view;
        view.volume.stage(device, first);
        resident_phenotype(space, rows,
            0, view, p.execution.field.concentrations.data(), p.execution.field.p.nv, dt, p.clocks.phenotype_epoch, first, rows,
            p.execution.field.p.nx, p.execution.field.p.ny, p.execution.field.p.nz, p.execution.spacing, time,
            p.sheet.rule_signals());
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

static void update_phenotype_rows(gpu_resident_cells& p, real dt, real time)
{
    auto& field = p.execution.field;
    auto& group = field.devices;
    const auto split = p.view.volume.split();
    // Directly mapped access is sufficient for small tails. Avoid a count
    // read and skip allocating copy queues until enough rows are active.
    const bool stage = p.view.volume.host_tail() && p.execution.work_rows > split &&
        p.execution.work_rows - split > static_cast<cell_slot>(group.size()) * volume_pipeline::batch_size;
    const auto active = stage ? resident_cell_count(p) : p.execution.work_rows;
    const auto prefix = stage ? std::min(split, active) : active;
    group.dispatch(p.execution.cell_scope, resident_blocks(prefix),
                   [&](const ExecutionSpace& space, auto first, auto count)
                   {
                       resident_phenotype(space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                          field.concentrations.data(), field.p.nv, dt, p.clocks.phenotype_epoch, 0, prefix,
                                          field.p.nx, field.p.ny, field.p.nz, p.execution.spacing, time, p.sheet.rule_signals());
                   });
    if (prefix == active)
        return;
    group.dispatch(resident_blocks(active - prefix), [&](const ExecutionSpace& space, auto first, auto blocks) {
        const auto first_block = static_cast<cell_slot>(first);
        const auto end = std::min<cell_slot>(active, split +
            (first_block + blocks) * resident_block);
        update_host_volumes(space, p, dt, time, split + first_block * resident_block, end);
    });
}
} // namespace BioFVM
