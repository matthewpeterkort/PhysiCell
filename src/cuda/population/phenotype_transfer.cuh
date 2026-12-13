#pragma once

#include "phenotype.cuh"
#include "../extensions/dispatch.cuh"

#include <algorithm>
#include <cstddef>

namespace BioFVM
{
// The slot remains global even when only a batch of its volume column
// is on device. Cell IDs, rates, positions and RNG keys use that slot.
template<class Rule>
static void update_host_volumes(gpu_resident_cells& p, real dt, cell_slot first, cell_slot end, Rule rule)
{
    auto& pipeline = p.volume_staging.local_pipeline();
    CUDA_CHECK(cudaEventRecord(pipeline.ready));
    std::size_t submitted = 0;
    while (first < end)
    {
        const auto rows = std::min<cell_slot>(volume_pipeline::batch_size, end - first);
        auto& batch = pipeline.batches[submitted % pipeline.batches.size()];
        if (submitted < pipeline.batches.size())
            CUDA_CHECK(cudaStreamWaitEvent(batch.stream, pipeline.ready, 0));
        auto* host = p.view.volumes.tail + (first - p.view.volumes.first_host);
        auto* device = batch.contents.data();
        const auto bytes = static_cast<std::size_t>(rows) * sizeof(volume_components);
        CUDA_CHECK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, batch.stream));
        auto view = p.view;
        view.volumes = {.tail = device, .first_host = first};
        resident_phenotype<<<resident_blocks(rows), resident_block, 0, batch.stream>>>(
            0, view, p.field.concentrations.data(), p.field.p.nv, dt, p.phenotype_epoch, first, rows, rule);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, batch.stream));
        ++submitted;
        first += rows;
    }

    // The default stream joins each queue before any birth, removal or
    // interaction can copy or change an endpoint in the host column.
    for (std::size_t i = 0; i < std::min(pipeline.batches.size(), submitted); ++i)
    {
        auto& batch = pipeline.batches[i];
        CUDA_CHECK(cudaEventRecord(batch.finished, batch.stream));
        CUDA_CHECK(cudaStreamWaitEvent(nullptr, batch.finished, 0));
    }
}

template<class Rule>
static void dispatch_phenotype_rows(gpu_resident_cells& p, real dt, Rule rule)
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
    group.dispatch(p.cell_scope, resident_blocks(prefix), [&](auto first, auto count) {
        resident_phenotype<<<count, resident_block>>>(first, p.view, field.concentrations.data(),
            field.p.nv, dt, p.phenotype_epoch, 0, prefix, rule);
    });
    if (prefix == active)
        return;
    group.dispatch(resident_blocks(active - prefix), [&](auto first, auto blocks) {
        const auto first_block = static_cast<cell_slot>(first);
        const auto end = std::min<cell_slot>(active, split +
            (first_block + blocks) * resident_block);
        update_host_volumes(p, dt, split + first_block * resident_block, end, rule);
    });
}
static void update_phenotype_rows(gpu_resident_cells& p, real dt)
{
    if (p.extensions)
        dispatch_phenotype_rows(p, dt, p.extensions->phenotype());
    else
        dispatch_phenotype_rows(p, dt, extensions::NoPhenotype{});
}
} // namespace BioFVM
