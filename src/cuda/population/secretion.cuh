#pragma once

#include "columns.cuh"

#include <cstddef>

namespace BioFVM
{
template<bool sorted_keys>
static __global__ void resident_secretion(resident_view view, const unsigned int* ranges, const unsigned int* slots,
                                          double* density, unsigned int voxels, double dt, double voxel_volume)
{
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto row = thread / view.substrates_count;
    unsigned int voxel, first, end;
    if constexpr (sorted_keys)
    {
        // On sparse grids one thread per run of equal keys owns the voxel.
        // It applies the original stable order, including repeated uptake.
        if (row >= view.control->count)
            return;
        voxel = ranges[row];
        if (voxel >= voxels || (row && ranges[row - 1] == voxel))
            return;
        first = row;
        end = view.control->count;
    }
    else
    {
        if (row >= voxels || ranges[row] == ranges[row + 1])
            return;
        voxel = row;
        first = ranges[row];
        end = ranges[row + 1];
    }
    const auto substrate = thread % view.substrates_count;
    auto& destination = density[substrate * voxels + voxel];
    double value = destination;
    for (auto index = first; index < end; ++index)
    {
        if constexpr (sorted_keys)
            if (ranges[index] != voxel)
                break;
        const auto slot = slots[index];
        const auto& cell = view.cells[slot];
        const auto& rates = view.substrates[cell.type * view.substrates_count + substrate];
        const auto secretion = resident_secretion_rate(view, slot, substrate);
        const auto uptake = cell.death < 0 ? rates.uptake : rates.uptake * 0.10;
        const auto weight = dt * cell.phenotype.total / voxel_volume;
        const auto source = ((0.0 + secretion) * rates.saturation) * weight;
        double denominator = 1.0 + weight * secretion;
        denominator += weight * uptake;
        const auto exported = cell.death < 0 ? (rates.export_rate * dt) * (1.0 / voxel_volume) : 0.0;
        value = (value + source) / denominator + exported;
    }
    destination = value;
}

template<bool sorted_keys>
static void enqueue_secretion(gpu_resident_cells& p, double dt)
{
    const auto& index = p.diffusion_index;
    auto& field = p.field;
    const std::size_t rows = sorted_keys ? p.work_rows : field.p.nv;
    resident_secretion<sorted_keys><<<resident_blocks(rows * field.p.ns), resident_block>>>(
        p.view, index.ranges, index.sorted_slots, field.concentrations.data(), field.p.nv, dt, p.voxel_volume);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace BioFVM
