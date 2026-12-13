#pragma once

#include "columns.cuh"

#include <cstddef>

namespace BioFVM
{
struct secretion_input
{
    double volume;
    unsigned int type;
    bool alive;
};

static __device__ secretion_input secretion_state(const resident_cell_state& cell)
{
    return {cell.total_volume, cell.type, cell.death < 0};
}

static __global__ void gather_secretion(unsigned int first, resident_view view,
    const unsigned int* slots, secretion_input* inputs)
{
    const auto rank = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (rank < view.control->count)
        inputs[rank] = secretion_state(view.cells[slots[rank]]);
}

static secretion_input* secretion_buffer(gpu_resident_cells& p)
{
    // A movement or phenotype change invalidates the diffusion index and
    // these inputs together. The intervening uptake steps can reuse both.
    static_assert(sizeof(secretion_input) <= sizeof(resident_velocity));
    static_assert(alignof(secretion_input) <= alignof(resident_velocity));
    if (!p.field.devices.multiple() || p.fixed_cells_per_type)
        return nullptr;
    return reinterpret_cast<secretion_input*>(p.velocities.data());
}

template<bool sorted_keys>
static __global__ void resident_secretion(unsigned int first_block, resident_view view,
                                          const unsigned int* ranges, const unsigned int* slots,
                                          const secretion_input* inputs, unsigned int fixed_cells_per_type,
                                          double* density, unsigned int voxels, double dt, double voxel_volume)
{
    const auto thread = static_cast<std::size_t>(first_block + blockIdx.x) * blockDim.x + threadIdx.x;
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
        const auto cell = [&] {
            if (!fixed_cells_per_type)
                return inputs ? inputs[index] : secretion_state(view.cells[slots[index]]);
            // The fixed-volume proof excludes death, migration between types
            // and slot reordering. Mutable secretion rates still use the slot.
            const auto type = slots[index] / fixed_cells_per_type;
            return secretion_input{view.types[type].seed_volume, type, true};
        }();
        const auto& rates = view.substrates[cell.type * view.substrates_count + substrate];
        const auto column = view.rates.columns[substrate];
        const auto secretion = column >= 0 ? resident_rate_at(view, slots[index], column) :
            cell.alive ? view.types[cell.type].secretion[substrate] : 0.0;
        const auto uptake = cell.alive ? rates.uptake : rates.uptake * 0.10;
        const auto weight = dt * cell.volume / voxel_volume;
        const auto source = ((0.0 + secretion) * rates.saturation) * weight;
        double denominator = 1.0 + weight * secretion;
        denominator += weight * uptake;
        const auto exported = cell.alive ? (rates.export_rate * dt) * (1.0 / voxel_volume) : 0.0;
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
    const auto scope = p.partitions.active(p.work_rows) ? device_scope::all : field.transport;
    field.devices.dispatch(scope, resident_blocks(rows * field.p.ns), [&](auto first, auto blocks) {
        resident_secretion<sorted_keys><<<blocks, resident_block>>>(first, p.view, index.ranges,
            index.sorted_slots, secretion_buffer(p), p.fixed_cells_per_type,
            field.concentrations.data(), field.p.nv, dt, p.voxel_volume);
    });
}
} // namespace BioFVM
