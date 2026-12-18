#pragma once

#include "storage/columns.h"
#include "simulation/field/exchange.h"

#include <cstddef>
#include <cstdint>

namespace BioFVM
{
struct secretion_input
{
    real volume;
    resident_type_index type;
    bool live_exchange;
};

static_assert(sizeof(secretion_input) == (sizeof(real) == 4 ? 8 : 16));

static KOKKOS_FUNCTION secretion_input secretion_state(const resident_cell_state& cell)
{
    return {cell.total_volume, cell.type, cell.death < 0 || cell.exchange_pending};
}

static void gather_secretion(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                             resident_view view, const cell_slot* slots, secretion_input* inputs)
{
    Kokkos::parallel_for("gather_secretion", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread_rank = static_cast<std::uint64_t>(first) * resident_block + static_cast<std::uint64_t>(flat);
        if (thread_rank < view.control->count)
        {
            const auto rank = static_cast<cell_slot>(thread_rank);
            inputs[rank] = secretion_state(view.cells[slots[rank]]);
        }
    });
}

static secretion_input* secretion_buffer(gpu_resident_cells& p)
{
    // A movement or phenotype change invalidates the diffusion index and
    // these inputs together. The intervening uptake steps can reuse both.
    static_assert(sizeof(secretion_input) <= sizeof(resident_velocity));
    static_assert(alignof(secretion_input) <= alignof(resident_velocity));
    // Ordered contacts write velocities only after this set of transport
    // steps. The next mechanics pass invalidates the gathered rows.
    if (!p.field.devices.multiple() && !p.implicit_mechanics_bins && !p.ordered_contacts)
        return nullptr;
    return reinterpret_cast<secretion_input*>(p.velocities.data());
}

template <bool sorted_keys>
static void resident_secretion(const ExecutionSpace& space, std::size_t work_items, unsigned int first_block,
                               resident_view view, const cell_slot* ranges, const cell_slot* slots,
                               const secretion_input* inputs, real* density, unsigned int voxels, real dt,
                               real voxel_volume)
{
    Kokkos::parallel_for("resident_secretion", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread = static_cast<std::uint64_t>(first_block) * resident_block + static_cast<std::uint64_t>(flat);
        const auto thread_row = thread / view.substrates_count;
        unsigned int voxel;
        cell_slot first, end, row;
        if (sorted_keys)
        {
            // On sparse grids one thread per run of equal keys owns the voxel.
            // It applies the original stable order, including repeated uptake.
            if (thread_row >= view.control->count)
                return;
            row = static_cast<cell_slot>(thread_row);
            voxel = static_cast<unsigned int>(ranges[row]);
            if (voxel >= voxels || (row && ranges[row - 1] == voxel))
                return;
            first = row;
            end = view.control->count;
        }
        else
        {
            if (thread_row >= voxels || ranges[thread_row] == ranges[thread_row + 1])
                return;
            voxel = static_cast<unsigned int>(thread_row);
            first = ranges[thread_row];
            end = ranges[thread_row + 1];
        }
        const auto substrate = static_cast<unsigned int>(thread % view.substrates_count);
        auto& destination = density[static_cast<std::size_t>(substrate) * voxels + voxel];
        real value = destination;
        for (auto index = first; index < end; ++index)
        {
            if (sorted_keys)
                if (ranges[index] != voxel)
                    break;
            const auto cell = inputs ? inputs[index] : secretion_state(view.cells[slots[index]]);
            const auto& rates = view.substrates[cell.type * view.substrates_count + substrate];
            const auto* column = view.rates[substrate];
            const auto secretion = column ? column[slots[index]] :
                cell.live_exchange ? view.types[cell.type].secretion[substrate] : real(0);
            const auto uptake = cell.live_exchange ? rates.uptake : rates.uptake * real(0.10);
            const auto weight = dt * cell.volume / voxel_volume;
            const auto source = ((real(0) + secretion) * rates.saturation) * weight;
            const auto exported = cell.live_exchange ? (rates.export_rate * dt) * (real(1) / voxel_volume) : real(0);
            value = implicit_exchange(value, source, weight * secretion, weight * uptake) + exported;
        }
        destination = value;
    });
}

template <bool sorted_keys> static void enqueue_secretion(gpu_resident_cells& p, real dt, const secretion_input* inputs)
{
    const auto& index = p.diffusion_index;
    auto& field = p.field;
    const auto rows = sorted_keys ? static_cast<std::size_t>(p.work_rows) :
        static_cast<std::size_t>(field.p.nv);
    const auto scope = p.partitions.active(p.work_rows) ? device_scope::all : field.transport;
    field.devices.dispatch(scope, resident_blocks(rows * field.p.ns),
                           [&](const ExecutionSpace& space, auto first, auto blocks)
                           {
                               resident_secretion<sorted_keys>(space, static_cast<std::size_t>(blocks) * resident_block,
                                                               first, p.view, index.ranges, index.sorted_slots, inputs,
                                                               field.concentrations.data(), field.p.nv, dt,
                                                               p.voxel_volume);
                           });
}
} // namespace BioFVM
