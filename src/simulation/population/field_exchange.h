#pragma once

#include "storage/columns.h"
#include "phase_scratch.h"
#include "simulation/field/exchange.h"

#include <cstddef>
#include <cstdint>

namespace BioFVM
{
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

template <bool sorted_keys, bool extended_exchange>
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
            const auto slot = slots[index];
            const auto cell = inputs ? inputs[index] : secretion_state(view.cells[slot]);
            const auto* column = view.rates[substrate];
            const auto secretion = column ? column[slot] :
                cell.live_exchange ? view.types[cell.type].secretion[substrate] : real(0);
            const auto weight = dt * cell.volume / voxel_volume;
            if constexpr (!extended_exchange)
            {
                const auto& rates = view.substrates[cell.type * view.substrates_count + substrate];
                const auto source = ((real(0) + secretion) * rates.saturation) * weight;
                const auto uptake = cell.live_exchange ? rates.uptake : rates.uptake * real(0.10);
                const auto exported = cell.live_exchange ?
                    (rates.export_rate * dt) * (real(1) / voxel_volume) : real(0);
                value = implicit_exchange(value, source, weight * secretion, weight * uptake) + exported;
            }
            else
            {
                const auto profile = view.substrate_profiles ? view.substrate_profiles[slot] : 0;
                const auto rates_row = profile ? profile - 1 : cell.type;
                auto rates = view.substrates[static_cast<std::size_t>(rates_row) * view.substrates_count + substrate];
                if (!cell.live_exchange)
                {
                    rates.uptake *= real(0.10);
                    rates.export_rate = 0;
                }
                if (view.rule_program.changes_exchange_parameters)
                {
                    const auto& cache = view.rule_program.rates;
                    const auto* values = view.rule_state.rates_at(slot);
                    rates.uptake = cache.resolve(cell.type, {resident_behavior::uptake, substrate}, values, rates.uptake);
                    rates.saturation = cache.resolve(cell.type, {resident_behavior::secretion_target, substrate}, values, rates.saturation);
                    rates.export_rate = cache.resolve(cell.type, {resident_behavior::export_rate, substrate}, values, rates.export_rate);
                }
                const auto source = ((real(0) + secretion) * rates.saturation) * weight;
                const auto exported = (rates.export_rate * dt) * (real(1) / voxel_volume);
                const auto next = implicit_exchange(value, source, weight * secretion, weight * rates.uptake) + exported;
                if (view.internalized_substrates)
                    view.internalized_at(slot)[substrate] += (value - next) * voxel_volume;
                value = next;
            }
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
                               const auto launch = [&]<bool extended_exchange>() {
                                   resident_secretion<sorted_keys, extended_exchange>(
                                       space, static_cast<std::size_t>(blocks) * resident_block,
                                       first, p.view, index.ranges, index.sorted_slots, inputs,
                                       field.concentrations.data(), field.p.nv, dt, p.voxel_volume);
                               };
                               if (p.view.substrate_profiles || p.view.internalized_substrates ||
                                   p.view.rule_program.changes_exchange_parameters)
                                   launch.template operator()<true>();
                               else
                                   launch.template operator()<false>();
                           });
}
} // namespace BioFVM
