#pragma once

#include "simulation/population/phase_scratch.h"

#include <cstdint>

namespace BioFVM
{
// The coarse partition already sends rows to the GPU that will consume
// them. Send just the needed values with that transfer so the local radix
// permutation never needs to gather a full population from peer memory.
struct row_exchange
{
    staged_row<secretion_input>* secretion = nullptr;
    staged_row<resident_pair_cell>* pairs = nullptr;
    spatial_xyz* positions = nullptr;

    KOKKOS_FUNCTION cell_slot send(const resident_view& view, cell_slot slot, cell_slot index) const
    {
        if (secretion)
        {
            const auto value = slot < view.runtime.control->count ? secretion_state(view.cells[slot]) : secretion_input{};
            secretion[index] = {value, slot};
        }
        else if (pairs)
        {
            const bool active = slot < view.runtime.control->count;
            pairs[index] = {active ? resident_force_input(view, slot) : resident_pair_cell{}, slot};
            if (active)
            {
                const auto& xyz = view.kinematics.location(slot).position;
                positions[index] = {{xyz[0], xyz[1], xyz[2]}};
            }
        }
        else
            return slot;
        return index;
    }
};

static row_exchange prepare_exchange(gpu_resident_cells& p, const resident_bin_index& index)
{
    // Full spatial scratch has one position per slot. It is unoccupied
    // before packing forces. Snapshot runs retain that geometry through
    // transport, so they must never stage secretion inputs there.
    // In the wide FP32 build some rows exceed the available stride. In
    // that case sort slot indices and gather directly from the owner.
    if (!p.spatial.implicit_mechanics_bins)
        return {};
    if (&index == &p.keys.mechanics_index && sizeof(staged_row<resident_pair_cell>) <= sizeof(spatial_xyz))
        return {.pairs = mechanics_pair_staging(p),
                .positions = mechanics_position_staging(p)};
    if (&index == &p.keys.diffusion_index && !p.history.enabled() && transport_secretion_scratch(p) &&
        sizeof(staged_row<secretion_input>) <= sizeof(spatial_xyz))
        return {.secretion = transport_row_staging(p)};
    return {};
}

static void order_inputs(const ExecutionSpace& space, std::size_t work_items, unsigned int first, cell_slot rows,
                         row_exchange exchange, cell_slot* slots, cell_slot* position_order, secretion_input* secretion,
                         resident_pair_cell* pairs, single_type_radius* radii)
{
    Kokkos::parallel_for("order_inputs", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread_rank = static_cast<std::uint64_t>(first) * resident_block + static_cast<std::uint64_t>(flat);
        if (thread_rank >= rows)
            return;
        const auto rank = static_cast<cell_slot>(thread_rank);
        const auto index = slots[rank];
        if (exchange.secretion)
        {
            const auto data = exchange.secretion[index];
            slots[rank] = data.slot;
            secretion[rank] = data.value;
        }
        else
        {
            const auto data = exchange.pairs[index];
            slots[rank] = data.slot;
            position_order[rank] = index;
            if (radii)
                radii[rank] = {data.value.radius};
            else
                pairs[rank] = data.value;
        }
    });
}

static void order_positions(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                            const resident_control* control, const cell_slot* order, const spatial_xyz* input,
                            spatial_xyz* output)
{
    Kokkos::parallel_for("order_positions", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread_rank = static_cast<std::uint64_t>(first) * resident_block + static_cast<std::uint64_t>(flat);
        if (thread_rank < control->count)
        {
            const auto rank = static_cast<cell_slot>(thread_rank);
            output[rank] = input[order[rank]];
        }
    });
}

static void finish_exchange(gpu_resident_cells& p, row_exchange exchange,
    cell_slot* slots, cell_slot* alternate_keys)
{
    auto& devices = p.execution.field.devices;
    const auto blocks = resident_blocks(p.execution.work_rows);
    devices.dispatch(blocks,
                     [&](const ExecutionSpace& space, auto first, auto count)
                     {
                         order_inputs(space, static_cast<std::size_t>(count) * resident_block, first, p.execution.work_rows,
                                      exchange, slots, alternate_keys, transport_secretion_scratch(p), p.spatial.pairs.data(), p.spatial.radii);
                     });
    // All readers of staged pairs have finished. Replace that same memory
    // with the pre-move positions. The movement buffer is then free again.
    if (exchange.positions)
        devices.dispatch(blocks,
                         [&](const ExecutionSpace& space, auto first, auto count)
                         {
                             order_positions(space, static_cast<std::size_t>(count) * resident_block, first,
                                             p.view.runtime.control, alternate_keys, exchange.positions, p.keys.sorted_positions);
                         });
}
} // namespace BioFVM
