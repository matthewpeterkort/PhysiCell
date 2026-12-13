#pragma once

#include "../population/secretion.cuh"

namespace BioFVM
{
template<class T>
struct staged_row
{
    T value;
    unsigned int slot;
};

// The coarse partition already sends rows to the GPU that will consume
// them. Send just the needed values with that transfer so the local radix
// permutation never needs to gather a full population from peer memory.
struct row_exchange
{
    staged_row<secretion_input>* secretion = nullptr;
    staged_row<resident_pair_cell>* pairs = nullptr;
    spatial_xyz* positions = nullptr;

    __device__ unsigned int send(const resident_view& view, unsigned int slot, unsigned int index) const
    {
        if (secretion)
        {
            const auto value = slot < view.control->count ? secretion_state(view.cells[slot]) : secretion_input{};
            secretion[index] = {value, slot};
        }
        else if (pairs)
        {
            const bool active = slot < view.control->count;
            pairs[index] = {active ? resident_force_input(view, slot) : resident_pair_cell{}, slot};
            if (active)
            {
                const auto& xyz = view.locations[slot].position;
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
    static_assert(sizeof(staged_row<resident_pair_cell>) <= sizeof(spatial_xyz));
    static_assert(sizeof(staged_row<secretion_input>) <= sizeof(spatial_xyz));
    static_assert(sizeof(spatial_xyz) == sizeof(resident_velocity));
    if (!p.spatial_work || p.slab_capacity || !p.key_storage.front().data())
        return {};
    auto* space = p.sorted_positions;
    if (&index == &p.mechanics_index)
        return {.pairs = reinterpret_cast<staged_row<resident_pair_cell>*>(space),
                .positions = reinterpret_cast<spatial_xyz*>(p.velocities.data())};
    if (!p.capture_contacts && secretion_buffer(p))
        return {.secretion = reinterpret_cast<staged_row<secretion_input>*>(space)};
    return {};
}

static __global__ void order_inputs(unsigned int first, unsigned int rows, row_exchange exchange,
    unsigned int* slots, unsigned int* position_order, secretion_input* secretion,
    resident_pair_cell* pairs, single_type_radius* radii)
{
    const auto rank = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (rank >= rows)
        return;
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
}

static __global__ void order_positions(unsigned int first, const resident_control* control,
    const unsigned int* order, const spatial_xyz* input, spatial_xyz* output)
{
    const auto rank = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (rank < control->count)
        output[rank] = input[order[rank]];
}

static void finish_exchange(gpu_resident_cells& p, row_exchange exchange,
    unsigned int* slots, unsigned int* alternate_keys)
{
    auto& devices = p.field.devices;
    const auto blocks = resident_blocks(p.work_rows);
    devices.dispatch(blocks, [&](auto first, auto count) {
        order_inputs<<<count, resident_block>>>(first, p.work_rows, exchange, slots, alternate_keys,
            secretion_buffer(p), p.pairs.data(), p.radii);
    });
    // All readers of staged pairs have finished. Replace that same memory
    // with the pre-move positions. The movement buffer is then free again.
    if (exchange.positions)
        devices.dispatch(blocks, [&](auto first, auto count) {
            order_positions<<<count, resident_block>>>(first, p.view.control, alternate_keys,
                exchange.positions, p.sorted_positions);
        });
}
} // namespace BioFVM
