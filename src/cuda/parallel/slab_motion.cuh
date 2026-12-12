#pragma once

#include "../population/slab_plan.cuh"
#include "spatial_forces.cuh"

#include <cstddef>

namespace BioFVM
{
// Each device scans the compact slot list, then gathers and updates only
// its contiguous share of the cell arrays. Every row has exactly one owner.
template<class Launch>
static void dispatch_slot_owners(gpu_resident_cells& p, Launch launch)
{
    auto& group = p.field.devices;
    const auto boundary = [&](unsigned int part) {
        return static_cast<unsigned int>(static_cast<std::size_t>(p.view.capacity) * part / group.size());
    };
    group.dispatch(group.size(), [&](unsigned int part, unsigned int) {
        launch(slot_interval{boundary(part), boundary(part + 1)});
    });
}

static void stage_slab(gpu_resident_cells& p, const slab_buffers& buffers,
                       resident_slab_rows slab, unsigned int previous_first)
{
    const auto blocks = resident_blocks(slab.end - slab.first);
    if (!blocks)
        return;
    const auto stage = [&](unsigned int first, unsigned int count, slot_interval owned = {}) {
        resident_stage_slab<<<count, resident_block>>>(first, p.view, p.mechanics_index.sorted_slots,
            buffers.pairs, buffers.next, buffers.previous, slab, previous_first, owned);
    };
    if (buffers.forces)
        dispatch_slot_owners(p, [&](slot_interval owned) { stage(0, blocks, owned); });
    else
        p.field.devices.dispatch(blocks, stage);
}

// Only the center of the slab moves. The halo keeps its pre-move geometry
// for the next slab. The two dispatches join before any scratch is reused.
static void move_slab(gpu_resident_cells& p, const slab_buffers& buffers, resident_slab_rows slab,
                      gpu_motion_step motion, double dt)
{
    auto& field = p.field;
    const auto count = slab.center_end - slab.center;
    const auto blocks = resident_blocks(count);
    const auto geometry = resident_fine_pairs(p, buffers.next, buffers.pairs);
    field.devices.dispatch(blocks, [&](auto first, auto length) {
        spatial_forces<true><<<length, resident_block>>>(first, p.view, geometry, buffers.forces, nullptr, slab);
    });
    dispatch_slot_owners(p, [&](slot_interval owned) {
        const motion_window window{p.mechanics_index.sorted_slots + slab.center, count, owned};
        integrate_rows<<<blocks, resident_block>>>(0, p.view, buffers.forces, field.concentrations.data(),
            field.p.nx, field.p.ny, field.p.nz, field.p.nv, p.spacing, dt, p.mechanics_epoch, motion, window);
    });
}
} // namespace BioFVM
