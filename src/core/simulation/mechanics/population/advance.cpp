#include "simulation/population/phases.h"
#include "simulation/population/lifecycle/commit.h"
#include "simulation/mechanics/population/attacks/commit.h"
#include "simulation/mechanics/population/force_dispatch.h"
#include "simulation/mechanics/population/springs/links.h"
#include "gpu/sort.h"
#include "simulation/spatial/spatial_index.h"

namespace BioFVM
{
// Equal keys keep the original actor order for damage accumulation.
void order_events(const std::uint64_t* input, std::uint64_t* keys,
                  const cell_slot* slots, cell_slot* ordered, std::size_t count)
{
    copy_device(keys, input, count * sizeof(*keys));
    copy_device(ordered, slots, count * sizeof(*ordered));
    gpu::stable_sort_by_key(ExecutionSpace{}, keys, ordered, count);
}

void advance_mechanics(gpu_resident_cells& p, real mechanics_dt)
{
    const auto blocks = resident_blocks(p.execution.work_rows);
    auto& field = p.execution.field;
    p.keys.reset();
    auto motion = p.execution.motion;
    const auto weights = adams_bashforth_weights(mechanics_dt, p.clocks.previous_mechanics_dt);
    motion.current_scale = weights.current;
    motion.previous_scale = weights.previous;
    p.clocks.previous_mechanics_dt = mechanics_dt;
    ++p.clocks.mechanics_epoch;
    const auto contacts = p.history.begin(p.execution.work_rows);
    const auto compact = !p.view.spatial.members;
    const auto& masks = p.keys.mechanics_index.masks;
    if (masks.data())
        fill_bytes(masks.data(), 0, masks.capacity() * sizeof(*masks.data()));
    const pack_mechanics_row pack{blocks, p.view, p.spatial.implicit_mechanics_bins ? nullptr : p.spatial.pairs.data(),
        p.spatial.voxel_reach.data(), contacts, compact ? p.keys.moved_slots : nullptr,
        p.keys.partitions.active(p.execution.work_rows) ? nullptr : p.keys.mechanics_index.slots.front(), masks.data()};
    field.devices.dispatch(p.execution.cell_scope, blocks, [&](const ExecutionSpace& space, auto first, auto count) {
        resident_pack_mechanics(space, first, count, pack, p.spatial.block_reach.data());
    });
    if (p.spatial.implicit_mechanics_bins)
    {
        maximum_reach(p.spatial.block_reach.data(), p.history.compact_extent(), blocks);
    }
    else
        maximum_reach(p.spatial.voxel_reach.data(), p.history.extent(), p.spatial.mechanics_voxels);
    if (compact)
        resident_build_index(p, p.keys.mechanics_index, p.spatial.mechanics_voxels, blocks);
    const resident_pair_view view{p.execution.motion.mechanics_grid, p.spatial.pairs.data(), p.view.kinematics.locations(), p.spatial.centers.data(), p.spatial.voxel_reach.data(),
        p.keys.mechanics_index.ranges, p.keys.mechanics_index.sorted_slots, p.spatial.neighbor_offsets.data(), p.spatial.neighbors.data(),
        p.adhesion.table(), p.view.adhesion.overrides(),
        p.view.cycle.types_count, p.spatial.heads.data(), p.spatial.members.data(), p.history.extent(), p.view.cycle.types, p.adhesion.pairs(), {},
        p.view.rule_state.pair_rates(p.view.rule_program), nullptr, p.history.axial()};
    const bool interactions = p.arbitration.events() != nullptr;
    p.arbitration.reset();
    if (p.spatial.implicit_mechanics_bins)
        advance_spatial_mechanics(p, blocks, motion, mechanics_dt);
    else
        advance_linked_mechanics(p, blocks, view, motion, mechanics_dt);
    if (p.springs.detachments())
    {
        resident_propose_detachment(static_cast<std::size_t>(blocks) * resident_block, p.view, p.springs.detachments(), mechanics_dt, p.clocks.mechanics_epoch);
        resident_commit_springs(p.view, view, p.springs.detachments(),
            mechanics_dt, p.clocks.mechanics_epoch);
    }
    const bool spring_forces = p.generic_spring_forces && p.view.springs.width();
    if (spring_forces)
    {
        resident_spring_forces(static_cast<std::size_t>(blocks) * resident_block, p.view, view, p.kinematics.velocities.data());
    }
    if (interactions)
    {
        // Reuse the idle voxel key buffers for the slot permutation. IDs
        // stay intact and removals can overwrite the input slots after sorting.
        order_events(p.arbitration.keys(), p.arbitration.ordered_keys(),
                     p.keys.moved_slots, p.keys.bin_keys, p.view.runtime.capacity);
        if (p.arbitration.mode() == interaction_mode::batched_attacks)
            enqueue_attack_batch(p, mechanics_dt);
        else if (p.arbitration.mode() == interaction_mode::independent)
        {
            resident_apply_independent_interactions(static_cast<std::size_t>(blocks) * resident_block, p.view, p.arbitration.ordered_keys(),
                p.keys.bin_keys, p.arbitration.claims(), p.arbitration.events(),
                p.arbitration.pending_slots());
            select_interaction_removals(p);
        }
        else
        {
            resident_apply_interactions(p.view, p.arbitration.ordered_keys(),
                p.keys.bin_keys, p.arbitration.claims(), p.arbitration.events(), mechanics_dt, p.clocks.mechanics_epoch, p.keys.moved_slots);
        }
    }
    if (!p.spatial.implicit_mechanics_bins)
    {
        field.devices.dispatch(p.execution.cell_scope, blocks,
                               [&](const ExecutionSpace& space, auto first, auto count)
                               {
                                   resident_move(space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                                 p.kinematics.velocities.data(), motion, spring_forces);
                               });
    }
    if (interactions && p.arbitration.mode() != interaction_mode::batched_attacks)
    {
        resident_commit_population(p.view, p.execution.motion, p.clocks.mechanics_epoch, false,
            p.keys.removals(),
            p.arbitration.mode() == interaction_mode::independent ? p.keys.moved_count.data() : nullptr);
    }
    if (p.view.spatial.members)
    {
        select_rows<cell_slot>(nullptr, p.keys.moved_slots, p.keys.moved_count.data(), p.view.runtime.capacity, resident_moved_voxel{p.view});
        resident_commit_moved_bins(p.view, p.keys.moved_slots, p.keys.moved_count.data());
    }
}
} // namespace BioFVM
