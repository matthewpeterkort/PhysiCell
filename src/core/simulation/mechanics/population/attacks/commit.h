#pragma once

#include "simulation/mechanics/population/contacts/interactions.h"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace BioFVM
{
static void plan_attack_batch(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                              resident_view view, gpu_cell_id* keys, const cell_slot* actors,
                              const gpu_interaction_result* events, cell_slot* changes, real dt, std::uint64_t epoch)
{
    Kokkos::parallel_for("plan_attack_batch", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        if (rank >= view.runtime.capacity)
            return;
        const bool has_actor = keys[rank] != gpu_no_cell;
        keys[rank] = gpu_no_cell;
        changes[rank] = gpu_no_contact;
        if (rank >= view.runtime.control->count || !has_actor || view.runtime.control->exhausted)
            return;
        const auto actor = actors[rank];
        if (!live_attack_target(view, actor))
            return;

        const auto endpoint = view.attacks.target(actor);
        const bool starting = endpoint == gpu_no_contact;
        const auto target = starting ? events[actor].attack : endpoint;
        if (!live_attack_target(view, target))
        {
            if (!starting)
                changes[rank] = actor;
            return;
        }
        keys[rank] = target;
        if (starting || attack_expires(view, actor, dt, epoch))
            changes[rank] = actor;
    });
}

static void commit_attack_changes(resident_view view, const gpu_interaction_result* events,
    const cell_slot* changes, const cell_slot* count, real dt, std::uint64_t epoch)
{
    Kokkos::parallel_for("commit_attack_changes", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        for (cell_slot i = 0; i < *count; ++i)
        {
            const auto actor = changes[i];
            if (view.attacks.target(actor) == gpu_no_contact &&
                !resident_start_attack(view, actor, events[actor].attack))
                continue;
            if (!live_attack_target(view, view.attacks.target(actor)) || attack_expires(view, actor, dt, epoch))
                resident_stop_attack(view, actor);
        }
    });
}

static void accumulate_attack_damage(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                     resident_view view, const gpu_cell_id* targets, const cell_slot* actors, real dt)
{
    Kokkos::parallel_for("accumulate_attack_damage", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        if (rank >= view.runtime.control->count || view.runtime.control->exhausted)
            return;
        const auto target = targets[rank];
        if (target == gpu_no_cell || (rank && targets[rank - 1] == target))
            return;

        auto damage = view.cell_damage.value(target);
        auto time = view.attacks.time(target);
        for (auto edge = rank; edge < view.runtime.control->count && targets[edge] == target; ++edge)
        {
            const auto actor = actors[edge];
            const auto base = view.cycle.types[view.cells[actor].type].attack_damage;
            const auto delivered = view.rule_value(actor, resident_behavior::attack_damage, 0, base) * dt;
            damage += delivered;
            time += dt;
            view.attacks.deliver(actor, delivered);
        }
        view.cell_damage.update(target, damage);
        view.attacks.set_time(target, time);
    });
}

static void enqueue_attack_batch(gpu_resident_cells& p, real dt)
{
    const auto blocks = resident_blocks(p.view.runtime.capacity);
    const auto launch = [&](auto kernel) { p.execution.field.devices.dispatch(p.execution.cell_scope, blocks, kernel); };
    // Actor IDs established the order. Reuse their key buffers for target keys and pending changes.
    launch(
        [&](const ExecutionSpace& space, auto first, auto count)
        {
            plan_attack_batch(space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                              p.arbitration.ordered_keys(), p.keys.bin_keys, p.arbitration.events(),
                              p.arbitration.pending_slots(), dt, p.clocks.mechanics_epoch);
        });
    select_rows(p.arbitration.pending_slots(), p.keys.moved_slots, p.keys.moved_count.data(), p.view.runtime.capacity, resident_has_target{});
    commit_attack_changes(p.view, p.arbitration.events(), p.keys.moved_slots, p.keys.moved_count.data(),
        dt, p.clocks.mechanics_epoch);
    order_events(p.arbitration.ordered_keys(), p.arbitration.keys(), p.keys.bin_keys, p.keys.moved_slots, p.view.runtime.capacity);
    launch(
        [&](const ExecutionSpace& space, auto first, auto count)
        {
            accumulate_attack_damage(space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                     p.arbitration.keys(), p.keys.moved_slots, dt);
        });
}
} // namespace BioFVM
