#pragma once

#include "interactions.cuh"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>

namespace BioFVM
{
static bool attack_only_interactions(const resident_population& initial)
{
    return initial.attacks_enabled &&
        std::none_of(initial.types.begin(), initial.types.end(), [](const resident_type& type) {
            return type.dead_phagocytosis[0] != 0 || type.dead_phagocytosis[1] != 0;
        }) &&
        std::none_of(initial.interaction_rates.begin(), initial.interaction_rates.end(), [](const auto& rate) {
            return rate.phagocytosis != 0 || rate.fusion != 0;
        });
}

static __global__ void plan_attack_batch(unsigned int first, resident_view view, gpu_cell_id* keys,
    const cell_slot* actors, const gpu_interaction_result* events, cell_slot* changes,
    real dt, std::uint64_t epoch)
{
    const auto rank = (static_cast<cell_slot>(first) + blockIdx.x) * blockDim.x + threadIdx.x;
    if (rank >= view.capacity)
        return;
    const bool has_actor = keys[rank] != gpu_no_cell;
    keys[rank] = gpu_no_cell;
    changes[rank] = gpu_no_contact;
    if (rank >= view.control->count || !has_actor || view.control->exhausted)
        return;
    const auto actor = actors[rank];
    if (!live_attack_target(view, actor))
        return;

    const auto& attack = view.attacks[actor];
    const bool starting = attack.target == gpu_no_contact;
    const auto target = starting ? events[actor].attack : attack.target;
    if (!live_attack_target(view, target))
    {
        if (!starting)
            changes[rank] = actor;
        return;
    }
    keys[rank] = target;
    if (starting || attack_expires(view, actor, dt, epoch))
        changes[rank] = actor;
}

static __global__ void commit_attack_changes(resident_view view, const gpu_interaction_result* events,
    const cell_slot* changes, const cell_slot* count, real dt, std::uint64_t epoch)
{
    for (cell_slot i = 0; i < *count; ++i)
    {
        const auto actor = changes[i];
        if (view.attacks[actor].target == gpu_no_contact &&
            !resident_start_attack(view, actor, events[actor].attack))
            continue;
        if (!live_attack_target(view, view.attacks[actor].target) || attack_expires(view, actor, dt, epoch))
            resident_stop_attack(view, actor);
    }
}

static __global__ void accumulate_attack_damage(unsigned int first, resident_view view, const gpu_cell_id* targets,
    const cell_slot* actors, real dt)
{
    const auto rank = (static_cast<cell_slot>(first) + blockIdx.x) * blockDim.x + threadIdx.x;
    if (rank >= view.control->count || view.control->exhausted)
        return;
    const auto target = targets[rank];
    if (target == gpu_no_cell || (rank && targets[rank - 1] == target))
        return;

    auto damage = view.damage[target];
    auto time = view.attacks[target].time;
    for (auto edge = rank; edge < view.control->count && targets[edge] == target; ++edge)
    {
        const auto actor = actors[edge];
        const auto delivered = view.types[view.cells[actor].type].attack_damage * dt;
        damage += delivered;
        time += dt;
        view.attacks[actor].delivered += delivered;
    }
    view.damage[target] = damage;
    view.attacks[target].time = time;
}

static cell_slot* attack_change_candidates(gpu_resident_cells& p)
{
    return reinterpret_cast<cell_slot*>(p.interaction_keys.data());
}

static cudaError_t select_attack_changes(gpu_resident_cells& p, void* scratch)
{
    return cub::DeviceSelect::If(scratch, p.attack_batch.select_bytes, attack_change_candidates(p),
        p.moved_slots, p.moved_count.data(), p.view.capacity, resident_has_target{});
}

static cudaError_t sort_attacks_by_target(gpu_resident_cells& p, void* scratch)
{
    // Stable sorting preserves actor ID order inside each target's damage sum.
    return cub::DeviceRadixSort::SortPairs(scratch, p.attack_batch.sort_bytes,
        p.ordered_interaction_keys.data(), p.interaction_keys.data(), p.bin_keys, p.moved_slots,
        p.view.capacity, 0, std::bit_width(p.view.capacity));
}

static void enqueue_attack_batch(gpu_resident_cells& p, real dt)
{
    const auto blocks = resident_blocks(p.view.capacity);
    const auto launch = [&](auto kernel) { p.field.devices.dispatch(p.cell_scope, blocks, kernel); };
    // Actor IDs established the order. Reuse their key buffers for target keys and pending changes.
    launch([&](auto first, auto count) {
        plan_attack_batch<<<count, resident_block>>>(first, p.view, p.ordered_interaction_keys.data(), p.bin_keys,
            p.interaction_events.data(), attack_change_candidates(p), dt, p.mechanics_epoch);
    });
    CUDA_CHECK(select_attack_changes(p, p.select_scratch.data()));
    commit_attack_changes<<<1, 1>>>(p.view, p.interaction_events.data(), p.moved_slots, p.moved_count.data(),
        dt, p.mechanics_epoch);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(sort_attacks_by_target(p, p.select_scratch.data()));
    launch([&](auto first, auto count) {
        accumulate_attack_damage<<<count, resident_block>>>(first, p.view, p.interaction_keys.data(),
            p.moved_slots, dt);
    });
}
} // namespace BioFVM
