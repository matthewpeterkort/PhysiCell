#pragma once

#include "springs.h"
#include "simulation/cell/phenotype_and_interactions.h"
#include "simulation/cell/random.h"
#include "simulation/population/phenotype/rules.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace BioFVM
{
// Equal keys keep the original actor order for damage accumulation.
template<class Key, class Value>
void order_events(const Key* input, Key* keys, const Value* slots, Value* ordered, std::size_t count)
{
    copy_device(keys, input, count * sizeof(Key));
    copy_device(ordered, slots, count * sizeof(Value));
    gpu::stable_sort_by_key(ExecutionSpace{}, keys, ordered, count);
}

static bool independent_interaction_types(const Population_Setup& initial)
{
    if (initial.spring_degree || initial.attacks_enabled)
        return false;

    // No live target may also act in this pass. Dead targets cannot act.
    const auto types = initial.types.size();
    std::vector<bool> actors(types), targets(types);
    for (std::size_t source = 0; source < types; ++source)
    {
        const auto& type = initial.types[source];
        actors[source] = type.dead_phagocytosis[0] != 0.0 || type.dead_phagocytosis[1] != 0.0;
        for (std::size_t target = 0; target < types; ++target)
        {
            const auto& rates = initial.interaction_rates[source * types + target];
            if (rates.phagocytosis != 0.0 || rates.fusion != 0.0)
            {
                actors[source] = true;
                targets[target] = true;
            }
        }
    }
    for (std::size_t type = 0; type < types; ++type)
        if (actors[type] && targets[type])
            return false;
    return true;
}

template<bool rule_driven_attack>
struct resident_contact_event
{
    resident_view view;
    cell_slot slot;
    const resident_cell_state& actor;
    real dt;
    std::uint64_t epoch;
    gpu_interaction_result& event;
    bool& blocked;

    KOKKOS_FUNCTION void operator()(cell_slot target_slot, unsigned int draw)
    {
        const auto& target = view.cells[target_slot];
        if (target.total_volume < real(1e-15))
            blocked = true;
        if (blocked || actor.death >= 0)
            return;
        const auto& rates = view.interaction_rates[actor.type * view.types_count + target.type];
        const auto category = view.types[target.type].is_apoptotic(target.death) ? 0u : 1u;
        const auto phagocytosis = target.death < 0 ?
            view.rule_value(slot, resident_behavior::live_phagocytosis, target.type, rates.phagocytosis) :
            view.rule_value(slot, resident_behavior::dead_phagocytosis, category,
                            view.types[actor.type].dead_phagocytosis[category]);
        if (event.ingest == gpu_no_contact &&
            event_occurs(phagocytosis * dt, view.seed, epoch, actor.id, 4, draw))
            event.ingest = target_slot;
        if (target.death < 0 && view.attacks && event.attack == gpu_no_contact)
        {
            const auto base = view.interaction_rates[target.type * view.types_count + actor.type].immunogenicity;
            const auto immunogenicity = view.rule_value(target_slot, resident_behavior::immunogenicity, actor.type, base);
            auto attack = rates.attack;
            if constexpr (rule_driven_attack)
                attack = resident_rule_rate(view, slot, resident_behavior::attack, target.type, attack);
            if (event_occurs(attack * immunogenicity * dt, view.seed, epoch, actor.id, 5, draw))
                event.attack = target_slot;
        }
        if (target.death < 0 && event.fuse == gpu_no_contact &&
            event_occurs(view.rule_value(slot, resident_behavior::fusion, target.type, rates.fusion) * dt,
                         view.seed, epoch, actor.id, 6, draw))
            event.fuse = target_slot;
    }
};

static KOKKOS_FUNCTION bool resident_absorb(const resident_view& view, cell_slot source, cell_slot target, bool fuse)
{
    if (target == gpu_no_contact)
        return false;
    auto& absorbed = view.cells[target];
    auto& absorber = view.cells[source];
    auto& volume = view.volumes[source];
    auto& other = view.volumes[target];
    if (absorbed.total_volume < real(1e-15))
        return false;
    const auto total = absorber.total_volume + absorbed.total_volume;
    if (fuse)
    {
        auto& point = view.locations[source].position;
        const auto& other_point = view.locations[target].position;
        const auto inverse = real(1) / total;
        for (int axis = 0; axis < 3; ++axis)
        {
            merge_coordinate(point[axis], other_point[axis], absorber.total_volume,
                             absorbed.total_volume, inverse);
        }
        if (view.nuclei)
            view.nuclei[source] += view.nuclei[target];
        volume.nuclear += other.nuclear;
        volume.nuclear_solid += other.nuclear_solid;
        volume.cytoplasmic_solid += other.cytoplasmic_solid;
        view.nuclear_target[source] += view.nuclear_target[target];
        if (view.cytoplasmic_target)
            view.cytoplasmic_target[source] += view.cytoplasmic_target[target];
    }
    else
    {
        volume.cytoplasmic_solid += other.cytoplasmic_solid;
        volume.cytoplasmic_solid += other.nuclear_solid;
    }
    volume.fluid += other.fluid;
    absorber.total_volume = total;
    absorber.radius = pow(total / real(4.188790204786391), real(0.333333333333333333333));
    if (!fuse && view.custom_width)
    {
        auto* totals = resident_custom(view, source);
        const auto* absorbed_values = resident_custom(view, target);
        for (unsigned int i = 0; i < view.custom_width; ++i)
            if (view.conserved_custom[i])
                totals[i] += absorbed_values[i];
    }
    // Stock PhysiCell transfers the full amount on ingestion and fusion.
    if (view.internalized_substrates)
        for (unsigned int s = 0; s < view.substrates_count; ++s)
        {
            view.internalized_at(source)[s] += view.internalized_at(target)[s];
            view.internalized_at(target)[s] = real(0);
        }
    if (view.intracellular_substrates)
        for (unsigned int s = 0; s < view.substrates_count; ++s)
        {
            const auto fraction = view.membrane ?
                view.membrane[static_cast<std::size_t>(view.cells[source].type) * view.substrates_count + s].transfer :
                real(1);
            view.intracellular_at(source)[s] += view.intracellular_at(target)[s] * fraction;
            view.intracellular_at(target)[s] = real(0);
        }
    resident_disconnect(view, target);
    absorbed.active = false;
    absorbed.movable = false;
    absorbed.total_volume = 0.0;
    return true;
}

static KOKKOS_FUNCTION void resident_combine(const resident_view& view, cell_slot source, cell_slot target, bool fuse,
                                        cell_slot* removals)
{
    if (!resident_absorb(view, source, target, fuse))
        return;
    auto& next_removal = view.control->interaction_removals;
    removals[next_removal++] = target;
    view.control->population_events = removal_event;
}

static KOKKOS_FUNCTION bool live_attack_target(const resident_view& view, cell_slot slot)
{
    return slot != gpu_no_contact && view.cells[slot].death < 0 && view.cells[slot].total_volume >= real(1e-15);
}

static KOKKOS_FUNCTION bool attack_expires(const resident_view& view, cell_slot actor, real dt, std::uint64_t epoch)
{
    const auto& cell = view.cells[actor];
    const auto duration = view.rule_value(actor, resident_behavior::attack_duration, 0, view.types[cell.type].attack_duration);
    return event_occurs(dt / (real(1e-15) + duration), view.seed, epoch, cell.id, 7, 0);
}

static KOKKOS_FUNCTION bool resident_start_attack(const resident_view& view, cell_slot actor, cell_slot target)
{
    if (!live_attack_target(view, target) || !resident_attach(view, actor, target, spring_owner::attack))
        return false;
    view.attacks.start(actor, target);
    return true;
}

static void resident_apply_interactions(resident_view view, const gpu_cell_id* order,
    const cell_slot* ordered_slots, const unsigned long long* claims, const gpu_interaction_result* events, real dt, std::uint64_t epoch,
    cell_slot* removals)
{
    Kokkos::parallel_for("resident_apply_interactions", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        view.control->interaction_removals = 0;
        for (cell_slot i = 0; i < view.control->count && order[i] != gpu_no_cell; ++i)
        {
            const auto slot = ordered_slots[i];
            const auto& cell = view.cells[slot];
            if (cell.death >= 0 || cell.total_volume < real(1e-15))
                continue;
            auto event = events[slot];
            filter_interaction_claims(event, cell.id, claims);
            resident_combine(view, slot, event.ingest, false, removals);
            if (view.attacks && event.attack != gpu_no_contact && view.attacks[slot].target == gpu_no_contact)
                resident_start_attack(view, slot, event.attack);
            resident_combine(view, slot, event.fuse, true, removals);
            if (!view.attacks || view.attacks[slot].target == gpu_no_contact)
                continue;
            auto& attack = view.attacks[slot];
            const auto& type = view.types[cell.type];
            const bool target_live = live_attack_target(view, attack.target);
            if (target_live)
            {
                const auto damage = view.rule_value(slot, resident_behavior::attack_damage, 0, type.attack_damage) * dt;
                view.damage[attack.target] += damage;
                view.attacks[attack.target].time += dt;
                attack.delivered += damage;
            }
            if (!target_live || attack_expires(view, slot, dt, epoch))
                resident_stop_attack(view, slot);
        }
    });
}

static void resident_apply_independent_interactions(std::size_t work_items, resident_view view, const gpu_cell_id* order,
    const cell_slot* ordered_slots, const unsigned long long* claims, const gpu_interaction_result* events,
    cell_slot* targets)
{
    Kokkos::parallel_for("resident_apply_independent_interactions", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        if (rank >= view.capacity)
            return;
        const auto target_index = static_cast<std::size_t>(rank) * 2;
        targets[target_index] = gpu_no_contact;
        targets[target_index + 1] = gpu_no_contact;
        if (rank >= view.control->count || order[rank] == gpu_no_cell || view.control->exhausted)
            return;

        const auto slot = ordered_slots[rank];
        const auto& cell = view.cells[slot];
        if (cell.death >= 0 || cell.total_volume < real(1e-15))
            return;
        auto event = events[slot];
        filter_interaction_claims(event, cell.id, claims);
        const auto ingest = resident_absorb(view, slot, event.ingest, false) ? event.ingest : gpu_no_contact;
        const auto fuse = resident_absorb(view, slot, event.fuse, true) ? event.fuse : gpu_no_contact;
        targets[target_index] = ingest;
        targets[target_index + 1] = fuse;
    });
}

struct resident_has_target
{
    KOKKOS_FUNCTION bool operator()(cell_slot target) const { return target != gpu_no_contact; }
};

static void select_interaction_removals(gpu_resident_cells& population)
{
    const auto capacity = static_cast<std::size_t>(population.view.capacity);
    if (capacity > std::numeric_limits<std::size_t>::max() / 2)
        throw std::length_error("Interaction targets exceed size_t");
    const auto* targets = reinterpret_cast<const cell_slot*>(population.interaction_keys.data());
    select_rows(targets,
        population.moved_slots, population.moved_count.data(),
        capacity * 2, resident_has_target{});
}
} // namespace BioFVM
