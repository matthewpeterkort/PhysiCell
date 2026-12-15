#pragma once

#include "state.cuh"
#include "../cell/rules.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace BioFVM
{
// Reserve a dense column only when a behavior can write it or the seed
// differs from the default. Inspect arbitrary imported seeds in one pass.
struct column_requirements
{
    std::array<bool, resident_rate_count> mutable_rates{};
    std::array<bool, resident_death_models> can_die{};
    bool speed{}, geometry{}, nuclei{}, bias{}, motility{}, damage{}, pressure{}, calcified{}, rupture{};

    bool nuclear_target{}, cytoplasmic_target{};

    static bool same_bits(real left, real right)
    {
        return std::bit_cast<real_bits>(left) == std::bit_cast<real_bits>(right);
    }

    void inspect_seed(const resident_cell& cell, const resident_type& type, unsigned int substrates)
    {
        const auto& motion = type.motility;
        speed |= !same_bits(cell.speed, motion.speed);
        geometry |= cell.geometry_type != cell.type;
        nuclei |= cell.nuclei != 1;
        bias |= std::memcmp(cell.bias_direction, motion.bias_direction, sizeof(cell.bias_direction)) != 0;
        constexpr real zero[3]{};
        motility |= std::memcmp(cell.motility, zero, sizeof(zero)) != 0;
        const auto& state = cell.phenotype;
        nuclear_target |= cell.death >= 0 || !same_bits(state.target_nuclear, type.transform_target_nuclear);
        cytoplasmic_target |= !same_bits(cell.cytoplasmic_target, state.target_nuclear * state.target_ratio) ||
                              !std::isfinite(state.target_ratio) || std::signbit(state.target_ratio) ||
                              !std::isfinite(2 * cell.cytoplasmic_target);
        damage |= state.damage != 0.0 || std::signbit(state.damage) ||
                  state.damage_rate != 0.0 || state.repair_rate != 0.0;
        calcified |= state.calcified != 0.0 || std::signbit(state.calcified) || state.calcification_rate != 0.0;
        for (unsigned int s = 0; s < substrates; ++s)
            mutable_rates[s] |= cell.secretion[s] != type.secretion[s];
        for (unsigned int d = 0; d < resident_death_models; ++d)
        {
            can_die[d] |= cell.death_rates[d] != 0.0 || cell.death == static_cast<int>(d);
            mutable_rates[resident_max_substrates + d] |= cell.death_rates[d] != type.death_rates[d];
        }
    }

    explicit column_requirements(const resident_population& initial, unsigned int substrates)
    {
        // An asymmetric division can reset secretion on an inherited death state.
        if (initial.asymmetric_enabled)
            std::fill_n(mutable_rates.begin(), substrates, true);
        geometry = initial.transformations_enabled || initial.asymmetric_enabled;
        nuclei = std::any_of(initial.interaction_rates.begin(), initial.interaction_rates.end(),
            [](const gpu_interaction_rates& rate) { return rate.fusion != 0.0; });
        damage = initial.attacks_enabled;
        // A standard live transition doubles both targets, then divides them
        // by two before another phase can read them. Fusion, asymmetric type
        // changes and nonstandard cycles need independent per-cell values.
        nuclear_target = initial.interactions_enabled || initial.asymmetric_enabled;
        for (const auto& phase : initial.phases)
            nuclear_target |= phase.cycle.divide != (phase.entry == resident_entry::live);
        for (const auto& rule : initial.rules)
        {
            switch (rule.target)
            {
            case resident_behavior::migration_speed:
                speed = true;
                break;
            case resident_behavior::secretion:
                mutable_rates[rule.index] = true;
                break;
            case resident_behavior::death_rate:
                can_die[rule.index] = true;
                mutable_rates[resident_max_substrates + rule.index] = true;
                break;
            case resident_behavior::cycle_entry:
            case resident_behavior::attack:
            case resident_behavior::transformation:
                break;
            }
        }
        for (const auto& signal : initial.signals)
        {
            pressure |= signal.source == gpu_rule_input::pressure;
            damage |= signal.source == gpu_rule_input::damage;
        }
        const auto& requested = initial.extensions.needs;
        nuclear_target |= requested.nuclear_target;
        for (unsigned int s = 0; s < substrates; ++s)
            mutable_rates[s] |= requested.secretion[s];
        for (unsigned int d = 0; d < resident_death_models; ++d)
        {
            can_die[d] |= requested.can_die[d];
            mutable_rates[resident_max_substrates + d] |= requested.death_rates[d];
        }
        for (const auto& type : initial.types)
        {
            bias |= initial.capture_bias_direction && type.motile && type.motility.mode != gpu_motility_bias::none;
            motility |= type.motile;
            nuclear_target |= !std::isfinite(2 * type.transform_target_nuclear);
            cytoplasmic_target |= !std::isfinite(2 * (type.transform_target_nuclear * type.transform_target_ratio))
                                  || std::signbit(type.transform_target_ratio);
            damage |= type.damage != 0.0 || std::signbit(type.damage) ||
                      type.damage_rate != 0.0 || type.repair_rate != 0.0;
            for (unsigned int d = 0; d < resident_death_models; ++d)
                can_die[d] |= type.death_rates[d] != 0.0;
            const auto& live = initial.phases[type.live_phase].cycle;
            nuclear_target |= !live.divide || live.remove;
            for (auto link = live.first_link; link < live.end_link; ++link)
            {
                nuclear_target |= initial.links[link].destination != 0;
                rupture |= initial.links[link].waits_for_rupture;
            }
        }
        for (const auto& cell : initial.cells)
            inspect_seed(cell, initial.types[cell.type], substrates);
        for (const auto& seed : initial.seed_types)
            inspect_seed(seed, initial.types[seed.type], substrates);
        for (const auto& type : initial.types)
            for (unsigned int d = 0; d < resident_death_models; ++d)
                calcified |= can_die[d] && type.deaths[d].calcification_rate != 0.0;
        for (unsigned int d = 0; d < resident_death_models; ++d)
            rupture |= can_die[d] && initial.death_requires_rupture[d];
        cytoplasmic_target |= nuclear_target;
    }
};

static constexpr unsigned int resident_transfer_rows = 65536;

static volume_column prepare_volumes(gpu_resident_cells& p, const resident_population& initial,
                                     cell_slot capacity)
{
    const auto slots = initial.host_volume_slots;
    if (slots > capacity)
        throw std::invalid_argument("Host volume slots exceed cell capacity");
    const auto split = capacity - slots;
    return {p.columns.allocate<volume_components>(split), p.volume_staging.allocate(slots), split};
}

static void prepare_columns(gpu_resident_cells& p, resident_view& view, const resident_population& initial,
                            const column_requirements& needs)
{
    const auto slots = view.capacity;

    auto& columns = p.columns;
    if (needs.rupture)
        view.rupture_volume = columns.allocate<real>(slots);
    if (needs.motility)
        view.motility_values = columns.allocate<resident_direction>(slots);
    if (needs.damage)
        view.damage = columns.allocate<real>(slots);
    if (needs.calcified)
        view.calcified = columns.allocate<real>(slots);
    if (needs.speed)
        view.migration_speed = columns.allocate<real>(slots);
    if (initial.capture_pressure || needs.pressure)
        view.pressure = columns.allocate<real>(slots, initial.host_columns && !needs.pressure);
    if (needs.nuclear_target)
        view.nuclear_target = columns.allocate<real>(slots);
    if (initial.capture_cytoplasmic_target && needs.cytoplasmic_target)
        view.cytoplasmic_target = columns.allocate<real>(slots);
    if (initial.needs_orientation(p.can_divide))
        view.orientation = columns.allocate<resident_direction>(slots, initial.host_columns && !initial.polarized());
    if (needs.geometry && (initial.capture_cell_metadata || p.can_divide))
        view.geometry_type = columns.allocate<unsigned int>(slots);
    if (needs.nuclei && initial.capture_cell_metadata)
        view.nuclei = columns.allocate<unsigned int>(slots);
    if (needs.bias)
        view.bias_direction = columns.allocate<resident_direction>(slots);

    for (unsigned int i = 0; i < resident_rate_count; ++i)
        if (needs.mutable_rates[i])
            view.rates[i] = columns.allocate<real>(slots, initial.host_columns && i >= resident_max_substrates);
}

static __device__ real resident_secretion_rate(resident_view view, cell_slot slot, unsigned int substrate)
{
    if (view.cells[slot].exchange_pending)
        return 0;
    if (const auto* column = view.rates[substrate])
        return column[slot];
    const auto& cell = view.cells[slot];
    return cell.death < 0 ? view.types[cell.type].secretion[substrate] : real(0);
}

static __device__ real resident_death_rate(resident_view view, cell_slot slot, unsigned int model)
{
    if (const auto* column = view.rates[resident_max_substrates + model])
        return column[slot];
    return view.types[view.cells[slot].type].death_rates[model];
}

static __device__ void resident_set_rate(resident_view view, cell_slot slot, unsigned int index, real value)
{
    if (auto* column = view.rates[index])
        column[slot] = value;
}

static __device__ void resident_copy_rates(resident_view view, cell_slot from, cell_slot to)
{
    for (auto* column : view.rates)
        if (column)
            column[to] = column[from];
}

static __device__ void resident_store_rates(resident_view view, cell_slot slot,
                                            const real* secretion, const real* death)
{
    for (unsigned int s = 0; s < view.substrates_count; ++s)
        resident_set_rate(view, slot, s, secretion[s]);
    for (unsigned int d = 0; d < resident_death_models; ++d)
        resident_set_rate(view, slot, resident_max_substrates + d, death[d]);
}

static __device__ void resident_reset_rule_rates(resident_view view, cell_slot slot)
{
    for (unsigned int column = 0; column < view.rule_rate_width; ++column)
        view.rule_rates[static_cast<std::size_t>(slot) * view.rule_rate_width + column] = no_rule_result;
}

static __device__ void resident_clear_rule_contacts(resident_view view, cell_slot slot)
{
    for (unsigned int column = 0; column < view.rule_contact_width; ++column)
        view.rule_contact_counts[static_cast<std::size_t>(slot) * view.rule_contact_width + column] = 0;
}

static __device__ void resident_seed_columns(resident_view view, cell_slot slot, const resident_seed& seed)
{
    if (view.slot_profiles)
        view.slot_profiles[slot] = seed.profiles;
    if (view.geometry_type)
        view.geometry_type[slot] = seed.geometry_type;
    if (view.nuclei)
        view.nuclei[slot] = seed.nuclei;
    if (view.migration_speed)
        view.migration_speed[slot] = seed.speed;
    if (auto* direction = view.motility_at(slot))
        *direction = seed.motility;
    if (view.damage)
        view.damage[slot] = seed.damage;
    if (view.calcified)
        view.calcified[slot] = seed.calcified;
    if (view.rupture_volume)
        view.rupture_volume[slot] = seed.rupture_volume;
    if (view.pressure)
        view.pressure[slot] = seed.pressure;
    if (view.bias_direction)
        view.bias_direction[slot] = seed.bias_direction;
    if (view.nuclear_target)
        view.nuclear_target[slot] = seed.nuclear_target;
    if (view.cytoplasmic_target)
        view.cytoplasmic_target[slot] = seed.cytoplasmic_target;
    resident_store_rates(view, slot, seed.secretion, seed.death_rates);
    resident_reset_rule_rates(view, slot);
    resident_clear_rule_contacts(view, slot);
}

// These columns follow their owner both on inheritance and on swap removal.
static __device__ void resident_copy_columns(resident_view view, cell_slot from, cell_slot to)
{
    view.volumes[to] = view.volumes[from];
    if (view.slot_profiles)
        view.slot_profiles[to] = view.slot_profiles[from];
    if (view.migration_speed)
        view.migration_speed[to] = view.migration_speed[from];
    if (auto* direction = view.motility_at(to))
        *direction = view.motility_or_zero(from);
    if (view.damage)
        view.damage[to] = view.damage[from];
    if (view.calcified)
        view.calcified[to] = view.calcified[from];
    if (view.rupture_volume)
        view.rupture_volume[to] = view.rupture_volume[from];
    if (view.bias_direction)
        view.bias_direction[to] = view.bias_direction[from];
    if (view.geometry_type)
        view.geometry_type[to] = view.geometry_type[from];
    if (view.nuclear_target)
        view.nuclear_target[to] = view.nuclear_target[from];
    if (view.cytoplasmic_target)
        view.cytoplasmic_target[to] = view.cytoplasmic_target[from];
    resident_copy_rates(view, from, to);
    for (unsigned int column = 0; column < view.rule_rate_width; ++column)
        view.rule_rates[static_cast<std::size_t>(to) * view.rule_rate_width + column] =
            view.rule_rates[static_cast<std::size_t>(from) * view.rule_rate_width + column];
    for (unsigned int column = 0; column < view.rule_contact_width; ++column)
        view.rule_contact_counts[static_cast<std::size_t>(to) * view.rule_contact_width + column] =
            view.rule_contact_counts[static_cast<std::size_t>(from) * view.rule_contact_width + column];
}
} // namespace BioFVM
