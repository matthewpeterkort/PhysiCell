#pragma once

#include "state.cuh"
#include "volume_equilibrium.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace BioFVM
{
// Reserve a dense column only when a behavior can write it or the seed
// differs from the default. Inspect arbitrary imported seeds in one pass.
struct column_requirements
{
    std::array<bool, resident_rate_count> mutable_rates{};
    std::array<bool, resident_death_models> can_die{};
    bool speed{}, geometry{}, nuclei{}, bias{}, motility{}, damage{}, calcified{}, rupture{};

    bool nuclear_target{}, cytoplasmic_target{}, polarized{};

    static bool same_bits(double left, double right)
    {
        return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right);
    }

    void inspect_seed(const resident_cell& cell, const resident_type& type, unsigned int substrates)
    {
        const auto& motion = type.motility;
        speed |= !same_bits(cell.speed, motion.speed);
        geometry |= cell.geometry_type != cell.type;
        nuclei |= cell.nuclei != 1;
        bias |= std::memcmp(cell.bias_direction, motion.bias_direction, sizeof(cell.bias_direction)) != 0;
        constexpr double zero[3]{};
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
            }
        }
        for (const auto& type : initial.types)
        {
            bias |= initial.capture_bias_direction && type.motile && type.motility.mode != gpu_motility_bias::none;
            motility |= type.motile;
            polarized |= type.polarity != 0.0;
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
                                     unsigned int capacity, bool can_die)
{
    const auto slots = initial.host_volume_slots;
    if (slots > capacity)
        throw std::invalid_argument("Host volume slots exceed cell capacity");
    if (!slots && share_seed_volumes(initial, can_die))
    {
        std::vector<volume_components> shared;
        for (const auto& seed : initial.seed_types)
        {
            const auto& v = seed.phenotype;
            shared.push_back({v.nuclear, v.fluid, v.nuclear_solid, v.cytoplasmic_solid});
        }
        return {.shared = p.shared_volumes.upload(shared)};
    }

    const auto split = capacity - slots;
    return {p.columns.allocate<volume_components>(split), p.volume_staging.allocate(slots), split};
}

static void prepare_motility(gpu_resident_cells& p, resident_view& view, const resident_population& initial)
{
    unsigned int omitted = 0;
    // Generated cells are grouped by type. The volume sharing proof rules
    // out every event that can change type or move a cell to another slot.
    if (view.volumes.shared && initial.generated_per_type)
    {
        constexpr double zero[3]{};
        std::vector<unsigned int> offsets;
        offsets.reserve(initial.seed_types.size());
        for (const auto& seed : initial.seed_types)
        {
            if (!initial.types[seed.type].motile && std::memcmp(seed.motility, zero, sizeof(zero)) == 0)
            {
                offsets.push_back(no_motility_row);
                omitted += initial.generated_per_type;
            }
            else
                offsets.push_back(omitted);
        }
        if (omitted)
            view.motility_skips = p.motility_skips.upload(offsets);
    }
    view.motility_values = p.columns.allocate<resident_direction>(view.capacity - omitted);
    if (initial.report_phase_times)
        std::clog << "CUDA motility omitted " << omitted << " rows\n";
}

static void prepare_columns(gpu_resident_cells& p, resident_view& view, const resident_population& initial,
                            const column_requirements& needs, bool can_die)
{
    const auto slots = view.capacity;
    constexpr unsigned int minimum_scheduled_rows = 65'536;
    p.refresh_work_rows = p.independent_events && slots >= minimum_scheduled_rows && (p.can_divide || can_die);

    auto& columns = p.columns;
    if (needs.rupture)
        view.rupture_volume = columns.allocate<double>(slots);
    if (needs.motility)
        prepare_motility(p, view, initial);
    if (needs.damage)
        view.damage = columns.allocate<double>(slots);
    if (needs.calcified)
        view.calcified = columns.allocate<double>(slots);
    if (needs.speed)
        view.migration_speed = columns.allocate<double>(slots);
    if (initial.capture_pressure)
        view.pressure = columns.allocate<double>(slots, initial.host_columns);
    if (needs.nuclear_target)
        view.nuclear_target = columns.allocate<double>(slots);
    if (initial.capture_cytoplasmic_target && needs.cytoplasmic_target)
        view.cytoplasmic_target = columns.allocate<double>(slots);
    if (initial.capture_orientation || (p.can_divide && needs.polarized))
        view.orientation = columns.allocate<resident_direction>(slots, initial.host_columns && !needs.polarized);
    if (needs.geometry && (initial.capture_cell_metadata || p.can_divide))
        view.geometry_type = columns.allocate<unsigned int>(slots);
    if (needs.nuclei && initial.capture_cell_metadata)
        view.nuclei = columns.allocate<unsigned int>(slots);
    if (needs.bias)
        view.bias_direction = columns.allocate<resident_direction>(slots);

    auto& rates = view.rates;
    for (unsigned int i = 0; i < resident_rate_count; ++i)
        rates.columns[i] = needs.mutable_rates[i] ? static_cast<int>(rates.width++) : -1;
    // Rate columns have capacity stride. A single contiguous prefix covers
    // every live row only when the table contains at most one column.
    if (rates.width == 1)
    {
        const auto death = std::any_of(needs.mutable_rates.begin() + resident_max_substrates,
                                       needs.mutable_rates.end(), [](bool value) { return value; });
        rates.values = columns.allocate<double>(slots, initial.host_columns && death);
    }
    else if (rates.width)
    {
        p.rate_table.reserve(static_cast<std::size_t>(slots) * rates.width);
        rates.values = p.rate_table.data();
    }
}

static __device__ double& resident_rate_at(resident_view view, unsigned int slot, unsigned int column)
{
    return view.rates.values[static_cast<std::size_t>(column) * view.capacity + slot];
}

static __device__ double resident_secretion_rate(resident_view view, unsigned int slot, unsigned int substrate)
{
    const auto column = view.rates.columns[substrate];
    if (column >= 0)
        return resident_rate_at(view, slot, column);
    const auto& cell = view.cells[slot];
    return cell.death < 0 ? view.types[cell.type].secretion[substrate] : 0.0;
}

static __device__ double resident_death_rate(resident_view view, unsigned int slot, unsigned int model)
{
    const auto column = view.rates.columns[resident_max_substrates + model];
    return column >= 0 ? resident_rate_at(view, slot, column) :
        view.types[view.cells[slot].type].death_rates[model];
}

static __device__ void resident_set_rate(resident_view view, unsigned int slot, unsigned int index, double value)
{
    const auto column = view.rates.columns[index];
    if (column >= 0)
        resident_rate_at(view, slot, column) = value;
}

static __device__ void resident_copy_rates(resident_view view, unsigned int from, unsigned int to)
{
    for (unsigned int column = 0; column < view.rates.width; ++column)
        resident_rate_at(view, to, column) = resident_rate_at(view, from, column);
}

static __device__ void resident_store_rates(resident_view view, unsigned int slot,
                                            const double* secretion, const double* death)
{
    for (unsigned int s = 0; s < view.substrates_count; ++s)
        resident_set_rate(view, slot, s, secretion[s]);
    for (unsigned int d = 0; d < resident_death_models; ++d)
        resident_set_rate(view, slot, resident_max_substrates + d, death[d]);
}

static __device__ void resident_seed_columns(resident_view view, unsigned int slot, const resident_seed& seed)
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
}

// These columns follow their owner both on inheritance and on swap removal.
static __device__ void resident_copy_columns(resident_view view, unsigned int from, unsigned int to)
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
}
} // namespace BioFVM
