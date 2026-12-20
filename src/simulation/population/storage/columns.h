#pragma once

#include "simulation/population/state.h"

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
        return Kokkos::bit_cast<real_bits>(left) == Kokkos::bit_cast<real_bits>(right);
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

    explicit column_requirements(const Population_Setup& initial, unsigned int substrates)
    {
        // An asymmetric division can reset secretion on an inherited death state.
        if (initial.asymmetric_enabled)
            std::fill_n(mutable_rates.begin(), substrates, true);
        geometry = initial.transformations_enabled || initial.asymmetric_enabled;
        nuclei = std::any_of(initial.rule_program.rules.begin(), initial.rule_program.rules.end(),
            [](const resident_rule& rule) { return rule.target.behavior == resident_behavior::fusion; }) ||
            std::any_of(initial.interaction_rates.begin(), initial.interaction_rates.end(),
            [](const gpu_interaction_rates& rate) { return rate.fusion != 0.0; });
        damage = initial.attacks_enabled;
        // A standard live transition doubles both targets, then divides them
        // by two before another phase can read them. Fusion, asymmetric type
        // changes and nonstandard cycles need independent per-cell values.
        nuclear_target = initial.interactions_enabled || initial.asymmetric_enabled;
        for (const auto& phase : initial.phases)
            nuclear_target |= phase.cycle.divide != (phase.entry == resident_entry::double_volume_targets);
        for (const auto& rule : initial.rule_program.rules)
        {
            switch (rule.target.behavior)
            {
            case resident_behavior::migration_speed:
                speed = true;
                break;
            case resident_behavior::secretion:
                mutable_rates[rule.target.index] = true;
                break;
            case resident_behavior::death_rate:
                can_die[rule.target.index] = true;
                mutable_rates[resident_max_substrates + rule.target.index] = true;
                break;
            case resident_behavior::damage_rate:
            case resident_behavior::damage_repair_rate:
                damage = true;
                break;
            case resident_behavior::cycle_entry:
            case resident_behavior::attack:
            case resident_behavior::transformation:
            case resident_behavior::uptake:
            case resident_behavior::secretion_target:
            case resident_behavior::export_rate:
            case resident_behavior::custom_scalar:
            case resident_behavior::movable:
            case resident_behavior::migration_bias:
            case resident_behavior::persistence_time:
            case resident_behavior::chemotaxis:
            case resident_behavior::live_phagocytosis:
            case resident_behavior::dead_phagocytosis:
            case resident_behavior::fusion:
            case resident_behavior::immunogenicity:
            case resident_behavior::attack_damage:
            case resident_behavior::attack_duration:
            case resident_behavior::attachment_rate:
            case resident_behavior::detachment_rate:
            case resident_behavior::max_attachments:
            case resident_behavior::spring_elasticity:
            case resident_behavior::asymmetric_division:
            case resident_behavior::adhesion:
            case resident_behavior::repulsion:
            case resident_behavior::adhesion_affinity:
            case resident_behavior::adhesion_distance:
            case resident_behavior::basement_adhesion:
            case resident_behavior::basement_repulsion:
                break;
            }
        }
        for (const auto& signal : initial.rule_program.signals)
        {
            pressure |= signal.source == gpu_rule_input::pressure;
            damage |= signal.source == gpu_rule_input::damage;
        }
        pressure |= std::any_of(initial.types.begin(), initial.types.end(),
            [](const auto& type) { return type.growth.crowding.half > 0; });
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
            bias |= initial.observation.snapshots && type.motile && type.motility.mode != gpu_motility_bias::none;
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

static volume_column prepare_volumes(gpu_resident_cells& p, const Population_Setup& initial,
                                     cell_slot capacity)
{
    const auto slots = initial.host_volume_slots;
    if (slots > capacity)
        throw std::invalid_argument("Host volume slots exceed cell capacity");
    const auto split = capacity - slots;
    return {p.columns.allocate<volume_components>(split), p.volume_staging.allocate(slots), split};
}

static void prepare_columns(gpu_resident_cells& p, resident_view& view, const Population_Setup& initial,
                            const column_requirements& needs)
{
    const auto slots = view.capacity;

    auto& columns = p.columns;
    if (std::any_of(initial.types.begin(), initial.types.end(), [](const auto& type) { return type.hypoxia.threshold > 0; }))
        view.hypoxia = {columns.allocate<real>(slots)};
    if (initial.track_lineage)
        view.lineage = p.lineage.allocate(columns, slots);
    if (initial.track_internalized_substrates)
        view.internalized_substrates = columns.allocate<real>(slots, false, view.substrates_count);
    if (!initial.metabolism.membrane.empty())
    {
        p.membrane_parameters.upload(initial.metabolism.membrane);
        view.intracellular = {columns.allocate<real>(slots, false, view.substrates_count), p.membrane_parameters.data(),
                              view.substrates_count};
        p.membrane_lysis_release = std::any_of(initial.metabolism.membrane.begin(), initial.metabolism.membrane.end(),
            [](const auto& parameters) { return parameters.release > 0; });
        p.membrane_layout = initial.metabolism.membrane;
    }
    if (!initial.metabolism.columns.empty())
    {
        p.metabolic_columns = initial.metabolism.columns;
        p.metabolic_kinetics.upload(initial.metabolism.kinetics);
        p.metabolic_yields.upload(initial.metabolism.yields);
        const auto width = static_cast<unsigned int>(p.metabolic_columns.size());
        view.metabolism = {columns.allocate<real>(slots, false, width), width};
        p.support_footprint = initial.metabolism.support_footprint;
        if (p.support_footprint)
            p.support_demand.reserve(p.field.p.nv);
    }
    if (!initial.metabolism.atp.empty())
    {
        p.atp_parameters.upload(initial.metabolism.atp);
        view.atp_rates.parameters = p.atp_parameters.data();
        view.atp_rates.valid = columns.allocate<std::uint8_t>(slots);
    }
    if (!initial.metabolism.biosynthesis_types.empty())
    {
        p.biosynthesis_types.upload(initial.metabolism.biosynthesis_types);
        p.biosynthesis_terms.upload(initial.metabolism.biosynthesis_terms);
        view.biosynthesis.types = p.biosynthesis_types.data();
        view.biosynthesis.terms = p.biosynthesis_terms.data();
        view.biosynthesis.values = columns.allocate<real>(slots, false, resident_biosynthesis_columns);
    }
    if (!initial.metabolism.oxidation.empty())
    {
        p.oxidation_parameters.upload(initial.metabolism.oxidation);
        view.oxidation.parameters = p.oxidation_parameters.data();
    }
    if (!initial.metabolism.carbon_entry_types.empty())
    {
        p.carbon_entry_types.upload(initial.metabolism.carbon_entry_types);
        p.carbon_entry_reactions.upload(initial.metabolism.carbon_entry_reactions);
        p.carbon_entry_terms.upload(initial.metabolism.carbon_entry_terms);
        view.carbon_entry.types = p.carbon_entry_types.data();
        view.carbon_entry.reactions = p.carbon_entry_reactions.data();
        view.carbon_entry.terms = p.carbon_entry_terms.data();
    }
    if (p.field.buffer.active && p.field.buffer.component_count > 0)
    {
        p.buffer_components.upload(p.field.buffer.components);
        view.buffer.components = p.buffer_components.data();
        view.buffer.component_count = p.field.buffer.component_count;
        view.buffer.acid_substrate = p.field.buffer.acid_substrate;
        view.buffer.initial_ph = p.field.buffer.initial_ph;
        view.buffer.water_p_kw = p.field.buffer.water_p_kw;
        view.buffer.ph = columns.allocate<real>(slots);
    }
    if (initial.substrates.size() > initial.types.size() * view.substrates_count)
    {
        view.substrate_profiles = columns.allocate<unsigned int>(slots);
        if (initial.observation.snapshots)
            p.snapshot_substrate_profiles = std::make_shared<const std::vector<resident_substrate>>(initial.substrates);
    }
    if (initial.affinities.size() > initial.types.size() * initial.types.size())
    {
        view.affinity_profiles = columns.allocate<unsigned int>(slots);
        if (initial.observation.snapshots)
            p.snapshot_affinity_profiles = std::make_shared<const std::vector<real>>(initial.affinities);
    }
    if (std::any_of(initial.cells.begin(), initial.cells.end(), [&](const resident_cell& cell) {
            return cell.attachment_limit != initial.types[cell.type].attachment_limit;
        }))
        view.attachment_limits = columns.allocate<unsigned int>(slots);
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
    if (initial.observation.snapshots || needs.pressure)
        view.pressure = columns.allocate<real>(slots, initial.host_columns && !needs.pressure);
    if (needs.nuclear_target)
        view.nuclear_target = columns.allocate<real>(slots);
    if (initial.observation.snapshots && needs.cytoplasmic_target)
        view.cytoplasmic_target = columns.allocate<real>(slots);
    if (initial.needs_orientation(p.can_divide))
        view.orientation = columns.allocate<resident_direction>(slots, initial.host_columns && !initial.polarized());
    if (needs.geometry && (initial.observation.snapshots || p.can_divide))
        view.geometry_type = columns.allocate<unsigned int>(slots);
    if (needs.nuclei && initial.observation.snapshots)
        view.nuclei = columns.allocate<unsigned int>(slots);
    if (needs.bias)
        view.bias_direction = columns.allocate<resident_direction>(slots);

    for (unsigned int i = 0; i < resident_rate_count; ++i)
        if (needs.mutable_rates[i])
            view.rates[i] = columns.allocate<real>(slots, initial.host_columns && i >= resident_max_substrates);
}

static KOKKOS_FUNCTION real* resident_custom(const resident_view& view, cell_slot slot)
{
    return view.custom_values + static_cast<std::size_t>(slot) * view.custom_width;
}

static KOKKOS_FUNCTION real resident_secretion_rate(const resident_view& view, cell_slot slot, unsigned int substrate)
{
    if (view.cells[slot].exchange_pending)
        return 0;
    if (const auto* column = view.rates[substrate])
        return column[slot];
    const auto& cell = view.cells[slot];
    return cell.death < 0 ? view.types[cell.type].secretion[substrate] : real(0);
}

static KOKKOS_FUNCTION real resident_death_rate(const resident_view& view, cell_slot slot, unsigned int model)
{
    if (const auto* column = view.rates[resident_max_substrates + model])
        return column[slot];
    return view.types[view.cells[slot].type].death_rates[model];
}

static KOKKOS_FUNCTION void resident_set_rate(const resident_view& view, cell_slot slot, unsigned int index, real value)
{
    if (auto* column = view.rates[index])
        column[slot] = value;
}

static KOKKOS_FUNCTION void resident_copy_rates(const resident_view& view, cell_slot from, cell_slot to)
{
    for (auto* column : view.rates)
        if (column)
            column[to] = column[from];
}

static KOKKOS_FUNCTION void resident_store_rates(const resident_view& view, cell_slot slot,
                                            const real* secretion, const real* death)
{
    for (unsigned int s = 0; s < view.substrates_count; ++s)
        resident_set_rate(view, slot, s, secretion[s]);
    for (unsigned int d = 0; d < resident_death_models; ++d)
        resident_set_rate(view, slot, resident_max_substrates + d, death[d]);
}

template <class Transfer>
static KOKKOS_FUNCTION void resident_inherited_columns(const resident_view& view, Transfer transfer)
{
    transfer(view.slot_profiles, &resident_seed::profiles);
    transfer(view.substrate_profiles, &resident_seed::substrate_profile);
    transfer(view.affinity_profiles, &resident_seed::affinity_profile);
    transfer(view.attachment_limits, &resident_seed::attachment_limit);
    transfer(view.geometry_type, &resident_seed::geometry_type);
    transfer(view.migration_speed, &resident_seed::speed);
    transfer(view.damage, &resident_seed::damage);
    transfer(view.calcified, &resident_seed::calcified);
    transfer(view.rupture_volume, &resident_seed::rupture_volume);
    transfer(view.bias_direction, &resident_seed::bias_direction);
    transfer(view.nuclear_target, &resident_seed::nuclear_target);
    transfer(view.cytoplasmic_target, &resident_seed::cytoplasmic_target);
}

static KOKKOS_FUNCTION void resident_seed_columns(const resident_view& view, cell_slot slot, const resident_seed& seed)
{
    resident_inherited_columns(view, [&](auto* column, auto member) {
        if (column)
            column[slot] = seed.*member;
    });
    if (view.nuclei)
        view.nuclei[slot] = seed.nuclei;
    if (view.pressure)
        view.pressure[slot] = seed.pressure;
    if (auto* direction = view.motility_at(slot))
        *direction = seed.motility;
    resident_store_rates(view, slot, seed.secretion, seed.death_rates);
    if (view.internalized_substrates)
        for (unsigned int s = 0; s < view.substrates_count; ++s)
            view.internalized_at(slot)[s] = real(0);
    view.intracellular.seed(slot, seed.state.type, seed.state.total_volume);
    view.metabolism.clear(slot);
    view.atp_rates.seed(slot);
    view.buffer.seed(slot);
    view.biosynthesis.seed(slot);
    view.rule_state.seed(slot);
}

// These columns follow their owner both on inheritance and on swap removal.
static KOKKOS_FUNCTION void resident_copy_columns(const resident_view& view, cell_slot from, cell_slot to)
{
    view.volumes[to] = view.volumes[from];
    resident_inherited_columns(view, [&](auto* column, auto) {
        if (column)
            column[to] = column[from];
    });
    if (auto* direction = view.motility_at(to))
        *direction = view.motility_or_zero(from);
    resident_copy_rates(view, from, to);
    if (view.internalized_substrates)
        for (unsigned int s = 0; s < view.substrates_count; ++s)
            view.internalized_at(to)[s] = view.internalized_at(from)[s];
    view.hypoxia.copy(from, to);
}
} // namespace BioFVM
