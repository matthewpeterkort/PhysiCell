#pragma once

#include "simulation/cell/phenotype_and_interactions.h"
#include "simulation/extensions/phenotype.h"
#include "profiles.h"
#include "rules.h"

#include <cstddef>
#include <cstdint>

namespace BioFVM
{
static KOKKOS_FUNCTION gpu_phenotype_input resident_phenotype_input(const resident_view& view, cell_slot slot)
{
    const auto& cell = view.cells[slot];
    const auto& state = view.volume(slot);
    const auto nuclear_target = view.nuclear_target ? view.nuclear_target[slot] :
        (cell.death < 0 ? view.types[cell.type].transform_target_nuclear : real(0));
    const auto ids = view.slot_profiles ? view.slot_profiles[slot] : view.phase_profiles[cell.phase];
    const auto& rates = view.volume_profiles[ids.volume];
    const auto& profile = view.phenotype_profiles[ids.phenotype];
    return {cell.total_volume, state.nuclear, state.fluid, state.nuclear_solid, state.cytoplasmic_solid,
        view.calcified ? view.calcified[slot] : real(0), profile.target_fluid, nuclear_target, profile.target_ratio,
        rates.fluid, rates.nuclear, rates.cytoplasmic, rates.calcification,
        view.damage ? view.damage[slot] : real(0),
        resident_rule_rate(view, slot, resident_behavior::damage_rate, 0, profile.damage),
        resident_rule_rate(view, slot, resident_behavior::damage_repair_rate, 0, profile.repair)};
}

static KOKKOS_FUNCTION real inactive_rupture_volume(real total)
{
#if PHYSICELL_FP32
    return largest_real;
#else
    return total * 9e99;
#endif
}

static KOKKOS_FUNCTION void resident_enter(const resident_view& view, cell_slot slot, const resident_type& type,
                                      resident_entry entry, real* cytoplasmic_target)
{
    auto& cell = view.cells[slot];
    if (entry == resident_entry::double_volume_targets)
    {
        if (view.nuclear_target)
            view.nuclear_target[slot] *= real(2);
        if (cytoplasmic_target)
            *cytoplasmic_target *= real(2);
        return;
    }
    if (entry == resident_entry::none)
        return;
    const auto& death = type.deaths[cell.death];
    const bool lysis = entry == resident_entry::lysis;
    if (view.slot_profiles)
    {
        auto& ids = view.slot_profiles[slot];
        ids = death_profiles(entry, death, view.target_transitions[ids.phenotype]);
    }
    if (view.nuclear_target)
        view.nuclear_target[slot] = 0.0;
    if (cytoplasmic_target)
        *cytoplasmic_target = 0.0;
    if (view.rupture_volume)
        view.rupture_volume[slot] = lysis ? inactive_rupture_volume(cell.total_volume)
                                          : cell.total_volume * death.relative_rupture;
}

static KOKKOS_FUNCTION void stop_secretion(const resident_view& view, cell_slot slot)
{
    for (unsigned int s = 0; s < view.substrates_count; ++s)
        resident_set_rate(view, slot, s, 0);
    if (view.rule_program.changes_exchange_parameters)
    {
        const auto& type = view.types[view.cells[slot].type];
        auto* values = view.rule_state.rates_at(slot);
        for (auto i = type.first_rule; i < type.last_rule; ++i)
        {
            const auto& rule = view.rule_program.rules[i];
            if (rule.target.behavior == resident_behavior::uptake)
            {
                auto& rate = values[rule.rate_column];
                if (rate != no_rule_result)
                    rate *= real(0.10);
            }
            else if (rule.target.behavior == resident_behavior::export_rate)
                values[rule.rate_column] = 0;
        }
    }
}

static KOKKOS_FUNCTION void resident_start_death(const resident_view& view, cell_slot slot, const resident_type& type,
                                            int model, real* cytoplasmic_target, bool defer_exchange = false)
{
    auto& cell = view.cells[slot];
    cell.death = model;
    cell.phase = type.deaths[model].first_phase;
    cell.elapsed = 0;
    if (auto* direction = view.motility_at(slot))
        *direction = {};
    // A kill between volume updates can leave the previous transport
    // coefficients in force. The phenotype and death clock change now.
    cell.exchange_pending = defer_exchange;
    if (!defer_exchange)
        stop_secretion(view, slot);
    resident_enter(view, slot, type, view.phases[cell.phase].entry, cytoplasmic_target);
}

static KOKKOS_FUNCTION void resident_change_type(const resident_view& view, cell_slot slot, unsigned int index)
{
    auto& cell = view.cells[slot];
    const auto& type = view.types[index];
    if (view.custom_width)
    {
        auto* values = resident_custom(view, slot);
        const auto* defaults = view.custom_defaults + static_cast<std::size_t>(index) * view.custom_width;
        for (unsigned int i = 0; i < view.custom_width; ++i)
            if (!view.conserved_custom[i])
                values[i] = defaults[i];
    }
    cell.type = index;
    view.metabolism.clear(slot);
    view.atp_rates.change_type(slot);
    view.buffer.change_type(slot);
    view.biosynthesis.change_type(slot);
    view.hypoxia.reset(slot, type.hypoxia);
    cell.phase = type.live_phase;
    cell.elapsed = type.default_elapsed;
    if (view.nuclear_target)
        view.nuclear_target[slot] = type.transform_target_nuclear;
    if (view.damage)
        view.damage[slot] = type.damage;
    view.slot_profiles[slot].phenotype = type.phenotype_profile;
    if (view.migration_speed)
        view.migration_speed[slot] = type.motility.speed;
    if (auto* direction = view.motility_at(slot))
        *direction = {};
    if (view.bias_direction)
        for (int axis = 0; axis < 3; ++axis)
            view.bias_direction[slot].axes[axis] = type.motility.bias_direction[axis];
    resident_store_rates(view, slot, type.secretion, type.death_rates);
    if (view.substrate_profiles)
        view.substrate_profiles[slot] = 0;
    if (view.affinity_profiles)
        view.affinity_profiles[slot] = 0;
    if (view.attachment_limits)
        view.attachment_limits[slot] = type.attachment_limit;
    view.rule_state.change_type(slot);
}

template <class Rule>
static void resident_phenotype(const ExecutionSpace& space, std::size_t work_items, cell_slot first, resident_view view,
                               const real* density, unsigned int voxels, real dt, std::uint64_t epoch, cell_slot begin,
                               cell_slot rows, Rule rule, unsigned int nx, unsigned int ny, unsigned int nz,
                               gpu_gradient_spacing spacing, real time)
{
    Kokkos::parallel_for("resident_phenotype", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        constexpr bool custom = !std::is_same_v<Rule, extensions::NoPhenotype>;
        const auto local = first * resident_block + static_cast<cell_slot>(flat);
        if (rows && local >= rows)
            return;
        const auto slot = begin + local;
        if (slot >= view.control->count || view.control->exhausted || view.cells[slot].outside)
            return;
        auto& cell = view.cells[slot];
        if constexpr (custom)
        {
            if (cell.exchange_pending)
            {
                stop_secretion(view, slot);
                cell.exchange_pending = false;
            }
        }
        bool stop_attack = false;
        if (view.transformations && cell.death < 0)
        {
            const auto first_rate = cell.type * view.types_count;
            const gpu_transformation_cell input{cell.id, first_rate, first_rate + view.types_count};
            const auto target = view.rule_program.rates.offsets
                ? select_transformation_with_rates(input, dt, view.seed, epoch,
                    resident_transformation_rates{view, slot, first_rate})
                : select_transformation(input, view.transformations, dt, view.seed, epoch);
            if (target >= 0)
            {
                resident_change_type(view, slot, target);
                if (view.attacks)
                {
                    stop_attack = view.attacks[slot].target != gpu_no_contact;
                    view.attacks[slot].delivered = 0.0;
                }
            }
        }
        const auto& type = view.types[cell.type];
        const auto voxel = view.locations[slot].diffusion_voxel;
        real cycle_entry_rate = no_rule_result;
        for (auto i = type.first_rule; voxel >= 0 && i < type.last_rule; ++i)
        {
            const auto& rule = view.rule_program.rules[i];
            const resident_signal_reader read_signal{
                view, density, voxels, static_cast<unsigned int>(voxel), slot, nx, ny, nz, spacing, time};
            const auto result = evaluate_rule(view.rule_program.signals, rule.rule, cell.death >= 0, read_signal);
            if (result == no_rule_result)
                continue;
            switch (rule.target.behavior)
            {
            case resident_behavior::migration_speed: view.migration_speed[slot] = result; break;
            case resident_behavior::death_rate: resident_set_rate(view, slot, resident_max_substrates + rule.target.index, result); break;
            case resident_behavior::secretion: resident_set_rate(view, slot, rule.target.index, result); break;
            case resident_behavior::custom_scalar: resident_custom(view, slot)[rule.target.index] = result; break;
            case resident_behavior::movable: cell.movable = result > real(0.5); break;
            case resident_behavior::cycle_entry:
                if (cell.death < 0 && cell.phase == type.live_phase + rule.target.index)
                {
                    cycle_entry_rate = result;
                    view.rule_state.rates_at(slot)[rule.rate_column] = result;
                }
                break;
            case resident_behavior::attack:
            case resident_behavior::transformation:
            case resident_behavior::uptake:
            case resident_behavior::secretion_target:
            case resident_behavior::export_rate:
            case resident_behavior::damage_rate:
            case resident_behavior::damage_repair_rate:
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
                view.rule_state.rates_at(slot)[rule.rate_column] = result;
                break;
            }
        }

        if (cell.death < 0 && cell.phase == type.live_phase && voxel >= 0 &&
            (type.growth.nutrient.half || type.growth.crowding.half || type.growth.biomass.half))
        {
            const auto& growth = type.growth;
            cycle_entry_rate = growth.entry_rate;
            if (growth.source != supply_source::none)
            {
                const auto supply = growth.source == supply_source::concentration
                                        ? density[static_cast<std::size_t>(growth.input) * voxels + voxel]
                                        : view.metabolism.row(slot)[growth.input];
                cycle_entry_rate *= growth.nutrient.activation(supply);
            }
            if (growth.crowding.half)
                cycle_entry_rate *= real(1) - growth.crowding.activation(view.pressure[slot]);
            if (growth.biomass.half)
                cycle_entry_rate *= growth.biomass.activation(view.biosynthesis.read_biomass(slot));
        }

        const auto cycle_multiplier = rule(extensions::PhenotypeCell(view, slot, density, voxels, voxel));

        const auto biomass_volume_rate = cell.death < 0 ?
            view.biosynthesis.volume_rate(slot, cell.type) : real(0);
        const auto updated = update_phenotype_values(
            resident_phenotype_input(view, slot), dt, biomass_volume_rate);
        cell.total_volume = updated.total;
        view.volumes[slot] = {updated.nuclear, updated.fluid, updated.nuclear_solid, updated.cytoplasmic_solid};
        if (view.calcified)
            view.calcified[slot] = updated.calcified;
        if (view.damage)
            view.damage[slot] = updated.damage;
        auto* cytoplasmic_target = view.cytoplasmic_target ? view.cytoplasmic_target + slot : nullptr;
        if (cytoplasmic_target)
            *cytoplasmic_target = updated.target_cytoplasmic;
        cell.radius = updated.radius;

        auto phase = view.phases[cell.phase].cycle;
        phase.elapsed = cell.elapsed;
        gpu_death_choice choices[resident_death_models];
        for (unsigned int i = 0; i < resident_death_models; ++i)
        {
            const auto& death = type.deaths[i];
            choices[i] = {resident_death_rate(view, slot, i), death.relative_rupture, view.phases[death.first_phase].cycle};
        }
        const real rupture = view.rupture_volume ? view.rupture_volume[slot] : real(0);
        const gpu_lifecycle_cell input{cell.total_volume, rupture, phase, cell.id,
            0, cell.death < 0 ? resident_death_models : 0};
        const auto result = evaluate_lifecycle<custom>(input, view.links, choices, dt, view.seed, epoch,
            cycle_multiplier, cycle_entry_rate == no_rule_result ? nullptr : &cycle_entry_rate);
        if (result.death_model >= 0)
        {
            resident_start_death(view, slot, type, result.death_model, cytoplasmic_target);
            if (view.attacks)
                stop_attack = view.attacks[slot].target != gpu_no_contact;
        }
        cell.elapsed = result.elapsed;
        if (result.destination >= 0)
        {
            const auto first = cell.death < 0 ? type.live_phase : type.deaths[cell.death].first_phase;
            cell.phase = first + result.destination;
            resident_enter(view, slot, type, view.phases[cell.phase].entry, cytoplasmic_target);
        }
        cell.divide = result.divide;
        cell.remove = result.remove;
        cell.attack_stop_pending = stop_attack;
        const auto events = (result.divide ? division_event : 0u) | (result.remove ? removal_event : 0u) |
                            (stop_attack ? stop_attack_event : 0u);
        if (events)
            resident_set_bits(&view.control->population_events, events, view.distributed);
    });
}
} // namespace BioFVM
