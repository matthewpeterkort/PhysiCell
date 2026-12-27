#pragma once

#include "simulation/mechanics/motion/volume.h"
#include "simulation/cell/fate/cycle/transformation.h"
#include "simulation/population/phenotype/cycle/control.h"
#include "simulation/population/phases.h"
#include "simulation/population/phenotype/cycle/profile_transition.h"
#include "simulation/population/phenotype/cycle/type_change.h"
#include "input.h"
#include "simulation/population/phenotype/interactions/rules.h"

#include <cstddef>
#include <cstdint>

namespace BioFVM
{
static KOKKOS_FUNCTION real inactive_rupture_volume(real total)
{
#if PHYSICELL_FP32
    return largest_real;
#else
    return total * 9e99;
#endif
}

static KOKKOS_FUNCTION void resident_enter(const resident_view& view, cell_slot slot, const resident_type& type,
                                      resident_entry entry)
{
    auto& cell = view.cells[slot];
    if (entry == resident_entry::double_volume_targets)
    {
        view.volume.scale_targets(slot, 2);
        return;
    }
    if (entry == resident_entry::none)
        return;
    const auto& death = type.deaths[cell.death];
    const bool lysis = entry == resident_entry::lysis;
    view.cycle.enter_death(slot, entry, death, view.volume);
    const auto total = cell.volume.total_volume;
    view.volume.death(slot, lysis ? inactive_rupture_volume(total) : total * death.relative_rupture);
}

static KOKKOS_FUNCTION void stop_secretion(const resident_view& view, cell_slot slot)
{
    view.secretion.stop(slot);
    if (view.rule_program.changes_exchange_parameters)
    {
        const auto& type = view.cycle.types[view.cells[slot].type];
        for (auto i = type.first_rule; i < type.last_rule; ++i)
            view.rule_state.stop_exchange(slot, view.rule_program.rules[i]);
    }
}

static KOKKOS_FUNCTION void update_cell_volume(const resident_view& view, cell_slot slot, real dt)
{
    auto& cell = view.cells[slot];
    auto input = resident_phenotype_input(view, slot);
    if (cell.death < 0 && view.chemistry.persistent.protein_synthesis.tracks_growth())
    {
        const auto& program = view.chemistry.profiles()[cell.type].synthesis;
        if (program.solid_yield > 0)
        {
            input.nuclear_rate = input.cytoplasmic_rate = 0;
            if (!view.chemistry.persistent.protein_synthesis.apply(
                    slot, input.nuclear_solid, input.cytoplasmic_solid, program.nuclear_fraction))
            {
                set_bits(&view.runtime.control->exhausted, invalid_chemistry_amount, view.runtime.distributed);
                return;
            }
        }
    }
    const auto rate = cell.death < 0 ? view.biosynthesis.volume_rate(slot, cell.type) : real(0);
    const auto updated = update_phenotype_values(input, dt, rate);
    view.volume.update(slot, cell.volume, updated);
    view.cell_damage.update(slot, updated.damage);
    view.adjust_footprint(slot);
}

static KOKKOS_FUNCTION void resident_start_death(const resident_view& view, cell_slot slot, const resident_type& type,
                                            int model)
{
    auto& cell = view.cells[slot];
    if (view.chemistry.persistent.protein_synthesis.has_pending(slot))
        update_cell_volume(view, slot, 0);
    view.lineage.record_fate(cell.id, lineage_event_kind::death_onset, model);
    cell.death = model;
    view.plate.on_death(slot, view.environment.types, cell.type);
    view.extrusion.on_death(slot);
    view.fiber_turnover.release(slot);
    view.adjust_footprint(slot);
    view.chemistry.stop_cycle(slot);
    cell.enter_phase(type.deaths[model].first_phase, 0);
    view.kinematics.stop(slot);
    stop_secretion(view, slot);
    resident_enter(view, slot, type, view.cycle.phases[cell.phase].entry);
}

static void resident_phenotype(const ExecutionSpace& space, std::size_t work_items, cell_slot first, resident_view view,
                               const real* density, unsigned int voxels, real dt, std::uint64_t epoch, cell_slot begin,
                               cell_slot rows, unsigned int nx, unsigned int ny, unsigned int nz,
                               gpu_gradient_spacing spacing, real time, sheet_rule_signals sheet)
{
    Kokkos::parallel_for("resident_phenotype", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto local = first * resident_block + static_cast<cell_slot>(flat);
        if (rows && local >= rows)
            return;
        const auto slot = begin + local;
        if (slot >= view.runtime.control->count || view.runtime.control->exhausted || view.cells[slot].outside)
            return;
        auto& cell = view.cells[slot];
        bool stop_attack = false;
        if (view.cycle.transformations && cell.death < 0)
        {
            const auto first_rate = cell.type * view.cycle.types_count;
            const gpu_transformation_cell input{cell.id, first_rate, first_rate + view.cycle.types_count};
            const auto target = view.rule_program.rates.offsets
                ? select_transformation_with_rates(input, dt, view.runtime.seed, epoch,
                    resident_transformation_rates{view, slot, first_rate})
                : select_transformation(input, view.cycle.transformations, dt, view.runtime.seed, epoch);
            if (target >= 0)
            {
                resident_change_type(view, slot, target);
                if (view.attacks)
                {
                    stop_attack = view.attacks.target(slot) != gpu_no_contact;
                    view.attacks.reset_delivery(slot);
                }
            }
        }
        const auto& type = view.cycle.types[cell.type];
        const auto voxel = view.kinematics.location(slot).diffusion_voxel;
        real cycle_entry_rate = no_rule_result;
        for (auto i = type.first_rule; voxel >= 0 && i < type.last_rule; ++i)
        {
            const auto& rule = view.rule_program.rules[i];
            const resident_signal_reader read_signal{
                view, density, voxels, static_cast<unsigned int>(voxel), slot, nx, ny, nz, spacing, time, sheet};
            const auto result = evaluate_rule(view.rule_program.signals, rule.rule, cell.death >= 0, read_signal);
            if (result == no_rule_result)
                continue;
            switch (rule.target.behavior)
            {
            case resident_behavior::migration_speed: view.kinematics.set_speed(slot, result); break;
            case resident_behavior::death_rate: view.rates.set_death(slot, rule.target.index, result); break;
            case resident_behavior::secretion: view.secretion.set_secretion(slot, rule.target.index, result); break;
            case resident_behavior::custom_scalar: view.custom_data.apply_rule(slot, rule.target.index, result); break;
            case resident_behavior::movable: cell.movable = result > real(0.5); break;
            case resident_behavior::cycle_entry:
                if (cell.death < 0 && cell.phase == type.live_phase + rule.target.index)
                {
                    cycle_entry_rate = result;
                    view.rule_state.apply(slot, rule.rate_column, result);
                }
                break;
            case resident_behavior::attack:
            case resident_behavior::transformation:
            case resident_behavior::uptake:
            case resident_behavior::secretion_target:
            case resident_behavior::export_rate:
            case resident_behavior::damage_rate:
            case resident_behavior::damage_repair_rate:
            case resident_behavior::migration_speed_fraction:
            case resident_behavior::migration_bias:
            case resident_behavior::persistence_time:
            case resident_behavior::contractile_strain:
            case resident_behavior::cortical_tension:
            case resident_behavior::active_area_tension:
            case resident_behavior::fiber_alignment_fraction:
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
                view.rule_state.apply(slot, rule.rate_column, result);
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
                cycle_entry_rate *= real(1) - growth.crowding.activation(view.kinematics.pressure(slot));
            if (growth.biomass.half)
                cycle_entry_rate *= growth.biomass.activation(view.biosynthesis.read_biomass(slot));
        }

        update_cell_volume(view, slot, dt);

        const auto phase = view.cycle.current(cell);
        gpu_death_choice choices[resident_death_models];
        for (unsigned int i = 0; i < resident_death_models; ++i)
        {
            const auto& death = type.deaths[i];
            choices[i] = {resident_death_rate(view, slot, i), death.relative_rupture, view.cycle.phases[death.first_phase].cycle};
        }
        const real rupture = view.volume.rupture(slot);
        const gpu_lifecycle_cell input{cell.volume.total_volume, rupture, phase, cell.id,
            0, cell.death < 0 ? resident_death_models : 0};
        const auto control = cell.death < 0 ?
            molecular_cycle_control(view.chemistry, slot, cell.type, cell.phase, cell.volume.total_volume, view.volume(slot).nuclear) : live_cycle_control{};
        auto result = evaluate_lifecycle(input, view.cycle.links, choices, dt, view.runtime.seed, epoch,
            cycle_entry_rate == no_rule_result ? nullptr : &cycle_entry_rate, control);
        if (result.death_model >= 0)
        {
            resident_start_death(view, slot, type, result.death_model);
            if (view.attacks)
                stop_attack = view.attacks.target(slot) != gpu_no_contact;
        }
        if (result.divide && view.chemistry.persistent.mitosis.enabled() &&
            !resolve_mitotic_exit(view.chemistry, view.lineage, view.volume, slot, cell.type, cell.id, view.runtime.seed, epoch, result))
        {
            set_bits(&view.runtime.control->exhausted, invalid_chemistry_amount, view.runtime.distributed);
            return;
        }
        cell.elapsed = result.elapsed;
        if (result.destination >= 0)
        {
            const auto first = cell.death < 0 ? type.live_phase : type.deaths[cell.death].first_phase;
            const auto destination = first + result.destination;
            if (cell.death < 0 && destination != cell.phase)
            {
                view.chemistry.enter_phase(slot, cell.type, destination, cell.volume.total_volume, view.volume(slot).nuclear);
                view.lineage.record_fate(cell.id, lineage_event_kind::phase_change, result.destination);
            }
            cell.phase = destination;
            resident_enter(view, slot, type, view.cycle.phases[cell.phase].entry);
        }
        cell.divide = result.divide;
        cell.remove = result.remove;
        cell.attack_stop_pending = stop_attack;
        const auto events = (result.divide ? division_event : 0u) | (result.remove ? removal_event : 0u) |
                            (stop_attack ? stop_attack_event : 0u);
        if (events)
            set_bits(&view.runtime.control->population_events, events, view.runtime.distributed);
    });
}
} // namespace BioFVM
