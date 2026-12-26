#pragma once

#include "simulation/intracellular/storage/protein_synthesis.h"
#include "simulation/mechanics/storage/plate.h"

#include "simulation/population/state.h"
#include "simulation/population/setup_data.h"
#include "simulation/intracellular/device/allocation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace BioFVM
{
struct column_requirements
{
    std::vector<unsigned char> mutable_secretion;
    std::array<bool, resident_death_models> mutable_death{};

    std::size_t rate_column_count() const
    {
        return std::count(mutable_secretion.begin(), mutable_secretion.end(), 1) +
               std::count(mutable_death.begin(), mutable_death.end(), true);
    }
    std::array<bool, resident_death_models> can_die{};
    bool speed{}, geometry{}, nuclei{}, bias{}, motility{}, damage{}, pressure{}, calcified{}, rupture{};

    bool nuclear_target{}, cytoplasmic_target{};
    plate_requirements plate;

    static bool same_bits(real left, real right)
    {
        return Kokkos::bit_cast<real_bits>(left) == Kokkos::bit_cast<real_bits>(right);
    }

    void inspect_seed(const resident_cell& cell, const resident_type& type)
    {
        const auto& motion = type.motility;
        speed |= !same_bits(cell.kinematics.speed, motion.speed);
        geometry |= cell.volume.geometry_type != cell.type;
        nuclei |= cell.volume.nuclei != 1;
        bias |= std::memcmp(cell.kinematics.bias_direction, motion.bias_direction, sizeof(cell.kinematics.bias_direction)) != 0;
        constexpr real zero[3]{};
        motility |= std::memcmp(cell.kinematics.motility, zero, sizeof(zero)) != 0;
        const auto& state = cell.phenotype;
        nuclear_target |= cell.death >= 0 || !same_bits(state.target_nuclear, type.transform_target_nuclear);
        cytoplasmic_target |= !same_bits(cell.volume.cytoplasmic_target, state.target_nuclear * state.target_ratio) ||
                              !std::isfinite(state.target_ratio) || std::signbit(state.target_ratio) ||
                              !std::isfinite(2 * cell.volume.cytoplasmic_target);
        damage |= state.damage != 0.0 || std::signbit(state.damage) ||
                  state.damage_rate != 0.0 || state.repair_rate != 0.0;
        calcified |= state.calcified != 0.0 || std::signbit(state.calcified) || state.calcification_rate != 0.0;
        for (unsigned int d = 0; d < resident_death_models; ++d)
        {
            can_die[d] |= cell.death_rates[d] != 0.0 || cell.death == static_cast<int>(d);
            mutable_death[d] |= cell.death_rates[d] != type.death_rates[d];
        }
    }

    explicit column_requirements(const Population_Setup& initial, unsigned int substrates)
        : mutable_secretion(substrates)
    {
        for (const auto& m : initial.measurements)
            if (m.quantity == measured_quantity::secretion) mutable_secretion.at(m.index) = true;
        // An asymmetric division can reset secretion on an inherited death state.
        if (initial.asymmetric_enabled)
            std::fill(mutable_secretion.begin(), mutable_secretion.end(), true);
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
        nuclear_target |= initial.inserted_volume;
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
                mutable_secretion.at(rule.target.index) = true;
                break;
            case resident_behavior::death_rate:
                can_die[rule.target.index] = true;
                mutable_death.at(rule.target.index) = true;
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
        plate = plate_requirements::resolve(initial.plate);
        pressure |= plate.extrusion;
        pressure |= initial.chemistry.needs_pressure;
        for (const auto& profile : initial.chemistry.profiles)
        {
            if (profile.apoptosis.death_model < resident_death_models)
                can_die[profile.apoptosis.death_model] = true;
            if (profile.replication.death_rate && profile.replication.death_model < resident_death_models)
                can_die[profile.replication.death_model] = true;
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
            inspect_seed(cell, initial.types[cell.type]);
        for (const auto& seed : initial.seed_types)
            inspect_seed(seed, initial.types[seed.type]);
        for (const auto& type : initial.types)
            for (unsigned int d = 0; d < resident_death_models; ++d)
                calcified |= can_die[d] && type.deaths[d].calcification_rate != 0.0;
        for (unsigned int d = 0; d < resident_death_models; ++d)
            rupture |= can_die[d] && initial.death_requires_rupture[d];
        cytoplasmic_target |= nuclear_target;
    }
};

static void prepare_columns(gpu_resident_cells& p, resident_view& view, const Population_Setup& initial,
                            const column_requirements& needs, const spring_requirements& springs)
{
    const auto slots = view.capacity;

    auto& columns = p.columns;
    static_assert(RelationshipBinding<springs_binding, cell_slot>);
    static_assert(RelationshipBinding<attacks_binding, cell_slot>);
    static_assert(HostWorkspace<arbitration_storage>);
    static_assert(ParameterBinding<interaction_rates_binding>);
    static_assert(HistoryBinding<history_binding<>, column_storage, cell_slot>);
    view.springs = springs_binding::bind(springs, p.springs, slots);
    view.attacks = attacks_binding::bind(initial.attacks_enabled, p.attacks, slots);
    view.interaction_rates = interaction_rates_binding::bind(
        {initial.interactions_enabled ? std::span(initial.interaction_rates) : std::span<const gpu_interaction_rates>{}},
        p.interaction_rates);
    const history_requirements history{
        .snapshots = initial.observation.snapshots, .host_columns = initial.host_columns,
        .implicit = p.implicit_mechanics_bins, .linked = initial.linked_mechanics(),
        .vertical = !initial.plate.empty() && initial.plate.front().vertical,
        .variable_reach = initial.rule_program.changes_adhesion_distance, .voxels = p.mechanics_voxels};
    history_binding<>::bind(history, p.history, columns, slots);

    static_assert(PersistentBinding<custom_data_binding<>, column_storage, cell_slot>);
    static_assert(ParameterBinding<rule_program_binding<>>);
    static_assert(PersistentBinding<rule_state_binding<>, column_storage, cell_slot>);
    view.custom_data = custom_data_binding<>::bind(initial.custom_data, p.custom_data, columns, slots);
    view.rule_program = rule_program_binding<>::bind(initial.rule_program, p.rule_program);
    view.rule_state = rule_state_binding<>::bind({initial.rule_program, initial.observation.snapshots},
                                                  p.rule_state, columns, slots);

    if (std::any_of(initial.types.begin(), initial.types.end(), [](const auto& type) { return type.hypoxia.threshold > 0; }))
        view.hypoxia = {columns.allocate<real>(slots)};
    static_assert(ParameterBinding<environment_binding>);
    view.environment = environment_binding::bind(
        {initial.plate, initial.coating, p.field.mesh.boundary(), p.field.fibers.data()}, p.environment);
    static_assert(ColumnBinding<plate_binding, column_storage, cell_slot>);
    static_assert(ColumnBinding<extrusion_binding, column_storage, cell_slot>);
    static_assert(ColumnBinding<footprints_binding, column_storage, cell_slot>);
    view.plate = plate_binding::bind(needs.plate, columns, slots);
    view.extrusion = extrusion_binding::bind(needs.plate, columns, slots);
    view.footprints = footprints_binding::bind(needs.plate, columns, slots);
    static_assert(HostQueue<lineage_event_storage<>>);
    static_assert(PersistentBinding<lineage_binding<>, column_storage, cell_slot>);
    view.lineage = lineage_binding<>::bind({initial.track_lineage, needs.plate.extrusion}, p.lineage_events, columns, slots);
    if (initial.track_internalized_substrates)
        view.internalized_substrates = columns.allocate<real>(slots, false, view.substrates_count);
    if (!initial.metabolism.membrane.empty())
    {
        p.membrane_parameters.upload(initial.metabolism.membrane);
        if (!initial.metabolism.membrane_carriers.empty())
            p.membrane_carriers.upload(initial.metabolism.membrane_carriers);
        view.intracellular = {columns.allocate<real>(slots, false, view.substrates_count), p.membrane_parameters.data(),
                              view.substrates_count, p.membrane_carriers.data()};
        p.membrane_lysis_release = std::any_of(initial.metabolism.membrane.begin(), initial.metabolism.membrane.end(),
            [](const auto& parameters) { return parameters.release > 0; });
        p.membrane_layout = initial.metabolism.membrane;
    }
    const auto& chemistry = initial.chemistry;
    p.diffusion_emits_events = needs.plate.extrusion || chemistry.tracks_forks || chemistry.tracks_apoptosis;
    if (!chemistry.profiles.empty())
    {
        if (chemistry.tracks_forks || chemistry.tracks_mitosis)
            p.fork_profiles = chemistry.profiles;
        view.chemistry = {chemistry.tracks_forks ? columns.allocate<replication_forks>(slots) : nullptr};
        static_assert(ParameterBinding<reaction_tables_binding<>>);
        view.chemistry.persistent.reaction_tables = reaction_tables_binding<>::bind(chemistry, p.reaction_tables);
        static_assert(PersistentBinding<pools_binding, column_storage, cell_slot>);
        view.chemistry.persistent.pools = pools_binding::bind(
            {chemistry.pool_names}, p.pools, columns, slots);
        static_assert(ColumnBinding<replication_binding, column_storage, cell_slot>);
        view.chemistry.persistent.replication = replication_binding::bind(
            replication_requirements::resolve(chemistry), columns, slots);
        static_assert(PersistentBinding<fluxes_binding, column_storage, cell_slot>);
        view.chemistry.persistent.fluxes = fluxes_binding::bind(
            {chemistry.flux_names()}, p.fluxes, columns, slots);
        static_assert(ColumnBinding<dna_damage_binding, column_storage, cell_slot>);
        view.chemistry.persistent.dna_damage = dna_damage_binding::bind(
            chemistry.tracks_damage, columns, slots);
        static_assert(ColumnBinding<checkpoints_binding, column_storage, cell_slot>);
        view.chemistry.persistent.checkpoints = checkpoints_binding::bind(
            chemistry.gates_entry, columns, slots);
        static_assert(ColumnBinding<apoptosis_binding, column_storage, cell_slot>);
        view.chemistry.persistent.apoptosis = apoptosis_binding::bind(
            chemistry.tracks_apoptosis, columns, slots);
        static_assert(ColumnBinding<membrane_contacts_binding, column_storage, cell_slot>);
        view.chemistry.persistent.membrane_contacts = membrane_contacts_binding::bind(
            chemistry.tracks_contacts, columns, slots);
        static_assert(ColumnBinding<mitosis_binding, column_storage, cell_slot>);
        view.chemistry.persistent.mitosis = mitosis_binding::bind(
            chemistry.tracks_mitosis, columns, slots);
        static_assert(PersistentBinding<lesions_binding<>, column_storage, cell_slot>);
        view.chemistry.persistent.lesions = lesions_binding<>::bind(
            {chemistry.lesion_classes, chemistry.repairs, chemistry.lesion_columns}, p.lesions, columns, slots);
        static_assert(PersistentBinding<production_variation_binding, column_storage, cell_slot>);
        view.chemistry.persistent.production_variation = production_variation_binding::bind(
            {chemistry.variation_targets}, p.production_variation, columns, slots);
        static_assert(PersistentBinding<chromatin_binding<>, column_storage, cell_slot>);
        view.chemistry.persistent.chromatin =
            chromatin_binding<>::bind(chemistry.chromatin, p.chromatin, columns, slots);
        if (chemistry.tracks_labels)
            view.chemistry.labels = columns.allocate<fork_label>(slots);
        if (chemistry.tracks_response)
            view.chemistry.response = columns.allocate<fork_response_state>(slots);
        if (chemistry.tracks_handoff)
            view.chemistry.handoff = columns.allocate<fork_handoff_state>(slots);
        if (chemistry.tracks_dormant_origins)
            view.chemistry.dormant_origins = columns.allocate<real>(slots);
        if (chemistry.tracks_fork_recovery)
            view.chemistry.fork_recovery = columns.allocate<fork_recovery_state>(slots);
        static_assert(ColumnBinding<protein_synthesis_binding, column_storage, cell_slot>);
        view.chemistry.persistent.protein_synthesis = protein_synthesis_binding::bind(
            protein_synthesis_requirements::resolve(chemistry.profiles), columns, slots);
        std::size_t stride = 0;
        for (const auto& profile : chemistry.profiles)
            stride = std::max(stride, chemical_workspace::width(profile));
        static_assert(HostWorkspace<chemistry_workspace_storage<>>);
        p.chemistry_workspace.reserve(stride, slots,
            stride > chemical_workspace::local_values ? p.field.devices.free_bytes(0) : 0);
        if (p.report_phase_times)
        {
            const auto batch = p.chemistry_workspace.batch(slots);
            std::clog << "Chemistry workspace scalars " << stride << " batch_rows " << batch
                      << " scratch_bytes " << p.chemistry_workspace.bytes()
                      << " batches_at_capacity " << 1 + (slots - 1) / batch << '\n';
        }
    }
    static_assert(AccountingBinding<removal_ledger_binding<>>);
    const removal_layout layout{view.chemistry.persistent.pools.columns(),
        chemistry.enabled() || view.plate.enabled() ? view.intracellular.width : 0,
        view.chemistry.persistent.fluxes.columns(), view.chemistry.persistent.replication.enabled(), view.distributed};
    view.chemistry.persistent.removal_ledger = removal_ledger_binding<>::bind(layout, p.removal_ledger);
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
    static_assert(ParameterBinding<carbon_entry_binding<>>);
    view.carbon_entry = carbon_entry_binding<>::bind(initial.metabolism.carbon_entry, p.carbon_entry);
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
    static_assert(PersistentBinding<adhesion_binding, column_storage, cell_slot>);
    static_assert(ColumnBinding<attachment_limits_binding, column_storage, cell_slot>);
    static_assert(ColumnBinding<cell_damage_binding, column_storage, cell_slot>);
    const bool overrides = initial.affinities.size() > initial.types.size() * initial.types.size();
    const bool retain = initial.observation.snapshots && (overrides || initial.sheet.basal_fibers.half_area_um2 > 0);
    view.adhesion = adhesion_binding::bind({initial.affinities, overrides, retain}, p.adhesion, columns, slots);
    const bool limits = std::any_of(initial.cells.begin(), initial.cells.end(), [&](const resident_cell& cell) {
        return cell.adhesion.attachment_limit != initial.types[cell.type].attachment_limit;
    });
    view.attachment_limits = attachment_limits_binding::bind(limits, columns, slots);
    view.cell_damage = cell_damage_binding::bind(needs.damage, columns, slots);
    static_assert(PlacementBinding<volume_binding, column_storage, cell_slot>);
    static_assert(PersistentBinding<kinematics_binding, column_storage, cell_slot>);
    const bool snapshots = initial.observation.snapshots;
    view.volume = volume_binding::bind({
        .host_slots = initial.host_volume_slots,
        .rupture = needs.rupture,
        .calcified = needs.calcified,
        .nuclear = needs.nuclear_target,
        .cytoplasmic = snapshots && needs.cytoplasmic_target,
        .geometry = needs.geometry && (snapshots || p.can_divide),
        .nuclei = snapshots && (needs.nuclei || initial.chemistry.tracks_mitosis)
    }, p.volume, columns, slots);
    view.kinematics = kinematics_binding::bind({
        .frame = initial.motion.diffusion_grid.frame,
        .chemotaxis = initial.chemotaxis,
        .motility = needs.motility,
        .speed = needs.speed,
        .bias = needs.bias,
        .pressure = snapshots || needs.pressure,
        .host_pressure = initial.host_columns && !needs.pressure,
        .orientation = initial.needs_orientation(p.can_divide),
        .host_orientation = initial.host_columns && !initial.polarized()
    }, p.kinematics, columns, slots);

    if (std::any_of(needs.mutable_secretion.begin(), needs.mutable_secretion.end(), [](auto flag) { return flag; }))
    {
        p.secretion_columns.resize(view.substrates_count);
        for (unsigned int s = 0; s < view.substrates_count; ++s)
            if (needs.mutable_secretion[s])
                p.secretion_columns[s].values = columns.allocate<real>(slots);
        view.rates.secretion = p.secretion_table.upload(p.secretion_columns);
        view.rates.width = view.substrates_count;
    }
    for (unsigned int d = 0; d < resident_death_models; ++d)
        if (needs.mutable_death[d]) view.rates.death[d] = columns.allocate<real>(slots, initial.host_columns);
}
} // namespace BioFVM
