#pragma once

#include "simulation/intracellular/storage/protein_synthesis.h"
#include "simulation/mechanics/storage/plate.h"
#include "simulation/mechanics/storage/temporal.h"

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

class prepared_columns
{
    gpu_resident_cells& population;
    resident_view bound;
    prepared_columns(gpu_resident_cells& p, resident_view view) : population(p), bound(view) {}

  public:
    prepared_columns(const prepared_columns&) = delete;
    prepared_columns(prepared_columns&&) = default;

    [[nodiscard]] static prepared_columns prepare_columns(gpu_resident_cells&, resident_view, const Population_Setup&,
                                                          const column_requirements&, const spring_requirements&);
    void publish() && { population.view = bound; }
};

inline prepared_columns prepared_columns::prepare_columns(
    gpu_resident_cells& p, resident_view view, const Population_Setup& initial,
    const column_requirements& needs, const spring_requirements& springs)
{
    initial.chemistry.validate_regulators();
    const auto slots = view.runtime.capacity;

    auto& columns = p.execution.columns;
    static_assert(RelationshipBinding<springs_binding, cell_slot>);
    static_assert(RelationshipBinding<attacks_binding, cell_slot>);
    static_assert(HostWorkspace<transport_workspace_storage<>>);
    static_assert(HostWorkspace<transport_diagnostics_storage<>>);
    static_assert(HostWorkspace<arbitration_storage>);
    static_assert(HostWorkspace<spatial_workspace_storage>);
    static_assert(ParameterBinding<interaction_rates_binding>);
    static_assert(HistoryBinding<history_binding<>, column_storage, cell_slot>);
    view.springs = springs_binding::bind(springs, p.springs, slots);
    view.attacks = attacks_binding::bind(initial.attacks_enabled, p.attacks, slots);
    view.interaction_rates = interaction_rates_binding::bind(
        {initial.interactions_enabled ? std::span(initial.interaction_rates) : std::span<const gpu_interaction_rates>{}},
        p.interaction_rates);
    const history_requirements history{
        .snapshots = initial.observation.snapshots, .host_columns = initial.host_columns,
        .implicit = p.spatial.implicit_mechanics_bins, .linked = initial.linked_mechanics(),
        .vertical = !initial.plate.empty() && initial.plate.front().vertical,
        .variable_reach = initial.rule_program.changes_adhesion_distance, .voxels = p.spatial.mechanics_voxels};
    history_binding<>::bind(history, p.history, columns, slots);

    static_assert(PersistentBinding<custom_data_binding<>, column_storage, cell_slot>);
    static_assert(ParameterBinding<rule_program_binding<>>);
    static_assert(PersistentBinding<rule_state_binding<>, column_storage, cell_slot>);
    view.custom_data = custom_data_binding<>::bind(initial.custom_data, p.custom_data, columns, slots);
    view.rule_program = rule_program_binding<>::bind(initial.rule_program, p.rule_program);
    view.rule_state = rule_state_binding<>::bind({initial.rule_program, initial.observation.snapshots},
                                                  p.rule_state, columns, slots);

    static_assert(ColumnBinding<hypoxia_binding, column_storage, cell_slot>);
    view.hypoxia = hypoxia_binding::bind(std::any_of(initial.types.begin(), initial.types.end(),
        [](const auto& type) { return type.hypoxia.threshold > 0; }), columns, slots);
    static_assert(ColumnBinding<temporal_adaptation_binding, column_storage, cell_slot>);
    view.temporal_adaptation = temporal_adaptation_binding::bind(std::any_of(initial.types.begin(), initial.types.end(),
        [](const auto& type) { return type.motility.temporal; }), columns, slots);
    static_assert(ColumnBinding<temporal_twiddle_binding, column_storage, cell_slot>);
    view.temporal_twiddle = temporal_twiddle_binding::bind(std::any_of(initial.types.begin(), initial.types.end(),
        [](const auto& type) { return type.motility.twiddle_time > real(0); }), columns, slots);
    static_assert(ColumnBinding<temporal_memory_binding, column_storage, cell_slot>);
    view.temporal_memory = temporal_memory_binding::bind(std::any_of(initial.types.begin(), initial.types.end(),
        [](const auto& type) { return type.motility.rate_response > real(0); }), columns, slots);
    static_assert(ColumnBinding<temporal_persistence_binding, column_storage, cell_slot>);
    view.temporal_persistence = temporal_persistence_binding::bind(std::any_of(initial.types.begin(), initial.types.end(),
        [](const auto& type) { return type.motility.temporal && type.motility.persistence_time_spread > real(0); }), columns, slots);
    static_assert(ParameterBinding<environment_binding>);
    view.environment = environment_binding::bind(
        {initial.plate, initial.coating, p.execution.field.mesh.boundary(), p.execution.field.fibers.data()}, p.environment);
    static_assert(ColumnBinding<plate_binding, column_storage, cell_slot>);
    static_assert(ColumnBinding<extrusion_binding, column_storage, cell_slot>);
    static_assert(ColumnBinding<footprints_binding, column_storage, cell_slot>);
    view.plate = plate_binding::bind(needs.plate, columns, slots);
    view.extrusion = extrusion_binding::bind(needs.plate, columns, slots);
    view.footprints = footprints_binding::bind(needs.plate, columns, slots);
    static_assert(HostQueue<lineage_event_storage<>>);
    static_assert(PersistentBinding<lineage_binding<>, column_storage, cell_slot>);
    view.lineage = lineage_binding<>::bind({initial.track_lineage, needs.plate.extrusion}, p.lineage_events, columns, slots);
    const auto fields = p.execution.field.p.ns;
    const auto types = initial.types.size();
    const auto& program = initial.metabolism;
    static_assert(ColumnBinding<internalized_binding, column_storage, cell_slot>);
    static_assert(PersistentBinding<intracellular_binding<>, column_storage, cell_slot>);
    view.internalized = internalized_binding::bind(initial.track_internalized_substrates ? fields : 0, columns, slots);
    view.intracellular = intracellular_binding<>::bind({program.membrane, program.membrane_carriers, types, fields},
                                                        p.intracellular, columns, slots);
    p.membrane_lysis_release = p.intracellular.releases();
    const auto& chemistry = initial.chemistry;
    p.diffusion_emits_events = needs.plate.extrusion || chemistry.tracks_forks || chemistry.tracks_apoptosis;
    if (!chemistry.profiles.empty())
    {
        static_assert(PersistentBinding<replication_forks_binding, column_storage, cell_slot>);
        view.chemistry.persistent.replication_forks = replication_forks_binding::bind(
            chemistry, p.replication_forks, columns, slots);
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
        static_assert(ColumnBinding<fork_labels_binding, column_storage, cell_slot>);
        view.chemistry.persistent.fork_labels = fork_labels_binding::bind(
            chemistry.tracks_labels, columns, slots);
        static_assert(ColumnBinding<fork_response_binding, column_storage, cell_slot>);
        view.chemistry.persistent.fork_response = fork_response_binding::bind(
            chemistry.tracks_response, columns, slots);
        static_assert(ColumnBinding<fork_handoff_binding, column_storage, cell_slot>);
        view.chemistry.persistent.fork_handoff = fork_handoff_binding::bind(
            chemistry.tracks_handoff, columns, slots);
        static_assert(ColumnBinding<dormant_origins_binding, column_storage, cell_slot>);
        view.chemistry.persistent.dormant_origins = dormant_origins_binding::bind(
            chemistry.tracks_dormant_origins, columns, slots);
        static_assert(ColumnBinding<fork_recovery_binding, column_storage, cell_slot>);
        view.chemistry.persistent.fork_recovery = fork_recovery_binding::bind(
            chemistry.tracks_fork_recovery, columns, slots);
        static_assert(ColumnBinding<protein_synthesis_binding, column_storage, cell_slot>);
        view.chemistry.persistent.protein_synthesis = protein_synthesis_binding::bind(
            protein_synthesis_requirements::resolve(chemistry.profiles), columns, slots);
        std::size_t stride = 0;
        for (const auto& profile : chemistry.profiles)
            stride = std::max(stride, chemical_workspace::width(profile));
        static_assert(HostWorkspace<chemistry_workspace_storage<>>);
        p.chemistry_workspace.reserve(stride, slots,
            stride > chemical_workspace::local_values ? p.execution.field.devices.free_bytes(0) : 0);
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
        chemistry.enabled() || view.plate.enabled() ? view.intracellular.columns() : 0,
        view.chemistry.persistent.fluxes.columns(), view.chemistry.persistent.replication.enabled(), view.runtime.distributed};
    view.chemistry.persistent.removal_ledger = removal_ledger_binding<>::bind(layout, p.removal_ledger);
    static_assert(PersistentBinding<metabolism_binding<>, column_storage, cell_slot>);
    static_assert(PersistentBinding<atp_rates_binding<>, column_storage, cell_slot>);
    static_assert(PersistentBinding<biosynthesis_binding<>, column_storage, cell_slot>);
    static_assert(ParameterBinding<oxidation_binding<>>);
    static_assert(ParameterBinding<carbon_entry_binding<>>);
    static_assert(PersistentBinding<buffer_binding<>, column_storage, cell_slot>);
    const auto width = program.columns.size();
    view.metabolism = metabolism_binding<>::bind({program.columns, program.kinetics, program.yields, types, fields},
                                                 p.metabolism, columns, slots);
    p.support_footprint = view.metabolism.enabled() && program.support_footprint;
    view.atp_rates = atp_rates_binding<>::bind({program.atp, types, width}, p.atp_rates, columns, slots);
    view.biosynthesis = biosynthesis_binding<>::bind(
        {program.biosynthesis_types, program.biosynthesis_terms, types, width}, p.biosynthesis, columns, slots);
    view.oxidation = oxidation_binding<>::bind({program.oxidation, types, width, fields}, p.oxidation);
    view.carbon_entry = carbon_entry_binding<>::bind(program.carbon_entry, p.carbon_entry);
    view.buffer = buffer_binding<>::bind({p.execution.field.buffer, fields}, p.buffer, columns, slots);
    static_assert(PersistentBinding<substrates_binding<>, column_storage, cell_slot>);
    view.substrates = substrates_binding<>::bind(
        {initial.substrates, initial.substrate_indices, types, initial.locations.size(), fields,
         initial.observation.snapshots}, p.substrates, columns, slots);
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

    static_assert(PersistentBinding<secretion_binding<>, column_storage, cell_slot>);
    static_assert(ColumnBinding<rates_binding, column_storage, cell_slot>);
    view.secretion = secretion_binding<>::bind({needs.mutable_secretion, fields}, p.secretion, columns, slots);
    view.rates = rates_binding::bind({needs.mutable_death, initial.host_columns}, columns, slots);
    if (!initial.locations.empty())
        view.kinematics.import_locations(initial.locations, upload_bytes);
    return {p, view};
}
} // namespace BioFVM
