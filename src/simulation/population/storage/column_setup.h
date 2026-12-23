#pragma once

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

    bool nuclear_target{}, cytoplasmic_target{}, extrusion{};

    static bool same_bits(real left, real right)
    {
        return Kokkos::bit_cast<real_bits>(left) == Kokkos::bit_cast<real_bits>(right);
    }

    void inspect_seed(const resident_cell& cell, const resident_type& type)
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
        extrusion = std::any_of(initial.plate.begin(), initial.plate.end(),
            [](const auto& p) { return p.extrusion.initiation_per_min > 0; });
        pressure |= extrusion;
        pressure |= std::any_of(initial.chemistry.regulators.begin(), initial.chemistry.regulators.end(),
            [](const auto& input) { return input.source == regulator_source::pressure; });
        for (const auto& profile : initial.chemistry.profiles)
        {
            if (profile.apoptosis.death_model < resident_death_models)
                can_die[profile.apoptosis.death_model] = true;
            if (profile.replication.death_rate && profile.replication.death_model < resident_death_models)
                can_die[profile.replication.death_model] = true;
        }
        const auto& requested = initial.extensions.needs;
        nuclear_target |= requested.nuclear_target;
        for (auto s : requested.secretion)
        {
            if (s >= substrates) throw std::invalid_argument("Extension requested an unknown secretion field");
            mutable_secretion[s] = true;
        }
        for (unsigned int d = 0; d < resident_death_models; ++d)
        {
            can_die[d] |= requested.can_die[d];
            mutable_death[d] |= requested.death_rates[d];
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
    if (!initial.plate.empty())
    {
        view.plate_types = p.plate_types.upload(initial.plate);
        view.plate = columns.allocate<plate_attachment>(slots);
        if (needs.extrusion) view.extrusion = columns.allocate<live_extrusion>(slots);
        if (std::any_of(initial.plate.begin(), initial.plate.end(), [](const auto& p) { return p.spreading.target_area > 0; }))
            view.footprints = columns.allocate<cell_footprint>(slots);
    }
    if (initial.track_lineage)
        view.lineage = p.lineage.allocate(columns, slots, needs.extrusion);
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
    const auto& chemistry = initial.chemistry;
    if (!chemistry.profiles.empty())
    {
        p.chemical_pool_names = chemistry.pool_names;
        p.chemical_flux_names = chemistry.flux_names;
        p.production_variation_targets = chemistry.variation_targets;
        p.chemical_profiles.upload(chemistry.profiles);
        if (chemistry.tracks_forks || chemistry.tracks_mitosis)
            p.fork_profiles = chemistry.profiles;
        p.chemical_species_records.upload(chemistry.species);
        p.chemical_reactions.upload(chemistry.reactions);
        p.chemical_regulators.upload(chemistry.regulators);
        p.chemical_terms.upload(chemistry.terms);
        p.chemical_partition_shares.upload(chemistry.partition_shares);
        const auto width = static_cast<unsigned int>(p.chemical_pool_names.size());
        const auto flux_width = static_cast<unsigned int>(chemistry.flux_names.size());
        view.chemistry = {p.chemical_profiles.data(), p.chemical_species_records.data(), p.chemical_reactions.data(),
                          p.chemical_terms.data(), width ? columns.allocate<real>(slots, false, width) : nullptr,
                          chemistry.replicates ? columns.allocate<replication_state>(slots) : nullptr, width,
                          flux_width ? columns.allocate<chemical_flux>(slots, false, flux_width) : nullptr, flux_width,
                          nullptr, view.intracellular.width, view.distributed, p.chemical_regulators.data(),
                          chemistry.tracks_damage ? columns.allocate<dna_damage_state>(slots) : nullptr,
                          chemistry.gates_entry ? columns.allocate<molecular_checkpoint>(slots) : nullptr,
                          chemistry.tracks_forks ? columns.allocate<replication_forks>(slots) : nullptr,
                          chemistry.tracks_apoptosis ? columns.allocate<intrinsic_apoptosis>(slots) : nullptr,
                          chemistry.tracks_contacts ? columns.allocate<unsigned int>(slots) : nullptr};
        if (std::any_of(chemistry.profiles.begin(), chemistry.profiles.end(), [](const auto& profile) {
                return profile.replication.target > 0 && !profile.forks.enabled();
            }))
            view.chemistry.roundoff = columns.allocate<replication_roundoff>(slots);
        if (chemistry.tracks_mitosis)
            view.chemistry.mitosis = columns.allocate<mitotic_progression>(slots);
        p.lesion_columns = chemistry.lesion_columns;
        if (!p.lesion_columns.empty())
        {
            p.lesion_classes.upload(chemistry.lesion_classes);
            p.repairs.upload(chemistry.repairs);
            view.chemistry.classes = p.lesion_classes.data();
            view.chemistry.routes = p.repairs.data();
            view.chemistry.lesion_width = static_cast<unsigned int>(p.lesion_columns.size());
            view.chemistry.lesions = columns.allocate<lesion_value>(slots, false, view.chemistry.lesion_width);
        }
        p.locus_names = chemistry.locus_names;
        if (!p.locus_names.empty())
        {
            p.loci.upload(chemistry.loci);
            view.chemistry.loci = p.loci.data();
            view.chemistry.locus_width = static_cast<unsigned int>(p.locus_names.size());
            view.chemistry.chromatin = columns.allocate<chromatin_state>(slots, false, view.chemistry.locus_width);
        }
        view.chemistry.partition_shares = p.chemical_partition_shares.data();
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
        if (!chemistry.variation_targets.empty())
        {
            view.chemistry.variation_width = static_cast<unsigned int>(chemistry.variation_targets.size());
            view.chemistry.variation = columns.allocate<production_variation_state>(slots, false,
                                                                                     view.chemistry.variation_width);
        }
        bool growth = false, memory = false;
        std::size_t stride = 0;
        for (const auto& profile : chemistry.profiles)
        {
            growth |= profile.synthesis.solid_yield > 0;
            memory |= profile.synthesis.memory_min > 0;
            stride = std::max(stride, chemical_workspace::width(profile));
        }
        if (growth)
            view.chemistry.growth = columns.allocate<protein_growth_state>(slots);
        if (memory)
            view.chemistry.maintenance = columns.allocate<maintenance_history>(slots);
        if (stride > chemical_workspace::local_values)
        {
            // Reuse bounded scratch across batches, including mixed populations.
            constexpr std::size_t max_bytes = 32u * 1024u * 1024u;
            const auto bytes = std::min(max_bytes, p.field.devices.free_bytes(0) / 16);
            const auto rows = bytes / sizeof(real) / stride;
            if (!rows)
                throw std::length_error("Chemistry row needs " + std::to_string(stride * sizeof(real)) +
                                        " scratch bytes, budget is " + std::to_string(bytes));
            p.chemical_stride = stride;
            p.chemical_scratch.reserve(std::min<std::size_t>(rows, slots) * stride);
        }
        if (p.report_phase_times)
        {
            const auto batch = p.chemical_stride ? p.chemical_scratch.capacity() / p.chemical_stride : slots;
            std::clog << "Chemistry workspace scalars " << stride << " batch_rows " << batch
                      << " scratch_bytes " << p.chemical_scratch.capacity() * sizeof(real)
                      << " batches_at_capacity " << 1 + (slots - 1) / batch << '\n';
        }
    }
    else if (view.plate && view.intracellular)
    {
        view.chemistry.membrane_width = view.intracellular.width;
        view.chemistry.distributed = view.distributed;
    }
    if (const auto count = view.chemistry.removed_width())
    {
        p.removed_chemistry.reserve(count);
        view.chemistry.removed = p.removed_chemistry.data();
        fill_bytes(view.chemistry.removed, 0, count * sizeof(double));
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
    if ((needs.nuclei || initial.chemistry.tracks_mitosis) && initial.observation.snapshots)
        view.nuclei = columns.allocate<unsigned int>(slots);
    if (needs.bias)
        view.bias_direction = columns.allocate<resident_direction>(slots);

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
