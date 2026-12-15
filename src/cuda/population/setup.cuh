#pragma once

#include "../extensions/dispatch.cuh"
#include "attack_commit.cuh"
#include "mechanics_setup.cuh"
#include "seeding.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <thrust/iterator/counting_iterator.h>
#include <vector>

namespace BioFVM
{
struct population_plan
{
    cell_slot count, capacity;
    unsigned int spring_degree;
    bool linked_mechanics;
    bool automatic_springs;
};

static void distribute_population(gpu_resident_cells& p)
{
    auto& devices = p.field.devices;
    if (!devices.multiple())
        return;
    const auto spread = [&](auto&... columns) { (columns.distribute(devices), ...); };
    spread(p.profiles, p.pairs, p.spatial_scratch, p.velocities, p.voxel_reach, p.block_reach,
        p.centers, p.neighbor_offsets, p.neighbors, p.heads, p.tails, p.members);
    spread(p.spring_counts, p.spring_targets, p.spring_owners, p.detachments, p.attacks, p.attack_index, p.interaction_events,
        p.interaction_claims, p.interaction_keys, p.ordered_interaction_keys);
    spread(p.contact_locations, p.contact_members, p.contact_heads);
    for (auto* index : {&p.diffusion_index, &p.mechanics_index})
        spread(index->offsets, index->masks, index->prefixes);
    for (auto* columns : {&p.key_storage, &p.bin_rows, &p.snapshot_bin_rows})
        spread(columns->front(), columns->back());
}

static population_plan configure_population(gpu_resident_cells& p,
                                             const resident_population& initial, cell_slot capacity)
{
    const auto count = initial.generated_per_type ?
        initial.seed_types.size() * initial.generated_per_type : initial.locations.size();
    if (count > capacity || capacity == 0)
        throw std::invalid_argument("Invalid resident population capacity");
    p.motion = initial.motion;
    p.spacing = initial.spacing;
    p.voxel_volume = initial.voxel_volume;
    p.types_count = static_cast<unsigned int>(initial.types.size());
    p.capture_contacts = initial.capture_contacts;
    p.compact_snapshots = initial.compact_snapshots;
    p.report_phase_times = initial.report_phase_times;
    const bool automatic_springs = initial.springs_enabled &&
        std::any_of(initial.types.begin(), initial.types.end(), [](const resident_type& type) {
            return type.attachment_limit != 0 && type.attach_rate > 0.0;
        });
    p.generic_spring_forces = automatic_springs || (initial.springs_enabled && initial.attacks_enabled);
    p.ordered_contacts = initial.extensions.needs.spring_degree != 0;
    const auto spring_degree = (p.generic_spring_forces || initial.attacks_enabled || p.ordered_contacts)
        ? initial.spring_degree : 0u;
    const bool linked_mechanics = initial.linked_mechanics();
    p.implicit_mechanics_bins = initial.stencil_size == 0;
    p.mechanics_voxels = initial.mechanics_voxels;
    p.independent_events = !linked_mechanics && !spring_degree && !initial.attacks_enabled;
    p.can_divide = resident_division_possible(initial);
    return {static_cast<cell_slot>(count), capacity, spring_degree, linked_mechanics, automatic_springs};
}

static void reserve_relationships(gpu_resident_cells& p, const resident_population& initial,
                                  const population_plan& plan)
{
    const auto capacity = plan.capacity;
    const auto spring_degree = plan.spring_degree;
    if (spring_degree)
    {
        p.spring_counts.reserve(capacity);
        CUDA_CHECK(cudaMemset(p.spring_counts.data(), 0, capacity * sizeof(unsigned int)));
        if (capacity > std::numeric_limits<std::size_t>::max() / spring_degree)
            throw std::length_error("Spring storage exceeds the addressable slot range");
        const auto edges = spring_row_offset(capacity, spring_degree);
        p.spring_targets.reserve(edges);
        if (plan.automatic_springs)
            p.detachments.reserve(edges);
        if (int(plan.automatic_springs) + int(initial.attacks_enabled) + int(p.ordered_contacts) > 1)
            p.spring_owners.reserve(edges);
    }
    if (initial.attacks_enabled)
    {
        p.attacks.reserve(capacity);
        p.attack_index.reserve(capacity);
    }
    if (p.capture_contacts)
    {
        p.contact_counts = p.columns.allocate<unsigned int>(capacity, initial.host_columns);
        if (!p.implicit_mechanics_bins)
            p.contact_locations.reserve(capacity);
        if (plan.linked_mechanics)
        {
            p.contact_members.reserve(capacity);
            p.contact_heads.reserve(p.mechanics_voxels);
        }
        p.contact_ids = p.columns.allocate<gpu_cell_id>(capacity, initial.host_columns);
        p.contact_population.reserve(1);
    }
}

static void initialize_membership(gpu_resident_cells& p, const resident_population& initial,
                                  const population_plan& plan)
{
    if (!plan.linked_mechanics)
        return;
    p.members.reserve(plan.capacity);
    if (initial.generated_per_type)
    {
        p.heads.reserve(p.mechanics_voxels);
        p.tails.reserve(p.mechanics_voxels);
        CUDA_CHECK(cudaMemset(p.heads.data(), 0xff, p.mechanics_voxels * sizeof(cell_slot)));
        CUDA_CHECK(cudaMemset(p.tails.data(), 0xff, p.mechanics_voxels * sizeof(cell_slot)));
        return;
    }
    std::vector<mechanics_membership_link> members(plan.count, {gpu_no_contact, gpu_no_contact, -1});
    std::vector<cell_slot> heads(p.mechanics_voxels, gpu_no_contact), tails = heads;
    for (unsigned int voxel = 0; voxel < p.mechanics_voxels; ++voxel)
    {
        const auto begin = initial.membership.offsets[voxel];
        const auto end = initial.membership.offsets[voxel + 1];
        for (auto i = begin; i < end; ++i)
        {
            const auto slot = initial.membership.cells[i];
            members[slot] = {i + 1 == end ? gpu_no_contact : initial.membership.cells[i + 1],
                i == begin ? gpu_no_contact : initial.membership.cells[i - 1], static_cast<int>(voxel)};
        }
        if (begin != end)
        {
            heads[voxel] = initial.membership.cells[begin];
            tails[voxel] = initial.membership.cells[end - 1];
        }
    }
    p.heads.upload(heads);
    p.tails.upload(tails);
    p.members.upload(members);
}

static resident_view initialize_columns(gpu_resident_cells& p, const resident_population& initial,
                                        const population_plan& plan, std::span<const resident_type> types,
                                        const column_requirements& needs)
{
    schedule_population(p, p.columns.paged() ? plan.count : plan.capacity, plan.capacity);
    auto* cells = p.columns.allocate<resident_cell_state>(plan.capacity);
    const auto volumes = prepare_volumes(p, initial, plan.capacity);
    if (initial.report_phase_times)
        std::clog << "CUDA volumes host_slots " << initial.host_volume_slots << " host_bytes "
                  << initial.host_volume_slots * sizeof(volume_components) << '\n';
    auto* locations = p.columns.allocate<gpu_cell_location>(plan.capacity);
    if (!initial.locations.empty())
        CUDA_CHECK(cudaMemcpy(locations, initial.locations.data(), initial.locations.size() * sizeof(*locations),
                              cudaMemcpyHostToDevice));
    p.control.upload(std::array{resident_control{.count = plan.count, .next_id = plan.count}});
    const auto width = initial.conserved_custom.size();
    auto* custom = p.columns.allocate<real>(plan.capacity, false, width);
    if (!initial.custom_values.empty())
    {
        if (initial.custom_values.size() != plan.count * width)
            throw std::invalid_argument("Custom values do not match the initial population");
        CUDA_CHECK(cudaMemcpy(custom, initial.custom_values.data(), initial.custom_values.size() * sizeof(real),
                              cudaMemcpyHostToDevice));
    }
    const auto& rules = initial.rule_program;
    const auto& contacts = rules.contacts;
    resident_view view{
        .cells = cells,
        .volumes = volumes,
        .locations = locations,
        .frame = initial.motion.diffusion_grid.frame,
        .heads = p.heads.data(),
        .tails = p.tails.data(),
        .members = p.members.data(),
        .control = p.control.data(),
        .spring_counts = p.spring_counts.data(),
        .spring_targets = p.spring_targets.data(),
        .spring_owners = p.spring_owners.data(),
        .attacks = {p.attacks.data(), p.attack_index.data()},
        .spring_degree = plan.spring_degree,
        .custom_values = custom,
        .custom_defaults = p.custom_defaults.upload(initial.custom_defaults),
        .conserved_custom = p.conserved_custom.upload(initial.conserved_custom),
        .custom_width = static_cast<unsigned int>(initial.conserved_custom.size()),
        .types = p.types.upload(types),
        .substrates = p.substrates.upload(initial.substrates),
        .interaction_rates = initial.interactions_enabled ? p.interaction_rates.upload(initial.interaction_rates) : nullptr,
        .types_count = p.types_count,
        .chemotaxis = p.chemotaxis.upload(initial.chemotaxis),
        .transformations = initial.transformations_enabled ? p.transformations.upload(initial.transformations) : nullptr,
        .asymmetric_probabilities = initial.asymmetric_enabled ?
            p.asymmetric_probabilities.upload(initial.asymmetric_probabilities) : nullptr,
        .rule_program = {
            p.rules.upload(rules.rules), p.signals.upload(rules.signals),
            {rules.rates.bindings.empty() ? nullptr : p.rule_rate_offsets.upload(rules.rates.offsets),
             p.rule_rate_bindings.upload(rules.rates.bindings)}},
        .rule_state = {
            p.columns.allocate<real>(plan.capacity, false, rules.rate_width),
            p.columns.allocate<unsigned int>(plan.capacity, false, contacts.width),
            p.contact_by_type.upload(contacts.by_type),
            rules.rate_width, contacts.width, contacts.live, contacts.dead},
        .phases = p.phases.upload(initial.phases),
        .links = p.links.upload(initial.links),
        .substrates_count = p.field.p.ns,
        .capacity = plan.capacity,
        .seed = initial.seed,
        .distributed = p.field.devices.multiple()
    };
    prepare_columns(p, view, initial, needs);
    return view;
}

static void reserve_event_scratch(gpu_resident_cells& p, const resident_population& initial)
{
    const auto capacity = p.view.capacity;
    resident_prepare_indices(p);
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, p.population_select_bytes, thrust::make_counting_iterator(cell_slot{0}),
        p.moved_slots, p.moved_count.data(), capacity, resident_population_event{p.view}));
    if (p.view.members)
        CUDA_CHECK(cub::DeviceSelect::If(nullptr, p.select_bytes, thrust::make_counting_iterator(cell_slot{0}),
            p.moved_slots, p.moved_count.data(), capacity, resident_moved_voxel{p.view}));
    if (initial.interactions_enabled)
    {
        const bool batched_attacks = attack_only_interactions(initial);
        p.interaction_events.reserve(capacity);
        if (!batched_attacks)
            p.interaction_claims.reserve(capacity);
        const auto keys_per_slot = batched_attacks ? 1 : 2 * sizeof(cell_slot) / sizeof(gpu_cell_id);
        p.interaction_keys.reserve(static_cast<std::size_t>(capacity) * keys_per_slot);
        p.ordered_interaction_keys.reserve(capacity);
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, p.interaction_sort_bytes,
            p.interaction_keys.data(), p.ordered_interaction_keys.data(), p.moved_slots, p.bin_keys, capacity));
        if (batched_attacks)
        {
            CUDA_CHECK(select_attack_changes(p, nullptr));
            CUDA_CHECK(sort_attacks_by_target(p, nullptr));
        }
        else if (independent_interaction_types(initial))
            CUDA_CHECK(select_interaction_removals(p, nullptr));
    }
    p.select_scratch.reserve(std::max({p.select_bytes, p.population_select_bytes,
        p.interaction_sort_bytes, p.interaction_select_bytes, p.attack_batch.sort_bytes, p.attack_batch.select_bytes,
        p.mechanics_index.sort_bytes, p.mechanics_index.scan_bytes, p.diffusion_index.sort_bytes,
        p.diffusion_index.scan_bytes, p.partitions.scan_bytes, p.maximum_extent_bytes}));
}

resident_cells_handle make_resident_cells(gpu_field& field, const resident_population& initial,
                                          cell_slot capacity)
{
    resident_cells_handle population(new gpu_resident_cells(field));
    auto& p = *population;
    const auto plan = configure_population(p, initial, capacity);
    const column_requirements needs(initial, p.field.p.ns);
    const auto can_die = std::any_of(needs.can_die.begin(), needs.can_die.end(), [](bool value) { return value; });
    p.refresh_work_rows = p.independent_events && plan.capacity >= 65'536 &&
        (p.can_divide || can_die || !initial.insertion_types.empty());
    p.columns.configure(plan.capacity, plan.count, p.refresh_work_rows, initial.report_phase_times);
    distribute_population(p);
    reserve_relationships(p, initial, plan);
    if (initial.extensions.configuration)
        p.extensions = std::make_unique<extensions::Devices>(*initial.extensions.configuration);
    initialize_membership(p, initial, plan);

    resident_profile_tables profiles;
    const auto types = prepare_profile_types(initial, profiles);
    p.view = initialize_columns(p, initial, plan, types, needs);
    p.rule_driven_attacks = initial.rule_program.changes_attack_rates;
    if (initial.rule_program.rate_width && initial.capture_cell_metadata)
        p.snapshot_rule_layout = std::make_shared<const rule_rate_layout>(initial.rule_program.rates);
    std::vector<resident_seed> seeds_by_type;
    seeds_by_type.reserve(initial.seed_types.size());
    for (const auto& cell : initial.seed_types)
        seeds_by_type.push_back(profiles.pack(cell));
    bind_profiles(p, initial, types, seeds_by_type, profiles);
    // Imported rows can introduce their own coefficients. Finish collecting
    // those profiles before publishing the tables to the device.
    if (!initial.generated_per_type)
        load_imports(p, initial, seeds_by_type, profiles);
    if (!initial.insertion_types.empty())
    {
        if (seeds_by_type.empty())
            for (const auto& cell : initial.insertion_types)
                seeds_by_type.push_back(profiles.pack(cell));
        p.insertion_seeds.upload(seeds_by_type);
    }
    profiles.upload(p);

    prepare_force_strengths(p, initial);
    prepare_interaction_reach(p, initial);
    reserve_mechanics_scratch(p);
    reserve_event_scratch(p, initial);
    try_stage_motion(p);
    p.columns.check_growth_budget();
    if (initial.report_phase_times)
    {
        p.columns.report();
        const auto mechanics = plan.linked_mechanics ? "linked" : p.implicit_mechanics_bins ? "spatial" : "indexed";
        std::clog << "CUDA precision fp" << 8 * sizeof(real) << " state_bytes " << sizeof(resident_cell_state)
                  << " location_bytes " << sizeof(gpu_cell_location) << " volume_bytes " << sizeof(volume_components)
                  << " pair_bytes " << sizeof(resident_pair_cell) << '\n';
        std::clog << "CUDA population source " << (initial.generated_per_type ? "generated" : "imported")
                  << " mechanics " << mechanics << " can_divide " << p.can_divide << " can_die " << can_die
                  << " rate_columns "
                  << std::count(needs.mutable_rates.begin(), needs.mutable_rates.end(), true) << '\n';
        std::clog << "CUDA scratch selection_bytes " << p.select_scratch.capacity()
                  << " spatial_bytes " << p.spatial_scratch.capacity()
                  << " velocity_bytes " << p.velocities.capacity() * sizeof(resident_velocity)
                  << " partition_bytes " << p.partitions.radix.capacity() << '\n';
    }
    if (initial.generated_per_type)
        generate_population(p, plan.count, initial.generated_per_type, seeds_by_type);
    return population;
}

void resident_cells_deleter::operator()(gpu_resident_cells* cells) const noexcept
{
    if (cells)
        cells->columns.report_peak();
    delete cells;
}
} // namespace BioFVM
