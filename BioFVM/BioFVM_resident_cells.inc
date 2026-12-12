// Included by the CUDA diffusion translation unit to share its field and math.
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)

struct resident_control
{
    unsigned int count, next_id, population_events, interaction_removals;
    bool exhausted;
};

static constexpr unsigned int resident_rate_count = resident_max_substrates + resident_death_models;

struct resident_rates
{
    double* values = nullptr;
    int columns[resident_rate_count]{};
    unsigned int width = 0;
};

struct resident_volume_profile
{
    double fluid, nuclear, cytoplasmic, calcification;
};

struct resident_integrity_profile
{
    double damage, repair;
};

struct resident_direction
{
    double axes[3];
};

struct resident_seed
{
    resident_cell_state state;
    double pressure, cytoplasmic_target, speed;
    resident_direction orientation, bias_direction;
    unsigned int geometry_type, nuclei;
    double secretion[resident_max_substrates];
    double death_rates[resident_death_models];
};

static_assert(sizeof(resident_cell_state) == 184);

struct resident_view
{
    resident_cell_state* cells;
    gpu_cell_location* locations;
    unsigned int* heads;
    unsigned int* tails;
    mechanics_membership_link* members;
    resident_control* control;
    unsigned int* spring_counts;
    unsigned int* spring_targets;
    resident_attack_state* attacks;
    unsigned int spring_degree;
    double* custom_values;
    const double* custom_defaults;
    const unsigned char* conserved_custom;
    unsigned int custom_width;
    const resident_type* types;
    const resident_substrate* substrates;
    const gpu_interaction_rates* interaction_rates;
    unsigned int types_count;
    const double* chemotaxis;
    const double* transformations;
    const double* asymmetric_probabilities;
    const resident_rule* rules;
    const gpu_rule_signal* signals;
    const resident_phase* phases;
    const gpu_cycle_link* links;
    const resident_volume_profile* volume_profiles;
    const resident_integrity_profile* integrity_profiles;
    double* pressure;
    resident_direction* orientation;
    resident_direction* bias_direction;
    double* cytoplasmic_target;
    double* migration_speed;
    unsigned int* geometry_type;
    unsigned int* nuclei;
    unsigned int substrates_count, capacity, seed;
    resident_rates rates;
};

struct resident_pair_cell
{
    double radius;
    int type;
    bool evaluate, domain_wall;
};

static_assert(sizeof(resident_pair_cell) == 16);
using resident_pair_view = pair_geometry<resident_pair_cell>;
template<class Position>
using fine_pair_view = pair_geometry<resident_pair_cell, Position, float>;

struct resident_velocity
{
    double axes[3];
};

struct resident_bin_index
{
    device_buffer<unsigned int> offsets;
    std::array<unsigned int*, 2> slots{};
    const unsigned int* sorted_slots = nullptr;
    std::size_t sort_bytes = 0, scan_bytes = 0;
    int key_bits = 0;
};

struct resident_slab_rows
{
    unsigned int first, center, center_end, end;
};

struct gpu_resident_cells
{
    gpu_field* field = nullptr;
    resident_view view{};
    gpu_motion_step motion{};
    gpu_gradient_spacing spacing{};
    double voxel_volume = 0.0;
    std::uint64_t phenotype_epoch = 0, mechanics_epoch = 0;

    device_buffer<resident_cell_state> cells;
    device_buffer<double> rate_values, pressure, cytoplasmic_target, migration_speed;
    device_buffer<resident_direction> orientation, bias_direction;
    device_buffer<gpu_cell_location> locations;
    device_buffer<unsigned int> geometry_type, nuclei;
    device_buffer<resident_control> control;
    device_buffer<resident_type> types;
    device_buffer<resident_volume_profile> volume_profiles;
    device_buffer<resident_integrity_profile> integrity_profiles;
    device_buffer<type_pair_strength> type_pair_strengths;
    device_buffer<resident_substrate> substrates;
    device_buffer<gpu_interaction_rates> interaction_rates;
    device_buffer<gpu_interaction_result> interaction_events;
    device_buffer<unsigned long long> interaction_claims;
    device_buffer<std::uint64_t> interaction_keys, ordered_interaction_keys;
    std::size_t interaction_sort_bytes = 0, interaction_select_bytes = 0;
    device_buffer<double> affinities, chemotaxis, voxel_reach, transformations, asymmetric_probabilities;
    device_buffer<double> maximum_extent;
    device_buffer<float> compact_voxel_reach, compact_maximum_extent;
    unsigned int reach_tiles = 0;
    std::size_t maximum_extent_bytes = 0;
    device_buffer<resident_rule> rules;
    device_buffer<gpu_rule_signal> signals;
    device_buffer<resident_phase> phases;
    device_buffer<gpu_cycle_link> links;
    device_buffer<gpu_pair_voxel_center> centers;
    device_buffer<resident_pair_cell> pairs;
    device_buffer<unsigned char> spatial_scratch;
    spatial_xyz* sorted_positions = nullptr;
    unsigned int slab_capacity = 0;
    device_buffer<unsigned int> slab_boundaries;
    std::vector<unsigned int> host_slab_boundaries;
    std::vector<resident_slab_rows> slab_plan;
    device_buffer<resident_velocity> velocities;
    device_buffer<unsigned int> contact_counts;
    device_buffer<unsigned int> neighbor_offsets, neighbors, heads, tails, moved_count;
    device_buffer<mechanics_membership_link> members;
    std::array<device_buffer<unsigned int>, 2> key_storage;
    unsigned int* moved_slots = nullptr;
    unsigned int* bin_keys = nullptr;
    std::array<device_buffer<unsigned int>, 2> bin_rows, snapshot_bin_rows;
    resident_bin_index mechanics_index, diffusion_index;
    bool diffusion_index_dirty = true;
    device_buffer<unsigned char> select_scratch;
    std::size_t select_bytes = 0;
    unsigned int mechanics_voxels = 0, types_count = 0;
    bool capture_contacts = false, automated_springs = false;
    bool implicit_mechanics_bins = false;
    bool spatial_work = false;
    device_buffer<unsigned int> spring_counts, spring_targets, detachments;
    device_buffer<resident_attack_state> attacks;
    device_buffer<double> custom_values, custom_defaults;
    device_buffer<unsigned char> conserved_custom;
    device_buffer<gpu_cell_location> contact_locations;
    device_buffer<mechanics_membership_link> contact_members;
    device_buffer<unsigned int> contact_heads, contact_ids, contact_population;
};

static constexpr unsigned int resident_block = 128;

static unsigned int resident_blocks(std::size_t work)
{
    return static_cast<unsigned int>((work + resident_block - 1) / resident_block);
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

static __global__ void resident_secretion(resident_view view,
                                           const unsigned int* offsets, const unsigned int* slots,
                                           double* density, unsigned int voxels, double dt, double voxel_volume)
{
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto voxel = thread / view.substrates_count;
    if (voxel >= voxels || offsets[voxel] == offsets[voxel + 1])
        return;
    const auto substrate = thread % view.substrates_count;
    auto& destination = density[substrate * voxels + voxel];
    double value = destination;
    for (auto index = offsets[voxel]; index < offsets[voxel + 1]; ++index)
    {
        const auto row = slots[index];
        const auto& cell = view.cells[row];
        const auto& rates = view.substrates[cell.type * view.substrates_count + substrate];
        const auto secretion = resident_secretion_rate(view, row, substrate);
        const auto uptake = cell.death < 0 ? rates.uptake : rates.uptake * 0.10;
        const auto weight = dt * cell.phenotype.total / voxel_volume;
        const auto source = ((0.0 + secretion) * rates.saturation) * weight;
        double denominator = 1.0 + weight * secretion;
        denominator += weight * uptake;
        const auto exported = cell.death < 0 ? (rates.export_rate * dt) * (1.0 / voxel_volume) : 0.0;
        value = (value + source) / denominator + exported;
    }
    destination = value;
}

static __device__ gpu_phenotype_input resident_phenotype_input(
    resident_view view, const resident_phenotype_state& state)
{
    const auto& rates = view.volume_profiles[state.volume_profile];
    const auto& integrity = view.integrity_profiles[state.integrity_profile];
    return {state.total, state.nuclear, state.fluid, state.nuclear_solid, state.cytoplasmic_solid,
        state.calcified, state.target_fluid, state.target_nuclear, state.target_ratio,
        rates.fluid, rates.nuclear, rates.cytoplasmic, rates.calcification,
        state.damage, integrity.damage, integrity.repair};
}

static __device__ void resident_enter(resident_cell_state& cell, const resident_type& type,
                                      resident_entry entry, double* cytoplasmic_target)
{
    auto& volume = cell.phenotype;
    if (entry == resident_entry::live)
    {
        volume.target_nuclear *= 2.0;
        if (cytoplasmic_target)
            *cytoplasmic_target *= 2.0;
        return;
    }
    if (entry == resident_entry::none)
        return;
    const auto& death = type.deaths[cell.death];
    const bool lysis = entry == resident_entry::lysis;
    volume.target_fluid = entry == resident_entry::necrosis ? 1.0 : 0.0;
    volume.target_nuclear = 0.0;
    if (cytoplasmic_target)
        *cytoplasmic_target = 0.0;
    if (!lysis)
        volume.target_ratio = 0.0;
    volume.volume_profile = lysis ? death.lysed_volume_profile : death.volume_profile;
    cell.rupture_volume = volume.total * (lysis ? 9e99 : death.relative_rupture);
}

static __device__ double* resident_custom(resident_view view, unsigned int slot)
{
    return view.custom_values + static_cast<std::size_t>(slot) * view.custom_width;
}

static __device__ void resident_change_type(resident_view view, unsigned int slot, unsigned int index)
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
    cell.phase = type.live_phase;
    cell.elapsed = type.default_elapsed;
    cell.phenotype.target_fluid = type.transform_target_fluid;
    cell.phenotype.target_nuclear = type.transform_target_nuclear;
    cell.phenotype.target_ratio = type.transform_target_ratio;
    cell.phenotype.damage = type.damage;
    cell.phenotype.integrity_profile = type.integrity_profile;
    if (view.migration_speed)
        view.migration_speed[slot] = type.motility.speed;
    for (int axis = 0; axis < 3; ++axis)
    {
        cell.motility[axis] = 0.0;
        if (view.bias_direction)
            view.bias_direction[slot].axes[axis] = type.motility.bias_direction[axis];
    }
    resident_store_rates(view, slot, type.secretion, type.death_rates);
}

static __global__ void resident_phenotype(resident_view view, const double* density, unsigned int voxels,
                                         double dt, std::uint64_t epoch)
{
    const auto slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= view.control->count || view.control->exhausted || view.cells[slot].outside)
        return;
    auto& cell = view.cells[slot];
    if (view.transformations && cell.death < 0)
    {
        const auto first_rate = cell.type * view.types_count;
        const gpu_transformation_cell input{cell.id, first_rate, first_rate + view.types_count};
        const auto target = select_transformation(input, view.transformations, dt, view.seed, epoch);
        if (target >= 0)
        {
            resident_change_type(view, slot, target);
            if (view.attacks)
            {
                view.attacks[slot].target = gpu_no_contact;
                view.attacks[slot].delivered = 0.0;
            }
        }
    }
    const auto& type = view.types[cell.type];
    const auto voxel = view.locations[slot].diffusion_voxel;
    for (auto i = type.first_rule; voxel >= 0 && i < type.last_rule; ++i)
    {
        const auto& rule = view.rules[i];
        const gpu_rule_job job{static_cast<unsigned int>(voxel), i, cell.death >= 0};
        const auto result = evaluate_density_rule(density, voxels, view.signals, rule.rule, job);
        if (result < -9e90)
            continue;
        switch (rule.target)
        {
        case resident_behavior::migration_speed: view.migration_speed[slot] = result; break;
        case resident_behavior::death_rate: resident_set_rate(view, slot, resident_max_substrates + rule.index, result); break;
        case resident_behavior::secretion: resident_set_rate(view, slot, rule.index, result); break;
        }
    }

    auto& volume = cell.phenotype;
    const auto updated = update_phenotype_values(resident_phenotype_input(view, volume), dt);
    volume.total = updated.total;
    volume.nuclear = updated.nuclear;
    volume.fluid = updated.fluid;
    volume.nuclear_solid = updated.nuclear_solid;
    volume.cytoplasmic_solid = updated.cytoplasmic_solid;
    volume.calcified = updated.calcified;
    volume.damage = updated.damage;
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
    const gpu_lifecycle_cell input{volume.total, cell.rupture_volume, phase, cell.id,
        0, cell.death < 0 ? resident_death_models : 0};
    const auto result = evaluate_lifecycle(input, view.links, choices, dt, view.seed, epoch);
    if (result.death_model >= 0)
    {
        cell.death = result.death_model;
        cell.phase = type.deaths[cell.death].first_phase;
        for (auto& speed : cell.motility)
            speed = 0.0;
        for (unsigned int s = 0; s < view.substrates_count; ++s)
            resident_set_rate(view, slot, s, 0.0);
        resident_enter(cell, type, view.phases[cell.phase].entry, cytoplasmic_target);
    }
    cell.elapsed = result.elapsed;
    if (result.destination >= 0)
    {
        const auto first = cell.death < 0 ? type.live_phase : type.deaths[cell.death].first_phase;
        cell.phase = first + result.destination;
        resident_enter(cell, type, view.phases[cell.phase].entry, cytoplasmic_target);
    }
    cell.divide = result.divide;
    cell.removal = result.remove ? 0 : gpu_no_contact;
    if (result.divide || result.remove)
        atomicExch(&view.control->population_events, 1u);
}

static __device__ void resident_rebin(gpu_cell_location& location, resident_cell_state& cell, gpu_motion_step grids)
{
    location.mechanics_voxel = motion_voxel(grids.mechanics_grid, location.position);
    location.diffusion_voxel = motion_voxel(grids.diffusion_grid, location.position);
    cell.outside = location.mechanics_voxel < 0;
    cell.active &= location.diffusion_voxel >= 0 && !cell.outside;
    cell.movable &= !cell.outside;
}

static __device__ void resident_replace_bin_slot(resident_view view, unsigned int slot,
                                                 mechanics_membership_link link)
{
    if (link.voxel < 0)
        return;
    if (link.previous == gpu_no_contact)
        view.heads[link.voxel] = slot;
    else
        view.members[link.previous].next = slot;
    if (link.next == gpu_no_contact)
        view.tails[link.voxel] = slot;
    else
        view.members[link.next].previous = slot;
}

static __device__ void resident_remove_from_bin(resident_view view, unsigned int slot)
{
    if (!view.members)
        return;
    auto& member = view.members[slot];
    if (member.voxel < 0)
        return;
    const auto tail = view.tails[member.voxel];
    const auto previous = view.members[tail].previous;
    view.tails[member.voxel] = previous;
    if (previous == gpu_no_contact)
        view.heads[member.voxel] = gpu_no_contact;
    else
        view.members[previous].next = gpu_no_contact;
    if (tail != slot)
    {
        view.members[tail] = member;
        resident_replace_bin_slot(view, tail, member);
    }
    member = {gpu_no_contact, gpu_no_contact, -1};
}

static __device__ void resident_append_to_bin(resident_view view, unsigned int slot, int voxel)
{
    if (!view.members)
        return;
    if (voxel < 0)
    {
        view.members[slot] = {gpu_no_contact, gpu_no_contact, -1};
        return;
    }
    const auto previous = view.tails[voxel];
    view.members[slot] = {gpu_no_contact, previous, voxel};
    if (previous == gpu_no_contact)
        view.heads[voxel] = slot;
    else
        view.members[previous].next = slot;
    view.tails[voxel] = slot;
}

static __device__ void resident_commit_bin(resident_view view, unsigned int slot)
{
    const auto voxel = view.locations[slot].mechanics_voxel;
    if (!view.members || view.members[slot].voxel == voxel)
        return;
    resident_remove_from_bin(view, slot);
    resident_append_to_bin(view, slot, voxel);
}

static __device__ int resident_secretion_voxel(resident_view view, unsigned int slot)
{
    const auto& cell = view.cells[slot];
    return cell.active && !cell.outside ? view.locations[slot].diffusion_voxel : -1;
}

static __host__ __device__ unsigned int* resident_springs(resident_view view, unsigned int slot)
{
    return view.spring_targets + static_cast<std::size_t>(slot) * view.spring_degree;
}

static __host__ __device__ void resident_detach_one(resident_view view, unsigned int source, unsigned int target)
{
    auto* edges = resident_springs(view, source);
    auto& count = view.spring_counts[source];
    for (unsigned int i = 0; i < count; ++i)
        if (edges[i] == target)
        {
            edges[i] = edges[--count];
            return;
        }
}

static __host__ __device__ void resident_detach(resident_view view, unsigned int a, unsigned int b)
{
    resident_detach_one(view, a, b);
    resident_detach_one(view, b, a);
}

static __host__ __device__ void resident_attach(resident_view view, unsigned int a, unsigned int b)
{
    auto& degree_a = view.spring_counts[a];
    auto& degree_b = view.spring_counts[b];
    auto* edges_a = resident_springs(view, a);
    for (unsigned int i = 0; i < degree_a; ++i)
        if (edges_a[i] == b)
            return;
    if (degree_a == view.spring_degree || degree_b == view.spring_degree)
    {
        view.control->exhausted = true;
        return;
    }
    edges_a[degree_a++] = b;
    resident_springs(view, b)[degree_b++] = a;
}

static __device__ void resident_disconnect(resident_view view, unsigned int slot)
{
    if (!view.spring_counts)
        return;
    auto* edges = resident_springs(view, slot);
    auto& count = view.spring_counts[slot];
    while (count > 0)
        resident_detach_one(view, edges[--count], slot);
}

static __device__ void resident_relocate_edges(resident_view view, unsigned int from, unsigned int to)
{
    if (view.spring_counts)
    {
        const auto count = view.spring_counts[from];
        const auto* old_edges = resident_springs(view, from);
        auto* new_edges = resident_springs(view, to);
        view.spring_counts[to] = count;
        for (unsigned int i = 0; i < count; ++i)
        {
            const auto other = new_edges[i] = old_edges[i];
            auto* neighbors = resident_springs(view, other);
            for (unsigned int edge = 0; edge < view.spring_counts[other]; ++edge)
                if (neighbors[edge] == from)
                    neighbors[edge] = to;
        }
    }
    if (!view.attacks)
        return;
    view.attacks[to] = view.attacks[from];
    for (unsigned int slot = 0; slot < view.control->count; ++slot)
        if (view.attacks[slot].target == from)
            view.attacks[slot].target = to;
}

static __device__ void resident_divide_cell(resident_view view, gpu_motion_step grids,
                                            std::uint64_t epoch, unsigned int slot)
{
    auto& control = *view.control;
    auto& parent = view.cells[slot];
    if (control.count == view.capacity || control.next_id > 0x7fffffffu)
    {
        control.exhausted = true;
        return;
    }
    parent.divide = false;
    resident_disconnect(view, slot);
    auto& volume = parent.phenotype;
    const auto& orientation = view.orientation[slot].axes;
    const gpu_division_input input{{orientation[0], orientation[1], orientation[2]},
        parent.radius, view.types[view.geometry_type[slot]].polarity, parent.id};
    const auto split = compute_division_displacement(input, view.seed, epoch);
    volume.total *= 0.5;
    volume.nuclear *= 0.5;
    volume.fluid *= 0.5;
    volume.nuclear_solid *= 0.5;
    volume.cytoplasmic_solid *= 0.5;
    volume.target_nuclear *= 0.5;
    parent.rupture_volume *= 0.5;
    parent.radius = pow(volume.total / 4.188790204786391, 0.333333333333333333333);
    const auto daughter_slot = control.count++;
    auto& daughter = view.cells[daughter_slot];
    daughter = parent;
    if (view.migration_speed)
        view.migration_speed[daughter_slot] = view.migration_speed[slot];
    if (view.cytoplasmic_target)
    {
        view.cytoplasmic_target[slot] *= 0.5;
        view.cytoplasmic_target[daughter_slot] = view.cytoplasmic_target[slot];
    }
    if (view.bias_direction)
        view.bias_direction[daughter_slot] = view.bias_direction[slot];
    resident_copy_rates(view, slot, daughter_slot);
    daughter.id = control.next_id++;
    if (view.custom_width)
    {
        auto* parent_values = resident_custom(view, slot);
        auto* daughter_values = resident_custom(view, daughter_slot);
        for (unsigned int i = 0; i < view.custom_width; ++i)
        {
            if (view.conserved_custom[i])
                parent_values[i] *= 0.5;
            daughter_values[i] = parent_values[i];
        }
    }
    if (view.spring_counts)
        view.spring_counts[daughter_slot] = 0;
    if (view.attacks)
    {
        view.attacks[slot].time = 0.0;
        view.attacks[daughter_slot] = view.attacks[slot];
    }
    if (view.pressure)
        view.pressure[daughter_slot] = 0.0;
    view.geometry_type[daughter_slot] = view.geometry_type[slot];
    if (view.nuclei)
        view.nuclei[daughter_slot] = 1;
    daughter.removal = gpu_no_contact;
    if (view.types[parent.type].asymmetric)
    {
        auto random = cell_random(view.seed, epoch, daughter.id, 13, 0);
        const auto* probabilities = view.asymmetric_probabilities + parent.type * view.types_count;
        for (unsigned int type = 0; type < view.types_count; ++type)
        {
            if (random <= probabilities[type])
            {
                if (type != parent.type)
                {
                    resident_change_type(view, daughter_slot, type);
                    if (view.attacks)
                        view.attacks[daughter_slot] = {0.0, 0.0, gpu_no_contact};
                }
                break;
            }
            random -= probabilities[type];
        }
    }
    for (auto& velocity : daughter.previous_velocity)
        velocity = 0.0;
    random_unit_direction(cell_random(view.seed, epoch, daughter.id, 12, 0),
                          cell_random(view.seed, epoch, daughter.id, 12, 1), false,
                          view.orientation[daughter_slot].axes);
    auto& parent_location = view.locations[slot];
    auto& daughter_location = view.locations[daughter_slot];
    daughter_location = parent_location;
    for (int axis = 0; axis < 3; ++axis)
    {
        daughter_location.position[axis] += split.displacement[axis];
        parent_location.position[axis] += -0.5 * split.displacement[axis];
    }
    resident_rebin(daughter_location, daughter, grids);
    resident_rebin(parent_location, parent, grids);
    resident_append_to_bin(view, daughter_slot, daughter_location.mechanics_voxel);
    resident_commit_bin(view, slot);
}

// One warp finds events in row order. Lane zero commits the ordered mutations.
static __global__ void resident_commit_population(resident_view view, gpu_motion_step grids, std::uint64_t epoch,
                                                  bool divide, unsigned int* removals,
                                                  const unsigned int* ordered_removal_count = nullptr)
{
    constexpr unsigned int warp_size = 32;
    constexpr unsigned int full_warp = 0xffffffffu;
    const auto lane = threadIdx.x;
    auto& control = *view.control;
    const auto initial = __shfl_sync(full_warp, lane == 0 ? control.count : 0u, 0);
    unsigned int removal_count = 0;
    if (lane == 0)
        removal_count = ordered_removal_count ? *ordered_removal_count : control.interaction_removals;
    removal_count = __shfl_sync(full_warp, removal_count, 0);
    const auto ready = lane == 0 && !control.exhausted &&
        (ordered_removal_count ? removal_count != 0 : control.population_events != 0);
    if (!__shfl_sync(full_warp, static_cast<unsigned int>(ready), 0))
        return;
    if (lane == 0)
        control.population_events = 0;

    if (ordered_removal_count)
    {
        for (auto i = lane; i < removal_count; i += warp_size)
            view.cells[removals[i]].removal = i;
        __syncwarp(full_warp);
    }
    if (divide)
    {
        for (unsigned int first = 0; first < initial; first += warp_size)
        {
            const auto slot = first + lane;
            auto pending = __ballot_sync(full_warp, slot < initial && view.cells[slot].divide);
            if (lane == 0)
                while (pending && !control.exhausted)
                {
                    const auto offset = __ffs(pending) - 1;
                    resident_divide_cell(view, grids, epoch, first + offset);
                    pending &= pending - 1;
                }
            const auto exhausted = __shfl_sync(full_warp, static_cast<unsigned int>(lane == 0 && control.exhausted), 0);
            if (exhausted)
                return;
        }

        removal_count = 0;
        // Daughters have no removal flag. Scan only the original population.
        for (unsigned int first = 0; first < initial; first += warp_size)
        {
            const auto slot = first + lane;
            auto pending = __ballot_sync(full_warp, slot < initial && view.cells[slot].removal != gpu_no_contact);
            if (lane == 0)
                while (pending)
                {
                    const auto row = first + __ffs(pending) - 1;
                    view.cells[row].removal = removal_count;
                    removals[removal_count++] = row;
                    pending &= pending - 1;
                }
        }
    }
    if (lane != 0)
        return;

    for (unsigned int i = 0; i < removal_count; ++i)
    {
        const auto slot = removals[i];
        resident_disconnect(view, slot);
        if (view.attacks)
            for (unsigned int i = 0; i < control.count; ++i)
                if (view.attacks[i].target == slot)
                    view.attacks[i].target = gpu_no_contact;
        resident_remove_from_bin(view, slot);
        const auto tail = --control.count;
        if (slot != tail)
        {
            const auto tail_removal = view.cells[tail].removal;
            if (tail_removal != gpu_no_contact)
                removals[tail_removal] = slot;
            resident_relocate_edges(view, tail, slot);
            if (view.custom_width)
            {
                auto* values = resident_custom(view, slot);
                const auto* tail_values = resident_custom(view, tail);
                for (unsigned int i = 0; i < view.custom_width; ++i)
                    values[i] = tail_values[i];
            }
            view.cells[slot] = view.cells[tail];
            if (view.geometry_type)
                view.geometry_type[slot] = view.geometry_type[tail];
            if (view.nuclei)
                view.nuclei[slot] = view.nuclei[tail];
            if (view.migration_speed)
                view.migration_speed[slot] = view.migration_speed[tail];
            if (view.pressure)
                view.pressure[slot] = view.pressure[tail];
            if (view.orientation)
                view.orientation[slot] = view.orientation[tail];
            if (view.bias_direction)
                view.bias_direction[slot] = view.bias_direction[tail];
            if (view.cytoplasmic_target)
                view.cytoplasmic_target[slot] = view.cytoplasmic_target[tail];
            resident_copy_rates(view, tail, slot);
            view.locations[slot] = view.locations[tail];
            if (view.members)
            {
                const auto member = view.members[tail];
                view.members[slot] = member;
                resident_replace_bin_slot(view, slot, member);
            }
        }
    }
}

struct resident_contact_geometry
{
    gpu_cell_location* locations;
    mechanics_membership_link* members;
    unsigned int* heads;
    unsigned int* population;
    unsigned int* ids;
    unsigned int voxels;
};

static __global__ void resident_pack_mechanics(resident_view view, resident_pair_cell* pairs, double* voxel_reach,
                                               float* compact_voxel_reach, gpu_motion_grid grid,
                                               resident_contact_geometry contacts,
                                               unsigned int* keys, unsigned int* slots)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    const auto active = view.control->count;
    const auto voxel = row >= active ? -1 :
        (view.members ? view.members[row].voxel : view.locations[row].mechanics_voxel);
    if (keys && row < view.capacity)
    {
        keys[row] = voxel < 0 ? contacts.voxels : static_cast<unsigned int>(voxel);
        slots[row] = row;
    }
    if (contacts.population)
    {
        if (row == 0)
            *contacts.population = active;
        if (contacts.heads)
            for (auto voxel = row; voxel < contacts.voxels; voxel += gridDim.x * blockDim.x)
                contacts.heads[voxel] = view.heads[voxel];
        if (row < active)
        {
            contacts.ids[row] = view.cells[row].id;
            if (contacts.locations)
                contacts.locations[row] = view.locations[row];
            if (contacts.members)
                contacts.members[row] = view.members[row];
        }
    }
    if (row >= active)
        return;
    const auto& cell = view.cells[row];
    const auto& type = view.types[cell.type];
    const auto radius = cell.radius;
    const auto reach = radius * type.relative_reach;
    const auto extent = fmax(radius, reach);
    if (voxel >= 0 && extent > 0.0)
    {
        if (compact_voxel_reach)
        {
            const auto row = static_cast<unsigned int>(voxel);
            const auto x = row % grid.extent[0];
            const auto yz = row / grid.extent[0];
            const auto y = yz % grid.extent[1];
            const auto z = yz / grid.extent[1];
            const auto tiles_x = (grid.extent[0] + 1) / 2;
            const auto tiles_y = (grid.extent[1] + 1) / 2;
            const auto tile = ((z / 2) * tiles_y + y / 2) * tiles_x + x / 2;
            atomicMax(reinterpret_cast<unsigned int*>(compact_voxel_reach + tile),
                __float_as_uint(__double2float_ru(extent)));
        }
        else
            atomicMax(reinterpret_cast<unsigned long long*>(voxel_reach + voxel),
                static_cast<unsigned long long>(__double_as_longlong(extent)));
    }
    if (pairs)
        pairs[row] = {radius, static_cast<int>(cell.type), cell.movable && !cell.outside, type.wall};
}

static __global__ void resident_mark_bin_offsets(const unsigned int* keys, unsigned int count,
                                                       unsigned int voxels, unsigned int* offsets)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const auto key = keys[row];
    if (row == 0 || keys[row - 1] != key)
        offsets[key] = row;
    if (row == count - 1 && key != voxels)
        offsets[voxels] = count;
}

struct resident_min_offset
{
    __host__ __device__ unsigned int operator()(unsigned int a, unsigned int b) const
    {
        return a < b ? a : b;
    }
};

static __global__ void resident_pack_diffusion_keys(resident_view view, unsigned int voxels,
    unsigned int* keys, unsigned int* slots)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= view.capacity)
        return;
    const auto voxel = row < view.control->count ? resident_secretion_voxel(view, row) : -1;
    keys[row] = voxel < 0 ? voxels : static_cast<unsigned int>(voxel);
    slots[row] = row;
}

static void resident_prepare_index(gpu_resident_cells& p, resident_bin_index& index,
    std::array<device_buffer<unsigned int>, 2>& row_buffers, unsigned int voxels)
{
    const auto slots = p.view.capacity;
    const auto offset_count = static_cast<std::size_t>(voxels) + 1;
    index.offsets.reserve(offset_count, false);
    for (std::size_t i = 0; i < row_buffers.size(); ++i)
    {
        row_buffers[i].reserve(slots, false);
        index.slots[i] = row_buffers[i].data;
    }
    for (auto key = voxels; key; key >>= 1)
        ++index.key_bits;
    cub::DoubleBuffer<unsigned int> keys(p.moved_slots, p.bin_keys);
    cub::DoubleBuffer<unsigned int> rows(index.slots[0], index.slots[1]);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, index.sort_bytes, keys, rows, slots, 0, index.key_bits));
    const auto reverse = thrust::make_reverse_iterator(index.offsets.data + offset_count);
    CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr, index.scan_bytes, reverse, reverse,
        resident_min_offset{}, offset_count));
}

static void resident_build_index(gpu_resident_cells& p, resident_bin_index& index,
    unsigned int voxels, unsigned int blocks)
{
    const auto slots = p.view.capacity;
    auto* offsets = index.offsets.data;
    const auto offset_count = static_cast<std::size_t>(voxels) + 1;
    cub::DoubleBuffer<unsigned int> keys(p.moved_slots, p.bin_keys);
    cub::DoubleBuffer<unsigned int> rows(index.slots[0], index.slots[1]);
    // Stable sort preserves dense simulation row order within each voxel.
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(p.select_scratch.data, index.sort_bytes,
        keys, rows, slots, 0, index.key_bits));
    index.sorted_slots = rows.Current();
    CUDA_CHECK(cudaMemsetAsync(offsets, 0xff, offset_count * sizeof(*offsets)));
    resident_mark_bin_offsets<<<blocks, resident_block>>>(keys.Current(), slots, voxels, offsets);
    CUDA_CHECK(cudaGetLastError());
    const auto reverse = thrust::make_reverse_iterator(offsets + offset_count);
    CUDA_CHECK(cub::DeviceScan::InclusiveScan(p.select_scratch.data, index.scan_bytes,
        reverse, reverse, resident_min_offset{}, offset_count));
}

struct resident_moved_voxel
{
    resident_view view;

    __device__ bool operator()(unsigned int row) const
    {
        return row < view.control->count && view.members[row].voxel != view.locations[row].mechanics_voxel;
    }
};

static __global__ void resident_commit_moved_bins(resident_view view, const unsigned int* rows, const unsigned int* count)
{
    for (unsigned int i = 0; i < *count; ++i)
        resident_commit_bin(view, rows[i]);
}

struct resident_contact_event
{
    resident_view view;
    const resident_cell_state& actor;
    double dt;
    std::uint64_t epoch;
    gpu_interaction_result& event;
    bool& blocked;

    __host__ __device__ void operator()(unsigned int target_slot, unsigned int draw)
    {
        const auto& target = view.cells[target_slot];
        if (target.phenotype.total < 1e-15)
            blocked = true;
        if (blocked || actor.death >= 0)
            return;
        const auto& rates = view.interaction_rates[actor.type * view.types_count + target.type];
        const auto phagocytosis = target.death < 0 ? rates.phagocytosis :
            view.types[actor.type].dead_phagocytosis[target.death];
        if (event.ingest == gpu_no_contact &&
            cell_random(view.seed, epoch, actor.id, 4, draw) < phagocytosis * dt)
            event.ingest = target_slot;
        if (target.death < 0 && view.attacks && event.attack == gpu_no_contact)
        {
            const auto immunogenicity = view.interaction_rates[target.type * view.types_count + actor.type].immunogenicity;
            if (cell_random(view.seed, epoch, actor.id, 5, draw) < rates.attack * immunogenicity * dt)
                event.attack = target_slot;
        }
        if (target.death < 0 && event.fuse == gpu_no_contact &&
            cell_random(view.seed, epoch, actor.id, 6, draw) < rates.fusion * dt)
            event.fuse = target_slot;
    }
};

static __device__ bool resident_absorb(resident_view view, unsigned int source, unsigned int target, bool fuse)
{
    if (target == gpu_no_contact)
        return false;
    auto& absorbed = view.cells[target];
    auto& absorber = view.cells[source];
    auto& volume = absorber.phenotype;
    auto& other = absorbed.phenotype;
    if (other.total < 1e-15)
        return false;
    const auto total = volume.total + other.total;
    if (fuse)
    {
        auto& point = view.locations[source].position;
        const auto& other_point = view.locations[target].position;
        const auto inverse = 1.0 / total;
        for (int axis = 0; axis < 3; ++axis)
        {
            point[axis] *= volume.total;
            point[axis] += other.total * other_point[axis];
            point[axis] *= inverse;
        }
        if (view.nuclei)
            view.nuclei[source] += view.nuclei[target];
        volume.nuclear += other.nuclear;
        volume.nuclear_solid += other.nuclear_solid;
        volume.cytoplasmic_solid += other.cytoplasmic_solid;
        volume.target_nuclear += other.target_nuclear;
        if (view.cytoplasmic_target)
            view.cytoplasmic_target[source] += view.cytoplasmic_target[target];
    }
    else
    {
        volume.cytoplasmic_solid += other.cytoplasmic_solid;
        volume.cytoplasmic_solid += other.nuclear_solid;
    }
    volume.fluid += other.fluid;
    volume.total = total;
    absorber.radius = pow(total / 4.188790204786391, 0.333333333333333333333);
    if (!fuse && view.custom_width)
    {
        auto* totals = resident_custom(view, source);
        const auto* absorbed_values = resident_custom(view, target);
        for (unsigned int i = 0; i < view.custom_width; ++i)
            if (view.conserved_custom[i])
                totals[i] += absorbed_values[i];
    }
    resident_disconnect(view, target);
    absorbed.active = false;
    absorbed.movable = false;
    other.total = 0.0;
    return true;
}

static __device__ void resident_combine(resident_view view, unsigned int source, unsigned int target, bool fuse,
                                        unsigned int* removals)
{
    if (!resident_absorb(view, source, target, fuse))
        return;
    auto& next_removal = view.control->interaction_removals;
    view.cells[target].removal = next_removal;
    removals[next_removal++] = target;
    view.control->population_events = 1;
}

static __global__ void resident_apply_interactions(resident_view view, const std::uint64_t* order,
    const unsigned long long* claims, const gpu_interaction_result* events, double dt, std::uint64_t epoch,
    unsigned int* removals)
{
    view.control->interaction_removals = 0;
    for (unsigned int i = 0; i < view.control->count && order[i] != ~std::uint64_t{0}; ++i)
    {
        const auto slot = static_cast<unsigned int>(order[i]);
        const auto& cell = view.cells[slot];
        if (cell.death >= 0 || cell.phenotype.total < 1e-15)
            continue;
        auto event = events[slot];
        filter_interaction_claims(event, cell.id, claims);
        resident_combine(view, slot, event.ingest, false, removals);
        if (view.attacks && event.attack != gpu_no_contact && view.attacks[slot].target == gpu_no_contact)
        {
            const auto& target = view.cells[event.attack];
            if (target.death < 0 && target.phenotype.total >= 1e-15)
            {
                resident_attach(view, slot, event.attack);
                view.attacks[slot].target = event.attack;
            }
        }
        resident_combine(view, slot, event.fuse, true, removals);
        if (!view.attacks || view.attacks[slot].target == gpu_no_contact)
            continue;
        auto& attack = view.attacks[slot];
        auto& target = view.cells[attack.target];
        const auto& type = view.types[cell.type];
        const bool target_live = target.death < 0 && target.phenotype.total >= 1e-15;
        if (target_live)
        {
            const auto damage = type.attack_damage * dt;
            target.phenotype.damage += damage;
            view.attacks[attack.target].time += dt;
            attack.delivered += damage;
        }
        if (!target_live || cell_random(view.seed, epoch, cell.id, 7, 0) < dt / (1e-15 + type.attack_duration))
        {
            resident_detach(view, slot, attack.target);
            attack.target = gpu_no_contact;
        }
    }
}

static __global__ void resident_apply_independent_interactions(resident_view view, const std::uint64_t* order,
    const unsigned long long* claims, const gpu_interaction_result* events, std::uint64_t* targets)
{
    const auto rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= view.capacity)
        return;
    targets[rank] = ~std::uint64_t{0};
    if (rank >= view.control->count || order[rank] == ~std::uint64_t{0} || view.control->exhausted)
        return;

    const auto slot = static_cast<unsigned int>(order[rank]);
    const auto& cell = view.cells[slot];
    if (cell.death >= 0 || cell.phenotype.total < 1e-15)
        return;
    auto event = events[slot];
    filter_interaction_claims(event, cell.id, claims);
    const auto ingest = resident_absorb(view, slot, event.ingest, false) ? event.ingest : gpu_no_contact;
    const auto fuse = resident_absorb(view, slot, event.fuse, true) ? event.fuse : gpu_no_contact;
    targets[rank] = (static_cast<std::uint64_t>(fuse) << 32) | ingest;
}

struct resident_interaction_target
{
    const std::uint64_t* targets;

    __host__ __device__ unsigned int operator()(unsigned int index) const
    {
        return static_cast<unsigned int>(targets[index / 2] >> (index % 2 * 32));
    }
};

struct resident_has_target
{
    __host__ __device__ bool operator()(unsigned int target) const { return target != gpu_no_contact; }
};

static cudaError_t select_interaction_removals(gpu_resident_cells& population, void* scratch)
{
    const auto targets = thrust::make_transform_iterator(thrust::make_counting_iterator(0u),
        resident_interaction_target{population.interaction_keys.data});
    return cub::DeviceSelect::If(scratch, population.interaction_select_bytes, targets,
        population.moved_slots, population.moved_count.data,
        static_cast<std::size_t>(population.view.capacity) * 2, resident_has_target{});
}

static __global__ void resident_load_cells(resident_view view, const resident_seed* input,
    unsigned int offset, unsigned int count, gpu_motion_grid mechanics_grid, bool reindex)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const auto slot = offset + row;
    view.cells[slot] = input[row].state;
    if (view.geometry_type)
        view.geometry_type[slot] = input[row].geometry_type;
    if (view.nuclei)
        view.nuclei[slot] = input[row].nuclei;
    if (view.migration_speed)
        view.migration_speed[slot] = input[row].speed;
    if (view.pressure)
        view.pressure[slot] = input[row].pressure;
    if (view.orientation)
        view.orientation[slot] = input[row].orientation;
    if (view.bias_direction)
        view.bias_direction[slot] = input[row].bias_direction;
    if (view.cytoplasmic_target)
        view.cytoplasmic_target[slot] = input[row].cytoplasmic_target;
    resident_store_rates(view, slot, input[row].secretion, input[row].death_rates);
    if (reindex)
    {
        auto& location = view.locations[slot];
        location.mechanics_voxel = motion_voxel(mechanics_grid, location.position);
    }
}

static __global__ void resident_read_cells(resident_view view, resident_cell* output,
                                           unsigned int offset, unsigned int count)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const auto slot = offset + row;
    auto& cell = output[row];
    const auto& state = view.cells[slot];
    static_cast<resident_cell_attributes&>(cell) = state;
    cell.phenotype = resident_phenotype_input(view, state.phenotype);
    cell.pressure = view.pressure ? view.pressure[slot] : 0.0;
    cell.geometry_type = view.geometry_type ? view.geometry_type[slot] : state.type;
    cell.nuclei = view.nuclei ? view.nuclei[slot] : 1;
    cell.speed = view.migration_speed ? view.migration_speed[slot] : view.types[state.type].motility.speed;
    cell.cytoplasmic_target = view.cytoplasmic_target ? view.cytoplasmic_target[slot] : 0.0;
    for (int axis = 0; axis < 3; ++axis)
    {
        cell.orientation[axis] = view.orientation ? view.orientation[slot].axes[axis] : 0.0;
        cell.bias_direction[axis] = view.bias_direction ? view.bias_direction[slot].axes[axis] : 0.0;
    }
    for (unsigned int s = 0; s < resident_max_substrates; ++s)
        cell.secretion[s] = s < view.substrates_count ? resident_secretion_rate(view, slot, s) : 0.0;
    for (unsigned int d = 0; d < resident_death_models; ++d)
        cell.death_rates[d] = resident_death_rate(view, slot, d);
}

static __device__ resident_pair_cell resident_force_input(const resident_view& view, unsigned int slot)
{
    const auto& cell = view.cells[slot];
    return {cell.radius, static_cast<int>(cell.type),
            cell.movable && !cell.outside, view.types[cell.type].wall};
}

static __global__ void resident_pack_sorted_geometry(resident_view view, const unsigned int* rows,
    resident_pair_cell* pairs, spatial_xyz* positions)
{
    const auto rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= view.control->count)
        return;
    const auto row = rows[rank];
    const auto& xyz = view.locations[row].position;
    positions[rank] = {{xyz[0], xyz[1], xyz[2]}};
    pairs[rank] = resident_force_input(view, row);
}

static __device__ void resident_integrate_motion(resident_view view, unsigned int row,
    const double* force, gpu_motion_step motion, bool springs)
{
    auto& cell = view.cells[row];
    if (cell.outside || !cell.movable)
        return;
    auto& location = view.locations[row];
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto velocity = springs ? force[axis] : force[axis] + cell.motility[axis];
        location.position[axis] += motion.current_scale * velocity;
        location.position[axis] += motion.previous_scale * cell.previous_velocity[axis];
        cell.previous_velocity[axis] = velocity;
    }
    resident_rebin(location, cell, motion);
}

static constexpr unsigned int resident_slab_width = 16;

static __global__ void resident_read_slab_boundaries(
    fine_pair_view<spatial_xyz> geometry, unsigned int* boundaries)
{
    const auto z = blockIdx.x * blockDim.x + threadIdx.x;
    const auto& grid = geometry.domain;
    if (z > grid.extent[2])
        return;
    const auto plane = grid.extent[0] * grid.extent[1];
    boundaries[z + 1] = geometry.voxel_offsets[z * plane];
    if (z == 0)
    {
        const double halo = ceil(2.0 * *geometry.maximum_extent / grid.spacing[2]) + 1.0;
        boundaries[0] = halo < grid.extent[2] ? static_cast<unsigned int>(halo) : grid.extent[2];
    }
}

static __global__ void resident_stage_slab(resident_view view, const unsigned int* sorted_slots,
    resident_pair_cell* pairs, spatial_xyz* output, const spatial_xyz* previous,
    resident_slab_rows window, unsigned int previous_first)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= window.end - window.first)
        return;
    const auto rank = window.first + row;
    const auto slot = sorted_slots[rank];
    pairs[row] = resident_force_input(view, slot);
    // Earlier slabs may already have moved. Carry their pre-move positions forward.
    if (rank < window.center)
        output[row] = previous[rank - previous_first];
    else
    {
        const auto& xyz = view.locations[slot].position;
        output[row] = {{xyz[0], xyz[1], xyz[2]}};
    }
}

template<bool implicit_bins, class Position, class Reach>
static __global__ void resident_mechanics(resident_view view, pair_geometry<resident_pair_cell, Position, Reach> pairs,
                                          resident_velocity* velocities, unsigned int* contact_counts,
                                          const double* density, unsigned int nx, unsigned int ny, unsigned int nz,
                                          unsigned int voxels, gpu_gradient_spacing spacing,
                                          double dt, std::uint64_t epoch,
                                          gpu_interaction_result* events, unsigned long long* claims,
                                          std::uint64_t* order, gpu_motion_step motion,
                                          resident_slab_rows slab = {})
{
    auto rank = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr bool spatial_geometry = std::is_same_v<Position, spatial_xyz>;
    if constexpr (spatial_geometry)
        if (slab.center_end)
        {
            const auto slab_size = slab.center_end - slab.center;
            if (rank >= slab_size)
                return;
            rank += slab.center;
            pairs.geometry_base = slab.first;
        }
    if (rank >= view.capacity)
        return;
    const auto row = spatial_geometry ? pairs.voxel_cells[rank] : rank;
    if (!implicit_bins && order && row < view.capacity)
        order[row] = ~std::uint64_t{0};
    if (row >= view.control->count || view.control->exhausted)
        return;
    const auto geometry_row = spatial_geometry ? rank : row;
    if (!pairs.cells[geometry_row - pairs.geometry_base].evaluate)
    {
        if constexpr (!spatial_geometry)
            velocities[row] = {};
        if (contact_counts)
            contact_counts[row] = 0;
        const auto& cell = view.cells[row];
        if (!implicit_bins && view.attacks && !cell.outside && cell.death < 0 && view.attacks[row].target != gpu_no_contact)
        {
            events[row] = {gpu_no_contact, gpu_no_contact, view.attacks[row].target, false};
            order[row] = (static_cast<std::uint64_t>(cell.id) << 32) | row;
        }
        return;
    }
    auto& cell = view.cells[row];
    const auto& type = view.types[cell.type];
    const auto voxel = view.locations[row].diffusion_voxel;
    if (type.motile && cell.death < 0 && voxel >= 0)
    {
        auto input = type.motility;
        input.voxel = static_cast<unsigned int>(voxel);
        if (view.migration_speed)
            input.speed = view.migration_speed[row];
        input.draw.cell_id = cell.id;
        if (input.mode == gpu_motility_bias::none && view.bias_direction)
            for (int axis = 0; axis < 3; ++axis)
                input.bias_direction[axis] = view.bias_direction[row].axes[axis];
        gpu_motility_output motility;
        compute_motility(density, nx, ny, nz, voxels, spacing, input, view.chemotaxis, motility,
                         {epoch, view.seed, dt, true});
        if (motility.redrawn)
            for (int axis = 0; axis < 3; ++axis)
            {
                if (view.bias_direction)
                    view.bias_direction[row].axes[axis] = motility.bias_direction[axis];
                cell.motility[axis] = motility.velocity[axis];
            }
    }
    gpu_pair_result result{};
    if (!implicit_bins && events && cell.death < 0)
    {
        events[row] = {gpu_no_contact, gpu_no_contact, view.attacks ? view.attacks[row].target : gpu_no_contact, false};
        bool blocked = false;
        resident_contact_event contact{view, cell, dt, epoch, events[row], blocked};
        visit_pairs<false, implicit_bins>(pairs, geometry_row, result, nullptr, contact);
        if (contact.event.ingest != gpu_no_contact)
            atomicMin(claims + contact.event.ingest, claim_key(cell.id, false));
        if (contact.event.fuse != gpu_no_contact)
            atomicMin(claims + contact.event.fuse, claim_key(cell.id, true));
        if (contact.event.ingest != gpu_no_contact || contact.event.fuse != gpu_no_contact ||
            contact.event.attack != gpu_no_contact)
            order[row] = (static_cast<std::uint64_t>(cell.id) << 32) | row;
    }
    else
        visit_pairs<false, implicit_bins>(pairs, geometry_row, result, nullptr);
    if (view.pressure)
        view.pressure[row] = result.pressure;
    if constexpr (spatial_geometry)
        resident_integrate_motion(view, row, result.velocity, motion, false);
    else
        velocities[row] = {{result.velocity[0], result.velocity[1], result.velocity[2]}};
    if (contact_counts)
        contact_counts[row] = result.contacts;
}

static __global__ void resident_propose_detachment(resident_view view, unsigned int* candidates,
                                                    double dt, std::uint64_t epoch)
{
    const auto slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= view.control->count)
        return;
    const auto& cell = view.cells[slot];
    const auto probability = view.types[cell.type].detach_rate * dt;
    const auto* edges = resident_springs(view, slot);
    auto* targets = candidates + static_cast<std::size_t>(slot) * view.spring_degree;
    unsigned int count = 0;
    for (unsigned int edge = 0; !cell.outside && edge < view.spring_counts[slot]; ++edge)
        if (cell_random(view.seed, epoch, cell.id, 9, edge) <= probability)
            targets[count++] = edges[edge];
    if (count < view.spring_degree)
        targets[count] = gpu_no_contact;
}

struct resident_spring_contact
{
    resident_view view;
    resident_pair_view pairs;
    unsigned int slot;
    double dt;
    std::uint64_t epoch;

    __host__ __device__ void operator()(unsigned int other, unsigned int draw) const
    {
        const auto& actor = view.cells[slot];
        const auto& type = view.types[actor.type];
        const auto& target = view.cells[other];
        if (view.spring_counts[slot] < type.attachment_limit &&
            view.spring_counts[other] < view.types[target.type].attachment_limit &&
            cell_random(view.seed, epoch, actor.id, 10, draw) <=
                type.attach_rate * dt * pair_affinity(pairs, slot, target.type))
            resident_attach(view, slot, other);
    }
};

static __global__ void resident_commit_springs(resident_view view, resident_pair_view pairs,
                                              const unsigned int* detach,
                                              double dt, std::uint64_t epoch)
{
    for (unsigned int slot = 0; slot < view.control->count; ++slot)
    {
        const auto* candidates = detach + static_cast<std::size_t>(slot) * view.spring_degree;
        for (unsigned int i = 0; i < view.spring_degree && candidates[i] != gpu_no_contact; ++i)
            resident_detach(view, slot, candidates[i]);
    }
    for (unsigned int slot = 0; slot < view.control->count; ++slot)
    {
        const auto& type = view.types[view.cells[slot].type];
        if (type.attach_rate > 0.0 && view.spring_counts[slot] < type.attachment_limit)
        {
            gpu_pair_result result{};
            visit_pairs<true>(pairs, slot, result, nullptr, resident_spring_contact{view, pairs, slot, dt, epoch});
        }
    }
}

static __global__ void resident_spring_forces(resident_view view, resident_pair_view pairs, resident_velocity* velocities)
{
    const auto slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= view.control->count || !pairs.cells[slot].evaluate)
        return;
    auto& velocity = velocities[slot].axes;
    const auto type = view.cells[slot].type;
    const auto elasticity = view.types[type].elasticity;
    for (int axis = 0; axis < 3; ++axis)
        velocity[axis] += view.cells[slot].motility[axis];
    const auto* targets = resident_springs(view, slot);
    for (unsigned int i = 0; i < view.spring_counts[slot]; ++i)
    {
        const auto other = targets[i];
        const auto other_type = view.cells[other].type;
        const auto own = elasticity * pair_affinity(pairs, slot, other_type);
        const auto their = view.types[other_type].elasticity * pair_affinity(pairs, other, type);
        const auto strength = sqrt(own * their);
        for (int axis = 0; axis < 3; ++axis)
            velocity[axis] += strength * (view.locations[other].position[axis] - view.locations[slot].position[axis]);
    }
}

static __global__ void resident_move(resident_view view, const resident_velocity* velocities,
                                     gpu_motion_step motion, bool springs)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < view.control->count && !view.control->exhausted)
        resident_integrate_motion(view, row, velocities[row].axes, motion, springs);
}

static bool independent_interaction_types(const resident_population& initial)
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

static __global__ void resident_generate_cells(resident_view view, gpu_motion_step grids,
    const resident_seed* seeds, unsigned int per_type)
{
    const auto slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= view.control->count)
        return;
    const auto type = slot / per_type;
    auto& cell = view.cells[slot];
    cell = seeds[type].state;
    if (view.geometry_type)
        view.geometry_type[slot] = seeds[type].geometry_type;
    if (view.nuclei)
        view.nuclei[slot] = seeds[type].nuclei;
    if (view.migration_speed)
        view.migration_speed[slot] = seeds[type].speed;
    if (view.pressure)
        view.pressure[slot] = seeds[type].pressure;
    if (view.bias_direction)
        view.bias_direction[slot] = seeds[type].bias_direction;
    if (view.cytoplasmic_target)
        view.cytoplasmic_target[slot] = seeds[type].cytoplasmic_target;
    resident_store_rates(view, slot, seeds[type].secretion, seeds[type].death_rates);
    cell.id = slot;
    auto& location = view.locations[slot];
    const auto& bounds = grids.diffusion_grid;
    for (unsigned int axis = 0; axis < 3; ++axis)
        location.position[axis] = bounds.minimum[axis] + (bounds.maximum[axis] - bounds.minimum[axis]) *
            cell_random(view.seed, 0, slot, 15, axis);
    if (view.orientation)
        random_unit_direction(cell_random(view.seed, 0, slot, 15, 3),
                              cell_random(view.seed, 0, slot, 15, 4), false, view.orientation[slot].axes);
    resident_rebin(location, cell, grids);

    if (view.members)
    {
        const auto mechanics = location.mechanics_voxel;
        view.members[slot] = {gpu_no_contact, gpu_no_contact, mechanics};
        if (mechanics >= 0)
            view.members[slot].next = atomicExch(view.heads + mechanics, slot);
    }

    if (view.attacks)
        view.attacks[slot] = {0.0, 0.0, gpu_no_contact};
    if (view.custom_width)
    {
        const auto* defaults = view.custom_defaults + static_cast<std::size_t>(type) * view.custom_width;
        auto* custom = resident_custom(view, slot);
        for (unsigned int i = 0; i < view.custom_width; ++i)
            custom[i] = defaults[i];
    }
}

// Merge each voxel's unordered list in place. Row order controls the accumulation
// of forces and secretion, so atomic insertion order cannot leak into the timestep.
static __global__ void resident_order_initial_bins(unsigned int voxels, unsigned int* heads,
    unsigned int* tails, mechanics_membership_link* members)
{
    const auto voxel = blockIdx.x * blockDim.x + threadIdx.x;
    if (voxel >= voxels || heads[voxel] == gpu_no_contact)
        return;
    auto head = heads[voxel];
    unsigned int tail = gpu_no_contact;
    for (unsigned int width = 1;; width *= 2)
    {
        auto left = head;
        head = gpu_no_contact;
        tail = gpu_no_contact;
        unsigned int merges = 0;
        while (left != gpu_no_contact)
        {
            ++merges;
            auto right = left;
            unsigned int left_count = 0;
            while (left_count < width && right != gpu_no_contact)
            {
                right = members[right].next;
                ++left_count;
            }
            auto right_count = width;
            while (left_count || (right_count && right != gpu_no_contact))
            {
                unsigned int slot;
                if (left_count && (!right_count || right == gpu_no_contact || left < right))
                {
                    slot = left;
                    left = members[left].next;
                    --left_count;
                }
                else
                {
                    slot = right;
                    right = members[right].next;
                    --right_count;
                }
                if (tail == gpu_no_contact)
                    head = slot;
                else
                    members[tail].next = slot;
                members[slot].previous = tail;
                tail = slot;
            }
            left = right;
        }
        members[tail].next = gpu_no_contact;
        if (merges == 1)
            break;
    }
    heads[voxel] = head;
    if (tails)
        tails[voxel] = tail;
}

static resident_rates prepare_resident_rates(gpu_resident_cells& p, const resident_population& initial)
{
    std::array<bool, resident_rate_count> mutable_rates{};
    const auto substrates = p.field->p.ns;
    // An asymmetric division can reset secretion rates on an inherited death state.
    if (initial.asymmetric_enabled)
        std::fill_n(mutable_rates.begin(), substrates, true);
    for (const auto& rule : initial.rules)
    {
        if (rule.target == resident_behavior::secretion)
            mutable_rates[rule.index] = true;
        if (rule.target == resident_behavior::death_rate)
            mutable_rates[resident_max_substrates + rule.index] = true;
    }
    const auto check_seed = [&](const resident_cell& cell) {
        const auto& type = initial.types[cell.type];
        for (unsigned int s = 0; s < substrates; ++s)
            mutable_rates[s] |= cell.secretion[s] != type.secretion[s];
        for (unsigned int d = 0; d < resident_death_models; ++d)
            mutable_rates[resident_max_substrates + d] |= cell.death_rates[d] != type.death_rates[d];
    };
    std::for_each(initial.cells.begin(), initial.cells.end(), check_seed);
    std::for_each(initial.seed_types.begin(), initial.seed_types.end(), check_seed);

    resident_rates result;
    for (unsigned int i = 0; i < resident_rate_count; ++i)
        result.columns[i] = mutable_rates[i] ? static_cast<int>(result.width++) : -1;
    p.rate_values.reserve(static_cast<std::size_t>(p.view.capacity) * result.width, false);
    result.values = p.rate_values.data;
    return result;
}

static constexpr unsigned int resident_transfer_rows = 65536;

static __device__ unsigned int stencil_axis_prefix(unsigned int coordinate)
{
    return coordinate == 0 ? 0 : 3 * coordinate - 1;
}

static __global__ void resident_build_stencil(gpu_motion_grid grid, unsigned int voxels,
    gpu_pair_voxel_center* centers, unsigned int* offsets, unsigned int* neighbors, unsigned int neighbor_count)
{
    const auto voxel = blockIdx.x * blockDim.x + threadIdx.x;
    if (voxel >= voxels)
        return;
    const auto nx = grid.extent[0], ny = grid.extent[1];
    const auto x = voxel % nx, y = voxel / nx % ny, z = voxel / nx / ny;
    const unsigned int coordinate[]{x, y, z};
    unsigned int lower[3], upper[3];
    for (unsigned int axis = 0; axis < 3; ++axis)
    {
        lower[axis] = coordinate[axis] == 0 ? 0 : coordinate[axis] - 1;
        upper[axis] = min(coordinate[axis] + 1, grid.extent[axis] - 1);
        centers[voxel].center[axis] = __dadd_rn(grid.minimum[axis],
            __dmul_rn(coordinate[axis] + 0.5, grid.spacing[axis]));
    }

    // The count over earlier voxels factors into the three axis stencils.
    const auto x_count = 3 * nx - 2, y_count = 3 * ny - 2;
    const auto y_width = upper[1] - lower[1] + 1, z_width = upper[2] - lower[2] + 1;
    auto out = stencil_axis_prefix(z) * y_count * x_count +
        z_width * (stencil_axis_prefix(y) * x_count + y_width * stencil_axis_prefix(x));
    offsets[voxel] = out;
    neighbors[out++] = voxel;
    for (auto i = lower[0]; i <= upper[0]; ++i)
        for (auto j = lower[1]; j <= upper[1]; ++j)
            for (auto k = lower[2]; k <= upper[2]; ++k)
                if (i != x || j != y || k != z)
                    neighbors[out++] = (k * ny + j) * nx + i;
    if (voxel == 0)
        offsets[voxels] = neighbor_count;
}

static unsigned int resident_grid_size(const gpu_motion_grid& grid, bool stencil)
{
    unsigned int result = 1;
    for (const auto extent : grid.extent)
    {
        if (!extent)
            throw std::invalid_argument("Resident mechanics grid requires nonzero extents");
        const auto width = stencil ? 3ULL * extent - 2 : extent;
        if (width > std::numeric_limits<unsigned int>::max() / result)
            throw std::length_error("Resident mechanics grid exceeds the CUDA voxel index range");
        result *= static_cast<unsigned int>(width);
    }
    return result;
}

static bool resident_configure_mechanics_bins(gpu_motion_grid& grid, bool linked)
{
    const auto* setting = std::getenv("PHYSICELL_GPU_MECHANICS_BIN_WIDTH");
    const std::string_view width = setting ? setting : "10";
    if (width != "10" && width != "15" && width != "30")
        throw std::invalid_argument("PHYSICELL_GPU_MECHANICS_BIN_WIDTH must be 10, 15, or 30");
    if (linked || width == "30")
        return false;
    const double spacing = width == "10" ? 10.0 : 15.0;
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto extent = std::ceil(1e-16 + (grid.maximum[axis] - grid.minimum[axis]) / spacing);
        if (!(extent >= 1.0 && extent <= std::numeric_limits<int>::max()))
            throw std::length_error("Resident mechanics grid exceeds the CUDA voxel index range");
        grid.extent[axis] = static_cast<unsigned int>(extent);
        grid.spacing[axis] = spacing;
    }
    if (resident_grid_size(grid, false) > static_cast<unsigned int>(std::numeric_limits<int>::max()))
        throw std::length_error("Resident mechanics grid exceeds the CUDA voxel index range");
    return true;
}

template<class Profile>
struct resident_profile_table
{
    using key_type = std::array<std::uint64_t, sizeof(Profile) / sizeof(std::uint64_t)>;
    struct key_hash
    {
        std::size_t operator()(const key_type& key) const noexcept
        {
            std::uint64_t hash = 0;
            for (const auto bits : key)
                hash = mix_random_bits(hash ^ bits);
            return static_cast<std::size_t>(hash);
        }
    };
    std::unordered_map<key_type, unsigned int, key_hash> indices;
    std::vector<Profile> values;

    static key_type key(const Profile& profile)
    {
        static_assert(sizeof(key_type) == sizeof(Profile));
        key_type bits{};
        std::memcpy(bits.data(), &profile, sizeof(profile));
        return bits;
    }

    unsigned int intern(const Profile& profile)
    {
        const auto [entry, inserted] = indices.try_emplace(key(profile), values.size());
        if (inserted)
            values.push_back(profile);
        return entry->second;
    }
};

static resident_volume_profile volume_profile(const gpu_phenotype_input& input)
{
    return {input.fluid_rate, input.nuclear_rate, input.cytoplasmic_rate, input.calcification_rate};
}

struct resident_profile_tables
{
    resident_profile_table<resident_volume_profile> volume;
    resident_profile_table<resident_integrity_profile> integrity;

    resident_seed pack(const resident_cell& cell)
    {
        resident_seed result{};
        static_cast<resident_cell_attributes&>(result.state) = cell;
        const auto& p = cell.phenotype;
        result.state.phenotype = {p.total, p.nuclear, p.fluid, p.nuclear_solid, p.cytoplasmic_solid,
            p.calcified, p.target_fluid, p.target_nuclear, p.target_ratio, p.damage,
            volume.intern(volume_profile(p)), integrity.intern({p.damage_rate, p.repair_rate})};
        result.pressure = cell.pressure;
        result.geometry_type = cell.geometry_type;
        result.nuclei = cell.nuclei;
        result.speed = cell.speed;
        result.cytoplasmic_target = cell.cytoplasmic_target;
        std::copy_n(cell.orientation, 3, result.orientation.axes);
        std::copy_n(cell.bias_direction, 3, result.bias_direction.axes);
        std::copy_n(cell.secretion, resident_max_substrates, result.secretion);
        std::copy_n(cell.death_rates, resident_death_models, result.death_rates);
        return result;
    }
};

static std::string_view resident_mechanics_work(std::string_view configured)
{
    const auto* setting = std::getenv("PHYSICELL_GPU_MECHANICS_WORK");
    const std::string_view mode = setting ? setting : configured;
    if (mode != "dense" && mode != "spatial" && mode != "slab")
        throw std::invalid_argument(std::string(setting ? "PHYSICELL_GPU_MECHANICS_WORK" :
            "options.gpu_mechanics_work") + " must be dense, spatial, or slab");
    return mode;
}

static void resident_bind_shared_spatial_scratch(gpu_resident_cells& population)
{
    auto* bytes = population.spatial_scratch.data;
    population.sorted_positions = reinterpret_cast<spatial_xyz*>(bytes);
    population.moved_slots = reinterpret_cast<unsigned int*>(bytes);
    population.bin_keys = reinterpret_cast<unsigned int*>(bytes +
        static_cast<std::size_t>(population.view.capacity) * sizeof(unsigned int));
}

gpu_resident_cells* gpu_resident_cells_start(gpu_field* field, const resident_population& initial,
                                              unsigned int capacity)
{
    const bool generated = initial.generated_per_type != 0;
    const auto count = static_cast<unsigned int>(generated ?
        initial.seed_types.size() * initial.generated_per_type : initial.cells.size());
    auto p = std::make_unique<gpu_resident_cells>();
    p->field = field;
    p->motion = initial.motion;
    p->spacing = initial.spacing;
    p->voxel_volume = initial.voxel_volume;
    p->types_count = static_cast<unsigned int>(initial.types.size());
    p->capture_contacts = initial.capture_contacts;
    p->automated_springs = initial.springs_enabled && (initial.attacks_enabled ||
        std::any_of(initial.types.begin(), initial.types.end(), [](const resident_type& type) {
            return type.attachment_limit != 0 && type.attach_rate > 0.0;
        }));
    const auto spring_degree = (p->automated_springs || initial.attacks_enabled) ? initial.spring_degree : 0u;
    // Contact events and spring limits observe the old bucket traversal order.
    const bool linked_mechanics = initial.interactions_enabled || (initial.springs_enabled && initial.spring_degree);
    p->implicit_mechanics_bins = resident_configure_mechanics_bins(p->motion.mechanics_grid, linked_mechanics);
    const auto work = resident_mechanics_work(initial.mechanics_work);
    p->spatial_work = p->implicit_mechanics_bins && work != "dense";
    p->mechanics_voxels = resident_grid_size(p->motion.mechanics_grid, false);
    if (spring_degree)
    {
        p->spring_counts.reserve(capacity, false);
        CUDA_CHECK(cudaMemset(p->spring_counts.data, 0, capacity * sizeof(unsigned int)));
        const auto edges = static_cast<std::size_t>(capacity) * spring_degree;
        p->spring_targets.reserve(edges, false);
        if (p->automated_springs)
            p->detachments.reserve(edges, false);
    }
    if (initial.attacks_enabled)
    {
        p->attacks.reserve(capacity, false);
        if (!generated)
        {
            const std::vector<resident_attack_state> attacks(count, {0.0, 0.0, gpu_no_contact});
            p->attacks.upload(attacks);
        }
    }
    if (p->capture_contacts)
    {
        p->contact_counts.reserve(capacity, false);
        if (!p->spatial_work)
            p->contact_locations.reserve(capacity, false);
        if (linked_mechanics)
        {
            p->contact_members.reserve(capacity, false);
            p->contact_heads.reserve(p->mechanics_voxels, false);
        }
        p->contact_ids.reserve(capacity, false);
        p->contact_population.reserve(1, false);
    }
    p->cells.reserve(capacity, false);
    const auto speed_override = [&](const resident_cell& cell) {
        const auto& speed = initial.types[cell.type].motility.speed;
        return std::memcmp(&cell.speed, &speed, sizeof(speed)) != 0;
    };
    if (std::any_of(initial.cells.begin(), initial.cells.end(), speed_override) ||
        std::any_of(initial.seed_types.begin(), initial.seed_types.end(), speed_override) ||
        std::any_of(initial.rules.begin(), initial.rules.end(), [](const resident_rule& rule) {
            return rule.target == resident_behavior::migration_speed;
        }))
        p->migration_speed.reserve(capacity, false);
    if (initial.capture_pressure)
        p->pressure.reserve(capacity, false);
    if (initial.capture_cytoplasmic_target)
        p->cytoplasmic_target.reserve(capacity, false);
    const bool division = resident_division_possible(initial);
    if (initial.capture_orientation || division)
        p->orientation.reserve(capacity, false);
    if (initial.capture_cell_metadata || division)
        p->geometry_type.reserve(capacity, false);
    if (initial.capture_cell_metadata)
        p->nuclei.reserve(capacity, false);
    if (initial.capture_bias_direction ||
        std::any_of(initial.types.begin(), initial.types.end(), [](const resident_type& type) {
            return type.motile && type.motility.mode == gpu_motility_bias::none;
        }))
        p->bias_direction.reserve(capacity, false);
    p->locations.reserve(capacity, false);
    p->locations.upload(initial.locations);
    unsigned int next_id = generated ? count : 0;
    for (const auto& cell : initial.cells)
        next_id = std::max(next_id, cell.id + 1);
    p->control.upload({{count, next_id, 0, 0, false}});
    if (linked_mechanics)
        p->members.reserve(capacity, false);
    if (generated)
    {
        if (linked_mechanics)
        {
            p->heads.reserve(p->mechanics_voxels, false);
            p->tails.reserve(p->mechanics_voxels, false);
            CUDA_CHECK(cudaMemset(p->heads.data, 0xff, p->mechanics_voxels * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(p->tails.data, 0xff, p->mechanics_voxels * sizeof(unsigned int)));
        }
    }
    else if (linked_mechanics)
    {
        std::vector<mechanics_membership_link> members(initial.cells.size(), {gpu_no_contact, gpu_no_contact, -1});
        std::vector<unsigned int> heads(p->mechanics_voxels, gpu_no_contact), tails = heads;
        for (unsigned int voxel = 0; voxel < p->mechanics_voxels; ++voxel)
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
        p->heads.upload(heads);
        p->tails.upload(tails);
        p->members.upload(members);
    }
    if (!initial.conserved_custom.empty())
    {
        p->custom_values.reserve(static_cast<std::size_t>(capacity) * initial.conserved_custom.size(), false);
        p->custom_values.upload(initial.custom_values);
    }
    resident_profile_tables profiles;
    auto types = initial.types;
    for (auto& type : types)
    {
        type.integrity_profile = profiles.integrity.intern({type.damage_rate, type.repair_rate});
        for (auto& death : type.deaths)
        {
            death.volume_profile = profiles.volume.intern({
                death.fluid_rate, death.nuclear_rate, death.cytoplasmic_rate, death.calcification_rate});
            death.lysed_volume_profile = profiles.volume.intern({
                death.lysed_fluid_rate, death.nuclear_rate, death.cytoplasmic_rate, death.calcification_rate});
        }
    }
    std::vector<resident_seed> generated_seeds;
    generated_seeds.reserve(initial.seed_types.size());
    for (const auto& cell : initial.seed_types)
        generated_seeds.push_back(profiles.pack(cell));
    p->view = {p->cells.data, p->locations.data, p->heads.data, p->tails.data, p->members.data,
        p->control.data, p->spring_counts.data, p->spring_targets.data, p->attacks.data, spring_degree,
        p->custom_values.data, p->custom_defaults.upload(initial.custom_defaults),
        p->conserved_custom.upload(initial.conserved_custom), static_cast<unsigned int>(initial.conserved_custom.size()),
        p->types.upload(types),
        p->substrates.upload(initial.substrates),
        initial.interactions_enabled ? p->interaction_rates.upload(initial.interaction_rates) : nullptr,
        p->types_count, p->chemotaxis.upload(initial.chemotaxis),
        initial.transformations_enabled ? p->transformations.upload(initial.transformations) : nullptr,
        initial.asymmetric_enabled ? p->asymmetric_probabilities.upload(initial.asymmetric_probabilities) : nullptr,
        p->rules.upload(initial.rules), p->signals.upload(initial.signals), p->phases.upload(initial.phases),
        p->links.upload(initial.links), nullptr, nullptr, p->pressure.data, p->orientation.data, p->bias_direction.data,
        p->cytoplasmic_target.data, p->migration_speed.data,
        p->geometry_type.data, p->nuclei.data, field->p.ns, capacity, initial.seed, {}};
    p->view.rates = prepare_resident_rates(*p, initial);
    if (!generated && count)
    {
        std::vector<resident_seed> packed(std::min(count, resident_transfer_rows));
        device_buffer<resident_seed> staging;
        staging.reserve(packed.size(), false);
        for (unsigned int offset = 0; offset < count; )
        {
            const auto rows = std::min(resident_transfer_rows, count - offset);
            for (unsigned int row = 0; row < rows; ++row)
                packed[row] = profiles.pack(initial.cells[offset + row]);
            CUDA_CHECK(cudaMemcpy(staging.data, packed.data(), rows * sizeof(resident_seed),
                cudaMemcpyHostToDevice));
            resident_load_cells<<<resident_blocks(rows), resident_block>>>(p->view, staging.data, offset, rows,
                p->motion.mechanics_grid, p->implicit_mechanics_bins);
            CUDA_CHECK(cudaGetLastError());
            offset += rows;
        }
    }
    // Imports intern coefficients while packing their rows, before any phenotype updates.
    p->view.volume_profiles = p->volume_profiles.upload(profiles.volume.values);
    p->view.integrity_profiles = p->integrity_profiles.upload(profiles.integrity.values);
    p->affinities.upload(initial.affinities);
    if (p->spatial_work)
    {
        std::vector<type_pair_strength> table(initial.affinities.size());
        bool valid = true;
        for (std::size_t source = 0; source < initial.types.size(); ++source)
            for (std::size_t target = 0; target < initial.types.size(); ++target)
            {
                const auto row = source * initial.types.size() + target;
                const auto opposite = target * initial.types.size() + source;
                const auto& a = initial.types[source];
                const auto& b = initial.types[target];
                const auto repulsion = a.repulsion * b.repulsion;
                const auto adhesion = (a.adhesion * initial.affinities[row]) *
                                      (b.adhesion * initial.affinities[opposite]);
                if (!std::isfinite(repulsion) || !std::isfinite(adhesion) || repulsion < 0 || adhesion < 0)
                    valid = false;
                else
                    table[row] = {std::sqrt(repulsion), std::sqrt(adhesion)};
            }
        if (valid)
            p->type_pair_strengths.upload(table);
    }
    if (p->implicit_mechanics_bins)
    {
        const auto& grid = p->motion.mechanics_grid;
        p->reach_tiles = ((grid.extent[0] + 1) / 2) * ((grid.extent[1] + 1) / 2) * ((grid.extent[2] + 1) / 2);
        p->compact_voxel_reach.reserve(p->reach_tiles, false);
        p->compact_maximum_extent.reserve(1, false);
        CUDA_CHECK(cub::DeviceReduce::Max(nullptr, p->maximum_extent_bytes, p->compact_voxel_reach.data,
            p->compact_maximum_extent.data, p->reach_tiles));
    }
    else
    {
        p->voxel_reach.reserve(p->mechanics_voxels, false);
        if (initial.voxel_reach.empty())
            CUDA_CHECK(cudaMemsetAsync(p->voxel_reach.data, 0, p->mechanics_voxels * sizeof(double)));
        else
            p->voxel_reach.upload(initial.voxel_reach);
        p->maximum_extent.reserve(1, false);
        CUDA_CHECK(cub::DeviceReduce::Max(nullptr, p->maximum_extent_bytes, p->voxel_reach.data,
            p->maximum_extent.data, p->mechanics_voxels));
        const auto stencil_size = resident_grid_size(p->motion.mechanics_grid, true);
        p->centers.reserve(p->mechanics_voxels, false);
        p->neighbor_offsets.reserve(static_cast<std::size_t>(p->mechanics_voxels) + 1, false);
        p->neighbors.reserve(stencil_size, false);
        resident_build_stencil<<<resident_blocks(p->mechanics_voxels), resident_block>>>(p->motion.mechanics_grid,
            p->mechanics_voxels, p->centers.data, p->neighbor_offsets.data, p->neighbors.data, stencil_size);
        CUDA_CHECK(cudaGetLastError());
    }
    p->moved_count.reserve(1, false);
    if (p->spatial_work)
    {
        if (work == "slab" && !p->capture_contacts)
        {
            p->slab_capacity = std::max(64u, capacity / 8 + (capacity % 8 != 0));
            const auto layers = p->motion.mechanics_grid.extent[2];
            p->slab_boundaries.reserve(static_cast<std::size_t>(layers) + 2, false);
            p->host_slab_boundaries.resize(static_cast<std::size_t>(layers) + 2);
        }
        constexpr auto slab_row_bytes = 2 * sizeof(spatial_xyz) + sizeof(resident_pair_cell);
        const auto slots = static_cast<std::size_t>(capacity);
        const auto scratch_bytes = p->slab_capacity ?
            std::max(p->slab_capacity * slab_row_bytes, slots * 2 * sizeof(unsigned int)) :
            slots * sizeof(spatial_xyz);
        p->spatial_scratch.reserve(scratch_bytes, false);
        p->sorted_positions = reinterpret_cast<spatial_xyz*>(p->spatial_scratch.data);
    }
    else
        p->velocities.reserve(capacity, false);
    if (!p->slab_capacity)
        p->pairs.reserve(capacity, false);
    if (p->spatial_work && !p->capture_contacts)
    {
        // These phases run in the same stream. Offset construction consumes the
        // keys before packing positions, and the next index can reuse the bytes
        // after mechanics consumes those positions.
        static_assert(sizeof(spatial_xyz) >= 2 * sizeof(unsigned int));
        resident_bind_shared_spatial_scratch(*p);
    }
    else
    {
        for (auto& keys : p->key_storage)
            keys.reserve(capacity, false);
        p->moved_slots = p->key_storage[0].data;
        p->bin_keys = p->key_storage[1].data;
    }
    resident_prepare_index(*p, p->diffusion_index, p->bin_rows, field->p.nv);
    if (linked_mechanics)
        CUDA_CHECK(cub::DeviceSelect::If(nullptr, p->select_bytes, thrust::make_counting_iterator(0u),
            p->moved_slots, p->moved_count.data, capacity, resident_moved_voxel{p->view}));
    else
        // Mechanics consumes secretion's last rows only after secretion finishes.
        // Snapshots can still read the old mechanics rows on a later diffusion step.
        resident_prepare_index(*p, p->mechanics_index,
            p->capture_contacts ? p->snapshot_bin_rows : p->bin_rows, p->mechanics_voxels);
    if (initial.interactions_enabled)
    {
        p->interaction_events.reserve(capacity, false);
        p->interaction_claims.reserve(capacity, false);
        p->interaction_keys.reserve(capacity, false);
        p->ordered_interaction_keys.reserve(capacity, false);
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, p->interaction_sort_bytes,
            p->interaction_keys.data, p->ordered_interaction_keys.data, capacity));
        if (capacity <= static_cast<unsigned int>(std::numeric_limits<int>::max()) / 2 &&
            independent_interaction_types(initial))
            CUDA_CHECK(select_interaction_removals(*p, nullptr));
    }
    p->select_scratch.reserve(std::max({p->select_bytes, p->interaction_sort_bytes, p->interaction_select_bytes,
        p->mechanics_index.sort_bytes, p->mechanics_index.scan_bytes, p->diffusion_index.sort_bytes,
        p->diffusion_index.scan_bytes, p->maximum_extent_bytes}), false);
    if (generated)
    {
        device_buffer<resident_seed> seeds;
        const auto* templates = seeds.upload(generated_seeds);
        resident_generate_cells<<<resident_blocks(count), resident_block>>>(
            p->view, p->motion, templates, initial.generated_per_type);
        CUDA_CHECK(cudaGetLastError());
        if (linked_mechanics)
        {
            resident_order_initial_bins<<<resident_blocks(p->mechanics_voxels), resident_block>>>(
                p->mechanics_voxels, p->heads.data, p->tails.data, p->members.data);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    return p.release();
}

void gpu_resident_cells_free(gpu_resident_cells* cells)
{
    delete cells;
}

template<class Position>
static fine_pair_view<Position> resident_fine_pairs(const gpu_resident_cells& p, const Position* positions)
{
    return {p.motion.mechanics_grid, p.pairs.data, positions, nullptr, p.compact_voxel_reach.data,
        p.mechanics_index.offsets.data, p.mechanics_index.sorted_slots, nullptr, nullptr,
        p.affinities.data, nullptr, p.types_count, nullptr, nullptr, p.compact_maximum_extent.data,
        p.view.types, p.type_pair_strengths.data};
}

static void resident_preflight_slab_plan(gpu_resident_cells& population,
    const fine_pair_view<spatial_xyz>& geometry)
{
    const auto layers = geometry.domain.extent[2];
    resident_read_slab_boundaries<<<resident_blocks(static_cast<std::size_t>(layers) + 1), resident_block>>>(
        geometry, population.slab_boundaries.data);
    CUDA_CHECK(cudaGetLastError());
    population.slab_boundaries.download(population.host_slab_boundaries);

    const auto halo = population.host_slab_boundaries.front();
    const auto* offsets = population.host_slab_boundaries.data() + 1;
    auto& plan = population.slab_plan;
    plan.clear();
    for (unsigned int start = 0; start < layers;)
    {
        const auto first = offsets[start > halo ? start - halo : 0u];
        const auto center = offsets[start];
        auto end = std::min(start + resident_slab_width, layers);
        auto last = offsets[std::min(end + halo, layers)];
        while (end > start + 1 && last - first > population.slab_capacity)
        {
            --end;
            last = offsets[std::min(end + halo, layers)];
        }
        if (last - first > population.slab_capacity)
        {
            // The index has consumed the radix keys. No mechanics pass has
            // started, so its scratch can be replaced without losing state.
            plan.clear();
            const auto slots = static_cast<std::size_t>(population.view.capacity);
            const auto position_bytes = slots * sizeof(spatial_xyz);
            const auto pair_bytes = slots * sizeof(resident_pair_cell);
            population.spatial_scratch = {};
            auto status = cudaMalloc(&population.spatial_scratch.data, position_bytes);
            if (status == cudaSuccess)
                status = cudaMalloc(&population.pairs.data, pair_bytes);
            if (status == cudaErrorMemoryAllocation)
                throw std::runtime_error("Mechanics slab needs " + std::to_string(last - first) +
                    " rows, above its " + std::to_string(population.slab_capacity) +
                    " row limit. Full geometry fallback needs " +
                    std::to_string(position_bytes + pair_bytes) + " device bytes.");
            CUDA_CHECK(status);
            population.spatial_scratch.capacity = position_bytes;
            population.pairs.capacity = slots;
            resident_bind_shared_spatial_scratch(population);
            population.slab_capacity = 0;
            if (std::getenv("PHYSICELL_REPORT_PHASE_TIMES"))
                std::clog << "Mechanics slab plan fell back to full position view\n";
            return;
        }
        plan.push_back({first, center, offsets[end], last});
        start = end;
    }
    if (std::getenv("PHYSICELL_REPORT_PHASE_TIMES"))
        std::clog << "Mechanics slab plan uses " << plan.size() << " windows for " << layers << " layers\n";
}

void gpu_resident_cells_step(gpu_resident_cells* population, double diffusion_dt, double phenotype_dt,
                             double mechanics_dt)
{
    auto& p = *population;
    auto& field = *p.field;
    enqueue_3D_LOD(&field);
    const auto blocks = resident_blocks(p.view.capacity);
    auto& diffusion = p.diffusion_index;
    if (p.diffusion_index_dirty)
    {
        resident_pack_diffusion_keys<<<blocks, resident_block>>>(
            p.view, field.p.nv, p.moved_slots, diffusion.slots[0]);
        CUDA_CHECK(cudaGetLastError());
        resident_build_index(p, diffusion, field.p.nv, blocks);
        p.diffusion_index_dirty = false;
    }
    const auto secretion_work = static_cast<std::size_t>(field.p.nv) * field.p.ns;
    resident_secretion<<<resident_blocks(secretion_work), resident_block>>>(
        p.view, diffusion.offsets.data, diffusion.sorted_slots, field.d_soa, field.p.nv, diffusion_dt, p.voxel_volume);
    CUDA_CHECK(cudaGetLastError());
    if (phenotype_dt > 0.0)
    {
        p.diffusion_index_dirty = true;
        ++p.phenotype_epoch;
        resident_phenotype<<<blocks, resident_block>>>(p.view, field.d_soa, field.p.nv, phenotype_dt, p.phenotype_epoch);
        CUDA_CHECK(cudaGetLastError());
        resident_commit_population<<<1, 32>>>(p.view, p.motion, p.phenotype_epoch, true, p.moved_slots);
        CUDA_CHECK(cudaGetLastError());
    }
    if (mechanics_dt > 0.0)
    {
        p.diffusion_index_dirty = true;
        auto motion = p.motion;
        if (p.mechanics_epoch++ == 0)
        {
            p.motion.current_scale = 1.5 * mechanics_dt;
            p.motion.previous_scale = -0.5 * mechanics_dt;
            motion = p.motion;
        }
        const resident_contact_geometry contacts{p.contact_locations.data, p.contact_members.data,
            p.contact_heads.data, p.contact_population.data, p.contact_ids.data, p.mechanics_voxels};
        const auto compact = !p.view.members;
        if (p.implicit_mechanics_bins)
            CUDA_CHECK(cudaMemsetAsync(p.compact_voxel_reach.data, 0, p.reach_tiles * sizeof(float)));
        resident_pack_mechanics<<<blocks, resident_block>>>(p.view, p.spatial_work ? nullptr : p.pairs.data,
            p.voxel_reach.data, p.compact_voxel_reach.data, motion.mechanics_grid, contacts,
            compact ? p.moved_slots : nullptr, p.mechanics_index.slots[0]);
        CUDA_CHECK(cudaGetLastError());
        if (p.implicit_mechanics_bins)
            CUDA_CHECK(cub::DeviceReduce::Max(p.select_scratch.data, p.maximum_extent_bytes, p.compact_voxel_reach.data,
                p.compact_maximum_extent.data, p.reach_tiles));
        else
            CUDA_CHECK(cub::DeviceReduce::Max(p.select_scratch.data, p.maximum_extent_bytes, p.voxel_reach.data,
                p.maximum_extent.data, p.mechanics_voxels));
        if (compact)
            resident_build_index(p, p.mechanics_index, p.mechanics_voxels, blocks);
        const resident_pair_view view{p.motion.mechanics_grid, p.pairs.data, p.locations.data, p.centers.data, p.voxel_reach.data,
            p.mechanics_index.offsets.data, p.mechanics_index.sorted_slots, p.neighbor_offsets.data, p.neighbors.data, p.affinities.data, nullptr,
            p.types_count, p.heads.data, p.members.data, p.maximum_extent.data, p.view.types, p.type_pair_strengths.data};
        const bool interactions = p.interaction_events.data != nullptr;
        if (interactions)
            CUDA_CHECK(cudaMemsetAsync(p.interaction_claims.data, 0xff,
                p.view.capacity * sizeof(unsigned long long)));
        const auto launch_mechanics = [&](auto implicit, const auto& geometry) {
            resident_mechanics<decltype(implicit)::value><<<blocks, resident_block>>>(
                p.view, geometry, p.velocities.data, p.contact_counts.data,
                field.d_soa, field.p.nx, field.p.ny, field.p.nz, field.p.nv, p.spacing, mechanics_dt, p.mechanics_epoch,
                p.interaction_events.data, p.interaction_claims.data, p.interaction_keys.data, motion);
        };
        if (p.spatial_work)
        {
            // Decide every window before any cell can move.
            if (p.slab_capacity)
                resident_preflight_slab_plan(p, resident_fine_pairs(p, p.sorted_positions));
            // The immutable pre-move geometry also backs contact snapshots.
            if (!p.slab_capacity)
            {
                resident_pack_sorted_geometry<<<blocks, resident_block>>>(p.view,
                    p.mechanics_index.sorted_slots, p.pairs.data, p.sorted_positions);
                CUDA_CHECK(cudaGetLastError());
                launch_mechanics(std::true_type{}, resident_fine_pairs(p, p.sorted_positions));
            }
            else
            {
                auto* next = p.sorted_positions;
                auto* previous = next + p.slab_capacity;
                static_assert(2 * sizeof(spatial_xyz) % alignof(resident_pair_cell) == 0);
                auto* pairs = reinterpret_cast<resident_pair_cell*>(previous + p.slab_capacity);
                unsigned int previous_first = 0;
                for (const auto slab : p.slab_plan)
                {
                    if (slab.end > slab.first)
                    {
                        resident_stage_slab<<<resident_blocks(slab.end - slab.first), resident_block>>>(
                            p.view, p.mechanics_index.sorted_slots, pairs, next, previous, slab, previous_first);
                        CUDA_CHECK(cudaGetLastError());
                    }
                    if (slab.center_end > slab.center)
                    {
                        auto geometry = resident_fine_pairs(p, next);
                        geometry.cells = pairs;
                        resident_mechanics<true><<<resident_blocks(slab.center_end - slab.center), resident_block>>>(
                            p.view, geometry, nullptr, nullptr, field.d_soa, field.p.nx, field.p.ny, field.p.nz,
                            field.p.nv, p.spacing, mechanics_dt, p.mechanics_epoch, nullptr, nullptr, nullptr, motion, slab);
                        CUDA_CHECK(cudaGetLastError());
                    }
                    previous_first = slab.first;
                    std::swap(next, previous);
                }
            }
        }
        else if (p.implicit_mechanics_bins)
            launch_mechanics(std::true_type{}, resident_fine_pairs(p, p.locations.data));
        else
            launch_mechanics(std::false_type{}, view);
        CUDA_CHECK(cudaGetLastError());
        if (p.automated_springs && p.view.spring_degree)
        {
            resident_propose_detachment<<<blocks, resident_block>>>(p.view, p.detachments.data, mechanics_dt, p.mechanics_epoch);
            CUDA_CHECK(cudaGetLastError());
            resident_commit_springs<<<1, 1>>>(p.view, view, p.detachments.data,
                mechanics_dt, p.mechanics_epoch);
            CUDA_CHECK(cudaGetLastError());
            resident_spring_forces<<<blocks, resident_block>>>(p.view, view, p.velocities.data);
            CUDA_CHECK(cudaGetLastError());
        }
        if (interactions)
        {
            CUDA_CHECK(cub::DeviceRadixSort::SortKeys(p.select_scratch.data, p.interaction_sort_bytes,
                p.interaction_keys.data, p.ordered_interaction_keys.data, p.view.capacity));
            if (p.interaction_select_bytes)
            {
                resident_apply_independent_interactions<<<blocks, resident_block>>>(p.view, p.ordered_interaction_keys.data,
                    p.interaction_claims.data, p.interaction_events.data, p.interaction_keys.data);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(select_interaction_removals(p, p.select_scratch.data));
            }
            else
            {
                resident_apply_interactions<<<1, 1>>>(p.view, p.ordered_interaction_keys.data,
                    p.interaction_claims.data, p.interaction_events.data, mechanics_dt, p.mechanics_epoch, p.moved_slots);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        if (!p.spatial_work)
        {
            resident_move<<<blocks, resident_block>>>(p.view, p.velocities.data, motion, p.automated_springs && p.view.spring_degree);
            CUDA_CHECK(cudaGetLastError());
        }
        if (interactions)
        {
            resident_commit_population<<<1, 32>>>(p.view, p.motion, p.mechanics_epoch, false, p.moved_slots,
                p.interaction_select_bytes ? p.moved_count.data : nullptr);
            CUDA_CHECK(cudaGetLastError());
        }
        if (p.view.members)
        {
            CUDA_CHECK(cub::DeviceSelect::If(p.select_scratch.data, p.select_bytes, thrust::make_counting_iterator(0u),
                p.moved_slots, p.moved_count.data, p.view.capacity, resident_moved_voxel{p.view}));
            resident_commit_moved_bins<<<1, 1>>>(p.view, p.moved_slots, p.moved_count.data);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

unsigned int gpu_resident_cells_count(gpu_resident_cells* population)
{
    resident_control state{};
    CUDA_CHECK(cudaMemcpy(&state, population->control.data, sizeof(state), cudaMemcpyDeviceToHost));
    if (state.exhausted)
        throw std::runtime_error("Resident CUDA slot or spring degree capacity exhausted");
    return state.count;
}

void gpu_resident_cells_snapshot(gpu_resident_cells* population, resident_snapshot& snapshot)
{
    auto& p = *population;
    const auto count = gpu_resident_cells_count(&p);
    snapshot.cells.resize(count);
    snapshot.locations.resize(count);
    if (count)
    {
        device_buffer<resident_cell> staging;
        staging.reserve(std::min(count, resident_transfer_rows), false);
        for (unsigned int offset = 0; offset < count; )
        {
            const auto rows = std::min(resident_transfer_rows, count - offset);
            resident_read_cells<<<resident_blocks(rows), resident_block>>>(p.view, staging.data, offset, rows);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(snapshot.cells.data() + offset, staging.data, rows * sizeof(resident_cell),
                cudaMemcpyDeviceToHost));
            offset += rows;
        }
    }
    p.locations.download(snapshot.locations);
    if (p.view.custom_width)
    {
        snapshot.custom_values.resize(static_cast<std::size_t>(count) * p.view.custom_width);
        p.custom_values.download(snapshot.custom_values);
    }
    if (p.attacks.data)
    {
        snapshot.attacks.resize(count);
        p.attacks.download(snapshot.attacks);
    }
    if (p.view.spring_degree)
    {
        std::vector<unsigned int> degrees(count);
        p.spring_counts.download(degrees);
        std::vector<unsigned int> targets(static_cast<std::size_t>(count) * p.view.spring_degree);
        p.spring_targets.download(targets);
        snapshot.spring_offsets.push_back(0);
        for (unsigned int slot = 0; slot < count; ++slot)
        {
            const auto start = targets.begin() + static_cast<std::size_t>(slot) * p.view.spring_degree;
            snapshot.springs.insert(snapshot.springs.end(), start, start + degrees[slot]);
            snapshot.spring_offsets.push_back(snapshot.springs.size());
        }
    }
    if (!count || !p.capture_contacts || p.mechanics_epoch == 0)
        return;

    // Pair inputs and contact counts hold the last mechanics pass. Rows may
    // have been appended or removed in a later phenotype-only step.
    std::vector<unsigned int> contact_count(1);
    p.contact_population.download(contact_count);
    const auto previous_count = contact_count.front();
    std::vector<unsigned int> counts(previous_count);
    p.contact_counts.download(counts);
    snapshot.contact_offsets.assign(previous_count + 1, 0);
    for (unsigned int row = 0; row < previous_count; ++row)
    {
        const auto end = static_cast<std::uint64_t>(snapshot.contact_offsets[row]) + counts[row];
        if (end > std::numeric_limits<unsigned int>::max())
            throw std::length_error("Too many contacts in resident CUDA snapshot");
        snapshot.contact_offsets[row + 1] = static_cast<unsigned int>(end);
    }
    snapshot.contacts.resize(snapshot.contact_offsets.back());
    if (snapshot.contacts.empty())
        return;
    auto& field = *p.field;
    const auto* offsets = field.pair_contact_offsets.upload(snapshot.contact_offsets);
    field.pair_contacts.reserve(snapshot.contacts.size());
    const resident_pair_view view{p.motion.mechanics_grid, p.pairs.data, p.contact_locations.data, p.centers.data,
        p.voxel_reach.data, p.mechanics_index.offsets.data, p.mechanics_index.sorted_slots, p.neighbor_offsets.data, p.neighbors.data, p.affinities.data, nullptr,
        p.types_count, p.contact_heads.data, p.contact_members.data, p.maximum_extent.data, p.view.types, p.type_pair_strengths.data};
    if (p.spatial_work)
        write_pair_contacts<true><<<resident_blocks(previous_count), resident_block>>>(resident_fine_pairs(p, p.sorted_positions),
            previous_count, offsets, field.pair_contacts.data);
    else if (p.implicit_mechanics_bins)
        write_pair_contacts<true><<<resident_blocks(previous_count), resident_block>>>(
            resident_fine_pairs(p, p.contact_locations.data), previous_count, offsets, field.pair_contacts.data);
    else
        write_pair_contacts<<<resident_blocks(previous_count), resident_block>>>(view,
            previous_count, offsets, field.pair_contacts.data);
    CUDA_CHECK(cudaGetLastError());
    snapshot.contact_ids.resize(previous_count);
    p.contact_ids.download(snapshot.contact_ids);
    field.pair_contacts.download(snapshot.contacts);
}

#else
gpu_resident_cells* gpu_resident_cells_start(gpu_field*, const resident_population&, unsigned int) { return nullptr; }
void gpu_resident_cells_free(gpu_resident_cells*) {}
void gpu_resident_cells_step(gpu_resident_cells*, double, double, double) {}
unsigned int gpu_resident_cells_count(gpu_resident_cells*) { return 0; }
void gpu_resident_cells_snapshot(gpu_resident_cells*, resident_snapshot&) {}
#endif
