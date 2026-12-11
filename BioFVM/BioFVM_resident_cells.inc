// Included by the CUDA diffusion translation unit to share its field and math.
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)

struct resident_control
{
    unsigned int count, next_id, population_events, interaction_removals;
    bool exhausted;
};

struct resident_view
{
    resident_cell* cells;
    gpu_cell_location* locations;
    unsigned int* heads;
    unsigned int* tails;
    mechanics_membership_link* members;
    unsigned int* diffusion_heads;
    mechanics_membership_link* diffusion_members;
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
    unsigned int substrates_count, capacity, seed;
};

struct gpu_resident_cells
{
    gpu_field* field = nullptr;
    resident_view view{};
    gpu_motion_step motion{};
    gpu_gradient_spacing spacing{};
    double voxel_volume = 0.0;
    std::uint64_t phenotype_epoch = 0, mechanics_epoch = 0;

    device_buffer<resident_cell> cells;
    device_buffer<gpu_cell_location> locations;
    device_buffer<resident_control> control;
    device_buffer<resident_type> types;
    device_buffer<resident_substrate> substrates;
    device_buffer<gpu_interaction_rates> interaction_rates;
    device_buffer<gpu_interaction_result> interaction_events;
    device_buffer<unsigned long long> interaction_claims;
    device_buffer<std::uint64_t> interaction_keys, ordered_interaction_keys;
    std::size_t interaction_sort_bytes = 0, interaction_select_bytes = 0;
    device_buffer<double> affinities, chemotaxis, voxel_reach, transformations, asymmetric_probabilities;
    device_buffer<resident_rule> rules;
    device_buffer<gpu_rule_signal> signals;
    device_buffer<resident_phase> phases;
    device_buffer<gpu_cycle_link> links;
    device_buffer<gpu_pair_voxel_center> centers;
    device_buffer<gpu_pair_cell> pairs;
    device_buffer<gpu_pair_result> forces;
    device_buffer<unsigned int> neighbor_offsets, neighbors, heads, tails, moved_slots, moved_count;
    device_buffer<mechanics_membership_link> members, diffusion_members;
    device_buffer<unsigned int> diffusion_heads;
    device_buffer<unsigned char> select_scratch;
    std::size_t select_bytes = 0;
    unsigned int mechanics_voxels = 0, types_count = 0;
    bool capture_contacts = false, automated_springs = false;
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

static __global__ void resident_secretion(resident_view view,
                                           double* density, unsigned int voxels, double dt, double voxel_volume)
{
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto first = thread / view.substrates_count;
    if (first >= view.control->count)
        return;
    const auto voxel = static_cast<unsigned int>(view.diffusion_members[first].voxel);
    if (voxel >= voxels || view.diffusion_heads[voxel] != first)
        return;
    const auto substrate = thread % view.substrates_count;
    auto& destination = density[substrate * voxels + voxel];
    double value = destination;
    for (auto row = static_cast<unsigned int>(first); row != gpu_no_contact; row = view.diffusion_members[row].next)
    {
        const auto& cell = view.cells[row];
        const auto& rates = view.substrates[cell.type * view.substrates_count + substrate];
        const auto secretion = cell.secretion[substrate];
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

static __device__ void resident_enter(resident_cell& cell, const resident_type& type, resident_entry entry)
{
    auto& volume = cell.phenotype;
    if (entry == resident_entry::live)
    {
        volume.target_nuclear *= 2.0;
        cell.cytoplasmic_target *= 2.0;
        return;
    }
    if (entry == resident_entry::none)
        return;
    const auto& death = type.deaths[cell.death];
    const bool lysis = entry == resident_entry::lysis;
    volume.target_fluid = entry == resident_entry::necrosis ? 1.0 : 0.0;
    volume.target_nuclear = 0.0;
    cell.cytoplasmic_target = 0.0;
    if (!lysis)
        volume.target_ratio = 0.0;
    volume.fluid_rate = lysis ? death.lysed_fluid_rate : death.fluid_rate;
    volume.nuclear_rate = death.nuclear_rate;
    volume.cytoplasmic_rate = death.cytoplasmic_rate;
    volume.calcification_rate = death.calcification_rate;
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
    cell.phenotype.damage_rate = type.damage_rate;
    cell.phenotype.repair_rate = type.repair_rate;
    cell.speed = type.motility.speed;
    for (int axis = 0; axis < 3; ++axis)
    {
        cell.motility[axis] = 0.0;
        cell.bias_direction[axis] = type.motility.bias_direction[axis];
    }
    for (unsigned int s = 0; s < resident_max_substrates; ++s)
        cell.secretion[s] = type.secretion[s];
    for (unsigned int d = 0; d < resident_death_models; ++d)
        cell.death_rates[d] = type.death_rates[d];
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
        case resident_behavior::migration_speed: cell.speed = result; break;
        case resident_behavior::death_rate: cell.death_rates[rule.index] = result; break;
        case resident_behavior::secretion: cell.secretion[rule.index] = result; break;
        }
    }

    auto& volume = cell.phenotype;
    const auto updated = update_phenotype_values(volume, dt);
    volume.total = updated.total;
    volume.nuclear = updated.nuclear;
    volume.fluid = updated.fluid;
    volume.nuclear_solid = updated.nuclear_solid;
    volume.cytoplasmic_solid = updated.cytoplasmic_solid;
    volume.calcified = updated.calcified;
    volume.damage = updated.damage;
    cell.cytoplasmic_target = updated.target_cytoplasmic;
    cell.radius = updated.radius;

    auto phase = view.phases[cell.phase].cycle;
    phase.elapsed = cell.elapsed;
    gpu_death_choice choices[resident_death_models];
    for (unsigned int i = 0; i < resident_death_models; ++i)
    {
        const auto& death = type.deaths[i];
        choices[i] = {cell.death_rates[i], death.relative_rupture, view.phases[death.first_phase].cycle};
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
        for (auto& rate : cell.secretion)
            rate = 0.0;
        resident_enter(cell, type, view.phases[cell.phase].entry);
    }
    cell.elapsed = result.elapsed;
    if (result.destination >= 0)
    {
        const auto first = cell.death < 0 ? type.live_phase : type.deaths[cell.death].first_phase;
        cell.phase = first + result.destination;
        resident_enter(cell, type, view.phases[cell.phase].entry);
    }
    cell.divide = result.divide;
    cell.removal = result.remove ? 0 : gpu_no_contact;
    if (result.divide || result.remove)
        atomicExch(&view.control->population_events, 1u);
}

static __device__ void resident_rebin(gpu_cell_location& location, resident_cell& cell, gpu_motion_step grids)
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
    if (view.members[slot].voxel == voxel)
        return;
    resident_remove_from_bin(view, slot);
    resident_append_to_bin(view, slot, voxel);
}

static __device__ int resident_secretion_voxel(resident_view view, unsigned int slot)
{
    const auto& cell = view.cells[slot];
    return cell.active && !cell.outside ? view.locations[slot].diffusion_voxel : -1;
}

static __device__ void resident_unlink_diffusion(resident_view view, unsigned int slot)
{
    auto& link = view.diffusion_members[slot];
    if (link.voxel >= 0)
    {
        if (link.previous == gpu_no_contact)
            view.diffusion_heads[link.voxel] = link.next;
        else
            view.diffusion_members[link.previous].next = link.next;
        if (link.next != gpu_no_contact)
            view.diffusion_members[link.next].previous = link.previous;
    }
    link = {gpu_no_contact, gpu_no_contact, -1};
}

static __device__ void resident_commit_diffusion_bin(resident_view view, unsigned int slot)
{
    const auto voxel = resident_secretion_voxel(view, slot);
    auto& link = view.diffusion_members[slot];
    if (link.voxel == voxel)
        return;
    resident_unlink_diffusion(view, slot);
    if (voxel < 0)
        return;
    auto next = view.diffusion_heads[voxel];
    auto previous = gpu_no_contact;
    // Uptake makes secretion updates order-dependent. Keep dense simulation row order.
    while (next != gpu_no_contact && next < slot)
    {
        previous = next;
        next = view.diffusion_members[next].next;
    }
    link = {next, previous, voxel};
    if (previous == gpu_no_contact)
        view.diffusion_heads[voxel] = slot;
    else
        view.diffusion_members[previous].next = slot;
    if (next != gpu_no_contact)
        view.diffusion_members[next].previous = slot;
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
    const gpu_division_input input{{parent.orientation[0], parent.orientation[1], parent.orientation[2]},
        parent.radius, view.types[parent.geometry_type].polarity, parent.id};
    const auto split = compute_division_displacement(input, view.seed, epoch);
    volume.total *= 0.5;
    volume.nuclear *= 0.5;
    volume.fluid *= 0.5;
    volume.nuclear_solid *= 0.5;
    volume.cytoplasmic_solid *= 0.5;
    volume.target_nuclear *= 0.5;
    parent.cytoplasmic_target *= 0.5;
    parent.rupture_volume *= 0.5;
    parent.radius = pow(volume.total / 4.188790204786391, 0.333333333333333333333);
    const auto daughter_slot = control.count++;
    auto& daughter = view.cells[daughter_slot];
    daughter = parent;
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
    daughter.pressure = 0.0;
    daughter.nuclei = 1;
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
                          cell_random(view.seed, epoch, daughter.id, 12, 1), false, daughter.orientation);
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
    view.diffusion_members[daughter_slot] = {gpu_no_contact, gpu_no_contact, -1};
    resident_commit_diffusion_bin(view, daughter_slot);
    resident_commit_diffusion_bin(view, slot);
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
        resident_unlink_diffusion(view, slot);
        const auto tail = --control.count;
        if (slot != tail)
        {
            resident_unlink_diffusion(view, tail);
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
            view.locations[slot] = view.locations[tail];
            const auto member = view.members[tail];
            view.members[slot] = member;
            resident_replace_bin_slot(view, slot, member);
            resident_commit_diffusion_bin(view, slot);
        }
    }
}

struct resident_contact_geometry
{
    gpu_cell_location* locations;
    mechanics_membership_link* members;
    unsigned int* heads;
    unsigned int* population;
    unsigned int voxels;
};

static __global__ void resident_pack_mechanics(resident_view view, gpu_pair_cell* pairs, double* voxel_reach,
                                               resident_contact_geometry contacts)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    const auto active = view.control->count;
    if (contacts.population)
    {
        if (row == 0)
            *contacts.population = active;
        for (auto voxel = row; voxel < contacts.voxels; voxel += gridDim.x * blockDim.x)
            contacts.heads[voxel] = view.heads[voxel];
        if (row < active)
        {
            contacts.locations[row] = view.locations[row];
            contacts.members[row] = view.members[row];
        }
    }
    if (row >= active)
        return;
    const auto& cell = view.cells[row];
    const auto& type = view.types[cell.type];
    const auto radius = cell.radius;
    const auto reach = radius * type.relative_reach;
    const auto voxel = view.members[row].voxel;
    if (voxel >= 0 && reach > 0.0)
        atomicMax(reinterpret_cast<unsigned long long*>(voxel_reach + voxel),
                  static_cast<unsigned long long>(__double_as_longlong(reach)));
    pairs[row] = {{}, {}, radius, reach, type.repulsion, type.adhesion,
                  static_cast<int>(cell.type), cell.movable && !cell.outside, type.wall, static_cast<int>(cell.id)};
}

struct resident_moved_voxel
{
    resident_view view;

    __device__ bool operator()(unsigned int row) const
    {
        return row < view.control->count &&
            (view.members[row].voxel != view.locations[row].mechanics_voxel ||
             view.diffusion_members[row].voxel != resident_secretion_voxel(view, row));
    }
};

static __global__ void resident_commit_moved_bins(resident_view view, const unsigned int* rows, const unsigned int* count)
{
    // Each grid has its own membership links. Preserve row order within each grid.
    if (threadIdx.x == 0)
    {
        for (unsigned int i = 0; i < *count; ++i)
            resident_commit_bin(view, rows[i]);
    }
    else if (threadIdx.x == 32)
    {
        for (unsigned int i = 0; i < *count; ++i)
            resident_commit_diffusion_bin(view, rows[i]);
    }
}

struct resident_contact_event
{
    resident_view view;
    const resident_cell& actor;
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
        absorber.nuclei += absorbed.nuclei;
        volume.nuclear += other.nuclear;
        volume.nuclear_solid += other.nuclear_solid;
        volume.cytoplasmic_solid += other.cytoplasmic_solid;
        volume.target_nuclear += other.target_nuclear;
        absorber.cytoplasmic_target += absorbed.cytoplasmic_target;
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
        population.moved_slots.data, population.moved_count.data,
        static_cast<std::size_t>(population.view.capacity) * 2, resident_has_target{});
}

static __global__ void resident_mechanics(resident_view view, pair_view pairs, gpu_pair_result* forces,
                                          const double* density, unsigned int nx, unsigned int ny, unsigned int nz,
                                          unsigned int voxels, gpu_gradient_spacing spacing,
                                          double dt, std::uint64_t epoch,
                                          gpu_interaction_result* events, unsigned long long* claims,
                                          std::uint64_t* order)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (order && row < view.capacity)
        order[row] = ~std::uint64_t{0};
    if (row >= view.control->count || view.control->exhausted)
        return;
    if (!pairs.cells[row].evaluate)
    {
        forces[row] = {};
        const auto& cell = view.cells[row];
        if (view.attacks && !cell.outside && cell.death < 0 && view.attacks[row].target != gpu_no_contact)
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
        input.speed = cell.speed;
        input.draw.cell_id = cell.id;
        for (int axis = 0; axis < 3; ++axis)
            input.bias_direction[axis] = cell.bias_direction[axis];
        gpu_motility_output motility;
        compute_motility(density, nx, ny, nz, voxels, spacing, input, view.chemotaxis, motility,
                         {epoch, view.seed, dt, true});
        if (motility.redrawn)
            for (int axis = 0; axis < 3; ++axis)
            {
                cell.bias_direction[axis] = motility.bias_direction[axis];
                cell.motility[axis] = motility.velocity[axis];
            }
    }
    auto& result = forces[row];
    if (events && cell.death < 0)
    {
        events[row] = {gpu_no_contact, gpu_no_contact, view.attacks ? view.attacks[row].target : gpu_no_contact, false};
        bool blocked = false;
        resident_contact_event contact{view, cell, dt, epoch, events[row], blocked};
        visit_pairs<false>(pairs, row, result, nullptr, contact);
        if (contact.event.ingest != gpu_no_contact)
            atomicMin(claims + contact.event.ingest, claim_key(cell.id, false));
        if (contact.event.fuse != gpu_no_contact)
            atomicMin(claims + contact.event.fuse, claim_key(cell.id, true));
        if (contact.event.ingest != gpu_no_contact || contact.event.fuse != gpu_no_contact ||
            contact.event.attack != gpu_no_contact)
            order[row] = (static_cast<std::uint64_t>(cell.id) << 32) | row;
    }
    else
        visit_pairs<false>(pairs, row, result, nullptr);
    cell.pressure = result.pressure;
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
    pair_view pairs;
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

static __global__ void resident_commit_springs(resident_view view, pair_view pairs,
                                              gpu_pair_result* forces, const unsigned int* detach,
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
            visit_pairs<true>(pairs, slot, forces[slot], nullptr, resident_spring_contact{view, pairs, slot, dt, epoch});
    }
}

static __global__ void resident_spring_forces(resident_view view, pair_view pairs, gpu_pair_result* forces)
{
    const auto slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= view.control->count || !pairs.cells[slot].evaluate)
        return;
    auto& velocity = forces[slot].velocity;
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

static __global__ void resident_move(resident_view view, const gpu_pair_result* forces, gpu_motion_step motion, bool springs)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= view.control->count || view.control->exhausted)
        return;
    auto& cell = view.cells[row];
    if (cell.outside || !cell.movable)
        return;
    auto& location = view.locations[row];
    const auto& force = forces[row];
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto velocity = springs ? force.velocity[axis] : force.velocity[axis] + cell.motility[axis];
        location.position[axis] += motion.current_scale * velocity;
        location.position[axis] += motion.previous_scale * cell.previous_velocity[axis];
        cell.previous_velocity[axis] = velocity;
    }
    resident_rebin(location, cell, motion);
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
    const resident_cell* seeds, unsigned int per_type, double* voxel_reach)
{
    const auto slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= view.control->count)
        return;
    const auto type = slot / per_type;
    auto& cell = view.cells[slot];
    cell = seeds[type];
    cell.id = slot;
    auto& location = view.locations[slot];
    const auto& bounds = grids.diffusion_grid;
    for (unsigned int axis = 0; axis < 3; ++axis)
        location.position[axis] = bounds.minimum[axis] + (bounds.maximum[axis] - bounds.minimum[axis]) *
            cell_random(view.seed, 0, slot, 15, axis);
    random_unit_direction(cell_random(view.seed, 0, slot, 15, 3),
                          cell_random(view.seed, 0, slot, 15, 4), false, cell.orientation);
    resident_rebin(location, cell, grids);

    const auto mechanics = location.mechanics_voxel;
    const auto diffusion = resident_secretion_voxel(view, slot);
    view.members[slot] = {gpu_no_contact, gpu_no_contact, mechanics};
    view.diffusion_members[slot] = {gpu_no_contact, gpu_no_contact, diffusion};
    if (mechanics >= 0)
    {
        view.members[slot].next = atomicExch(view.heads + mechanics, slot);
        const auto reach = cell.radius * view.types[type].relative_reach;
        if (reach > 0.0)
            atomicMax(reinterpret_cast<unsigned long long*>(voxel_reach + mechanics),
                static_cast<unsigned long long>(__double_as_longlong(reach)));
    }
    if (diffusion >= 0)
        view.diffusion_members[slot].next = atomicExch(view.diffusion_heads + diffusion, slot);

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
    p->mechanics_voxels = static_cast<unsigned int>(initial.topology.centers.size());
    p->types_count = static_cast<unsigned int>(initial.types.size());
    p->capture_contacts = initial.capture_contacts;
    p->automated_springs = initial.springs_enabled;
    if (initial.spring_degree)
    {
        p->spring_counts.reserve(capacity, false);
        CUDA_CHECK(cudaMemset(p->spring_counts.data, 0, capacity * sizeof(unsigned int)));
        const auto edges = static_cast<std::size_t>(capacity) * initial.spring_degree;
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
        p->contact_locations.reserve(capacity, false);
        p->contact_members.reserve(capacity, false);
        p->contact_heads.reserve(p->mechanics_voxels, false);
        p->contact_ids.reserve(capacity, false);
        p->contact_population.reserve(1, false);
    }
    p->cells.reserve(capacity, false);
    p->locations.reserve(capacity, false);
    p->cells.upload(initial.cells);
    p->locations.upload(initial.locations);
    unsigned int next_id = generated ? count : 0;
    for (const auto& cell : initial.cells)
        next_id = std::max(next_id, cell.id + 1);
    p->control.upload({{count, next_id, 0, 0, false}});
    p->members.reserve(capacity, false);
    p->diffusion_members.reserve(capacity, false);
    p->diffusion_heads.reserve(field->p.nv, false);
    if (generated)
    {
        p->heads.reserve(p->mechanics_voxels, false);
        p->tails.reserve(p->mechanics_voxels, false);
        CUDA_CHECK(cudaMemset(p->heads.data, 0xff, p->mechanics_voxels * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(p->tails.data, 0xff, p->mechanics_voxels * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(p->diffusion_heads.data, 0xff, field->p.nv * sizeof(unsigned int)));
    }
    else
    {
        std::vector<unsigned int> heads(p->mechanics_voxels, gpu_no_contact), tails = heads;
        std::vector<mechanics_membership_link> members(initial.cells.size(), {gpu_no_contact, gpu_no_contact, -1});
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
        std::vector<unsigned int> diffusion_heads(field->p.nv, gpu_no_contact);
        for (auto slot = initial.cells.size(); slot-- > 0;)
        {
            const auto& cell = initial.cells[slot];
            const auto voxel = initial.locations[slot].diffusion_voxel;
            auto& member = members[slot];
            member = {gpu_no_contact, gpu_no_contact, -1};
            if (!cell.active || cell.outside || voxel < 0)
                continue;
            const auto next = diffusion_heads[voxel];
            member = {next, gpu_no_contact, voxel};
            if (next != gpu_no_contact)
                members[next].previous = static_cast<unsigned int>(slot);
            diffusion_heads[voxel] = static_cast<unsigned int>(slot);
        }
        p->diffusion_heads.upload(diffusion_heads);
        p->diffusion_members.upload(members);
    }
    if (!initial.conserved_custom.empty())
    {
        p->custom_values.reserve(static_cast<std::size_t>(capacity) * initial.conserved_custom.size(), false);
        p->custom_values.upload(initial.custom_values);
    }
    p->view = {p->cells.data, p->locations.data, p->heads.data, p->tails.data, p->members.data,
        p->diffusion_heads.data, p->diffusion_members.data,
        p->control.data, p->spring_counts.data, p->spring_targets.data, p->attacks.data, initial.spring_degree,
        p->custom_values.data, p->custom_defaults.upload(initial.custom_defaults),
        p->conserved_custom.upload(initial.conserved_custom), static_cast<unsigned int>(initial.conserved_custom.size()),
        p->types.upload(initial.types),
        p->substrates.upload(initial.substrates),
        initial.interactions_enabled ? p->interaction_rates.upload(initial.interaction_rates) : nullptr,
        p->types_count, p->chemotaxis.upload(initial.chemotaxis),
        initial.transformations_enabled ? p->transformations.upload(initial.transformations) : nullptr,
        initial.asymmetric_enabled ? p->asymmetric_probabilities.upload(initial.asymmetric_probabilities) : nullptr,
        p->rules.upload(initial.rules), p->signals.upload(initial.signals), p->phases.upload(initial.phases),
        p->links.upload(initial.links), field->p.ns, capacity, initial.seed};
    p->affinities.upload(initial.affinities);
    p->voxel_reach.upload(initial.voxel_reach);
    p->centers.upload(initial.topology.centers);
    p->neighbor_offsets.upload(initial.topology.offsets);
    p->neighbors.upload(initial.topology.voxels);
    p->moved_slots.reserve(capacity, false);
    p->moved_count.reserve(1, false);
    p->pairs.reserve(capacity, false);
    p->forces.reserve(capacity, false);
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, p->select_bytes, thrust::make_counting_iterator(0u),
        p->moved_slots.data, p->moved_count.data, capacity, resident_moved_voxel{p->view}));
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
    p->select_scratch.reserve(std::max({p->select_bytes, p->interaction_sort_bytes, p->interaction_select_bytes}), false);
    if (generated)
    {
        device_buffer<resident_cell> seeds;
        const auto* templates = seeds.upload(initial.seed_types);
        resident_generate_cells<<<resident_blocks(count), resident_block>>>(
            p->view, p->motion, templates, initial.generated_per_type, p->voxel_reach.data);
        CUDA_CHECK(cudaGetLastError());
        resident_order_initial_bins<<<resident_blocks(p->mechanics_voxels), resident_block>>>(
            p->mechanics_voxels, p->heads.data, p->tails.data, p->members.data);
        CUDA_CHECK(cudaGetLastError());
        resident_order_initial_bins<<<resident_blocks(field->p.nv), resident_block>>>(
            field->p.nv, p->diffusion_heads.data, nullptr, p->diffusion_members.data);
        CUDA_CHECK(cudaGetLastError());
    }
    return p.release();
}

void gpu_resident_cells_free(gpu_resident_cells* cells)
{
    delete cells;
}

void gpu_resident_cells_step(gpu_resident_cells* population, double diffusion_dt, double phenotype_dt,
                             double mechanics_dt)
{
    auto& p = *population;
    auto& field = *p.field;
    enqueue_3D_LOD(&field);
    const auto blocks = resident_blocks(p.view.capacity);
    const auto secretion_work = static_cast<std::size_t>(p.view.capacity) * field.p.ns;
    resident_secretion<<<resident_blocks(secretion_work), resident_block>>>(
        p.view, field.d_soa, field.p.nv, diffusion_dt, p.voxel_volume);
    CUDA_CHECK(cudaGetLastError());
    if (phenotype_dt > 0.0)
    {
        ++p.phenotype_epoch;
        resident_phenotype<<<blocks, resident_block>>>(p.view, field.d_soa, field.p.nv, phenotype_dt, p.phenotype_epoch);
        CUDA_CHECK(cudaGetLastError());
        resident_commit_population<<<1, 32>>>(p.view, p.motion, p.phenotype_epoch, true, p.moved_slots.data);
        CUDA_CHECK(cudaGetLastError());
    }
    if (mechanics_dt > 0.0)
    {
        auto motion = p.motion;
        if (p.mechanics_epoch++ == 0)
        {
            p.motion.current_scale = 1.5 * mechanics_dt;
            p.motion.previous_scale = -0.5 * mechanics_dt;
            motion = p.motion;
        }
        const resident_contact_geometry contacts{p.contact_locations.data, p.contact_members.data,
            p.contact_heads.data, p.contact_population.data, p.mechanics_voxels};
        resident_pack_mechanics<<<blocks, resident_block>>>(p.view, p.pairs.data, p.voxel_reach.data, contacts);
        CUDA_CHECK(cudaGetLastError());
        const pair_view view{p.motion.mechanics_grid, p.pairs.data, p.locations.data, p.centers.data, p.voxel_reach.data,
            nullptr, nullptr, p.neighbor_offsets.data, p.neighbors.data, p.affinities.data, nullptr,
            p.types_count, p.heads.data, p.members.data};
        const bool interactions = p.interaction_events.data != nullptr;
        if (interactions)
            CUDA_CHECK(cudaMemsetAsync(p.interaction_claims.data, 0xff,
                p.view.capacity * sizeof(unsigned long long)));
        resident_mechanics<<<blocks, resident_block>>>(p.view, view, p.forces.data, field.d_soa, field.p.nx, field.p.ny,
            field.p.nz, field.p.nv, p.spacing, mechanics_dt, p.mechanics_epoch,
            p.interaction_events.data, p.interaction_claims.data, p.interaction_keys.data);
        CUDA_CHECK(cudaGetLastError());
        if (p.automated_springs && p.view.spring_degree)
        {
            resident_propose_detachment<<<blocks, resident_block>>>(p.view, p.detachments.data, mechanics_dt, p.mechanics_epoch);
            CUDA_CHECK(cudaGetLastError());
            resident_commit_springs<<<1, 1>>>(p.view, view, p.forces.data, p.detachments.data,
                mechanics_dt, p.mechanics_epoch);
            CUDA_CHECK(cudaGetLastError());
            resident_spring_forces<<<blocks, resident_block>>>(p.view, view, p.forces.data);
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
                    p.interaction_claims.data, p.interaction_events.data, mechanics_dt, p.mechanics_epoch, p.moved_slots.data);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        resident_move<<<blocks, resident_block>>>(p.view, p.forces.data, motion, p.automated_springs && p.view.spring_degree);
        CUDA_CHECK(cudaGetLastError());
        if (interactions)
        {
            resident_commit_population<<<1, 32>>>(p.view, p.motion, p.mechanics_epoch, false, p.moved_slots.data,
                p.interaction_select_bytes ? p.moved_count.data : nullptr);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cub::DeviceSelect::If(p.select_scratch.data, p.select_bytes, thrust::make_counting_iterator(0u),
            p.moved_slots.data, p.moved_count.data, p.view.capacity, resident_moved_voxel{p.view}));
        resident_commit_moved_bins<<<1, 64>>>(p.view, p.moved_slots.data, p.moved_count.data);
        CUDA_CHECK(cudaGetLastError());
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

static __global__ void capture_resident_contact_ids(const gpu_pair_cell* pairs,
                                                     unsigned int* ids, unsigned int active)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < active)
        ids[row] = static_cast<unsigned int>(pairs[row].id);
}

void gpu_resident_cells_snapshot(gpu_resident_cells* population, resident_snapshot& snapshot)
{
    auto& p = *population;
    const auto count = gpu_resident_cells_count(&p);
    snapshot.cells.resize(count);
    snapshot.locations.resize(count);
    p.cells.download(snapshot.cells);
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

    // Pair inputs and force results hold the last mechanics pass. Rows may
    // have been appended or removed in a later phenotype-only step.
    std::vector<unsigned int> contact_count(1);
    p.contact_population.download(contact_count);
    const auto previous_count = contact_count.front();
    std::vector<gpu_pair_result> forces(previous_count);
    p.forces.download(forces);
    snapshot.contact_offsets.assign(previous_count + 1, 0);
    for (unsigned int row = 0; row < previous_count; ++row)
    {
        const auto end = static_cast<std::uint64_t>(snapshot.contact_offsets[row]) + forces[row].contacts;
        if (end > std::numeric_limits<unsigned int>::max())
            throw std::length_error("Too many contacts in resident CUDA snapshot");
        snapshot.contact_offsets[row + 1] = static_cast<unsigned int>(end);
    }
    snapshot.contacts.resize(snapshot.contact_offsets.back());
    if (snapshot.contacts.empty())
        return;
    capture_resident_contact_ids<<<resident_blocks(previous_count), resident_block>>>(p.pairs.data,
        p.contact_ids.data, previous_count);
    CUDA_CHECK(cudaGetLastError());
    auto& field = *p.field;
    const auto* offsets = field.pair_contact_offsets.upload(snapshot.contact_offsets);
    field.pair_contacts.reserve(snapshot.contacts.size());
    const pair_view view{p.motion.mechanics_grid, p.pairs.data, p.contact_locations.data, p.centers.data,
        p.voxel_reach.data, nullptr, nullptr, p.neighbor_offsets.data, p.neighbors.data, p.affinities.data, nullptr,
        p.types_count, p.contact_heads.data, p.contact_members.data};
    write_pair_contacts<<<resident_blocks(previous_count), resident_block>>>(view, p.forces.data,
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
