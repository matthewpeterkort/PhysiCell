// Private CUDA implementation detail. Included in the runtime translation unit.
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
