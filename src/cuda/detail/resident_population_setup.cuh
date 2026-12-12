// Private CUDA implementation detail. Included in the runtime translation unit.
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
