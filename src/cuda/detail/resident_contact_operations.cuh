// Private CUDA implementation detail. Included in the runtime translation unit.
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
