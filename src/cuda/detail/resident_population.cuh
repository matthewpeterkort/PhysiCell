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

static bool resident_configure_mechanics_bins(gpu_motion_grid& grid, bool linked, unsigned int bin_width)
{
    if (linked || bin_width == 30)
        return false;
    const double spacing = static_cast<double>(bin_width);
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
    const std::string_view mode = configured;
    if (mode != "dense" && mode != "spatial" && mode != "slab")
        throw std::invalid_argument("options.gpu_mechanics_work must be dense, spatial, or slab");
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
    p->report_phase_times = initial.report_phase_times;
    p->automated_springs = initial.springs_enabled && (initial.attacks_enabled ||
        std::any_of(initial.types.begin(), initial.types.end(), [](const resident_type& type) {
            return type.attachment_limit != 0 && type.attach_rate > 0.0;
        }));
    const auto spring_degree = (p->automated_springs || initial.attacks_enabled) ? initial.spring_degree : 0u;
    // Contact events and spring limits observe the old bucket traversal order.
    const bool linked_mechanics = initial.interactions_enabled || (initial.springs_enabled && initial.spring_degree);
    p->implicit_mechanics_bins = resident_configure_mechanics_bins(
        p->motion.mechanics_grid, linked_mechanics, initial.mechanics_bin_width);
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
            if (population.report_phase_times)
                std::clog << "Mechanics slab plan fell back to full position view\n";
            return;
        }
        plan.push_back({first, center, offsets[end], last});
        start = end;
    }
    if (population.report_phase_times)
        std::clog << "Mechanics slab plan uses " << plan.size() << " windows for " << layers << " layers\n";
}
