
struct secretion_layout
{
    std::size_t base_rows = 0;
    std::vector<unsigned int> overridden_voxels;
    std::vector<unsigned int> changed_voxels;
    std::vector<std::uint64_t> replacement_keys;
};

enum class secretion_layout_update { reuse, rebuild, patch };

static secretion_layout_update prepare_secretion_layout(secretion_layout& layout,
    const gpu_secretion_batch& batch, bool layout_changed, bool force_rebuild,
    gpu_telemetry& telemetry)
{
    if (!layout_changed && !force_rebuild)
        return secretion_layout_update::reuse;

    const auto rebuild = [&] {
        layout.base_rows = batch.keys.size();
        layout.overridden_voxels.clear();
        layout.changed_voxels.clear();
        layout.replacement_keys.clear();
        ++telemetry.secretion_rebuilds;
        return secretion_layout_update::rebuild;
    };
    if (force_rebuild || batch.rebuild_layout || batch.changed_voxels.empty())
        return rebuild();

    const auto limit = gpu_secretion_patch_limit(batch.keys.size());
    auto& changed = layout.changed_voxels;
    changed = batch.changed_voxels;
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    const auto& previous = layout.overridden_voxels;
    std::vector<unsigned int> overridden;
    overridden.reserve(changed.size() + previous.size());
    std::set_union(changed.begin(), changed.end(), previous.begin(), previous.end(),
                   std::back_inserter(overridden));
    if (overridden.size() > limit)
        return rebuild();

    auto& replacement = layout.replacement_keys;
    replacement.clear();
    for (const auto key : batch.keys)
    {
        const auto voxel = static_cast<unsigned int>(key >> 32);
        if (!std::binary_search(overridden.begin(), overridden.end(), voxel))
            continue;
        if (replacement.size() == limit)
            return rebuild();
        replacement.push_back(key);
    }
    std::sort(replacement.begin(), replacement.end());
    layout.overridden_voxels.swap(overridden);
    ++telemetry.secretion_patches;
    return secretion_layout_update::patch;
}

static bool motion_keys_match(const gpu_pair_batch* owner, std::size_t epoch,
                              const gpu_pair_batch* motion, const std::vector<std::uint64_t>& keys)
{
    if (!motion || motion != owner || motion->motion_epoch != epoch || motion->motion_outputs.size() < keys.size())
        return false;
    // A dense secretion row can reuse the device voxel only when it matches the
    // host's final placement and eligibility order after events and compaction.
    for (std::size_t row = 0; row < keys.size(); ++row)
    {
        const auto voxel = motion->motion_outputs[row].diffusion_voxel;
        if (voxel < 0 || keys[row] != gpu_secretion_key(static_cast<unsigned int>(voxel), static_cast<unsigned int>(row)))
            return false;
    }
    return true;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double axis_gradient(const double* center, unsigned int coordinate, unsigned int extent,
                             std::ptrdiff_t stride, double spacing)
{
    const bool low = coordinate == 0;
    const bool high = coordinate == extent - 1;
    const double scale = 1.0 / ((low || high) ? spacing : (2.0 * spacing));
    return (center[high ? 0 : stride] - center[low ? 0 : -stride]) * scale;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void sample_gradient(const double* field, unsigned int nx, unsigned int ny, unsigned int nz,
                            unsigned int nv, unsigned int voxel, unsigned int substrate,
                            gpu_gradient_spacing spacing, double* values)
{
    const auto plane = static_cast<std::size_t>(nx) * ny;
    const auto* center = field + static_cast<std::size_t>(substrate) * nv + voxel;
    values[0] = axis_gradient(center, voxel % nx, nx, 1, spacing.dx);
    values[1] = axis_gradient(center, (voxel / nx) % ny, ny, nx, spacing.dy);
    values[2] = axis_gradient(center, voxel / plane, nz, plane, spacing.dz);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void normalize_motility(double (&vector)[3])
{
    double squared = 1e-32;
    for (const double v : vector)
        squared += v * v;
    const double magnitude = sqrt(squared);
    for (double& v : vector)
        v = magnitude <= 1e-16 ? 0.0 : v / magnitude;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static std::uint64_t mix_random_bits(std::uint64_t value)
{
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double cell_random(unsigned int seed, std::uint64_t step, unsigned int cell,
                          unsigned int purpose, unsigned int draw)
{
    const auto seed_cell = (static_cast<std::uint64_t>(seed) << 32) | cell;
    const auto purpose_draw = (static_cast<std::uint64_t>(purpose) << 32) | draw;
    const auto stream = mix_random_bits(seed_cell + 0x9e3779b97f4a7c15ULL);
    const auto phase = mix_random_bits(step + 0x632be59bd9b4e019ULL);
    return static_cast<double>(mix_random_bits(stream ^ phase ^ purpose_draw) >> 11) *
           (1.0 / 9007199254740992.0);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void random_unit_direction(double z_draw, double angle_draw, bool flat, double (&direction)[3])
{
    constexpr double two_pi = 6.283185307179586476925286766559;
    const auto z = flat ? 0.0 : 2.0 * z_draw - 1.0;
    const auto theta = two_pi * angle_draw;
    const auto radius = sqrt(1.0 - z * z);
    direction[0] = radius * cos(theta);
    direction[1] = radius * sin(theta);
    direction[2] = z;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_division_output compute_division_displacement(const gpu_division_input& input,
                                                          unsigned int seed, std::uint64_t step)
{
    gpu_division_output result{};
    random_unit_direction(cell_random(seed, step, input.id, 11, 0),
                           cell_random(seed, step, input.id, 11, 1), false, result.displacement);
    const auto& orientation = input.orientation;
    const auto& draw = result.displacement;
    const auto projection = input.polarity * (draw[0] * orientation[0] + draw[1] * orientation[1] +
                                               draw[2] * orientation[2]);
    for (int axis = 0; axis < 3; ++axis)
        result.displacement[axis] = (draw[axis] - projection * orientation[axis]) * input.radius;
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void compute_motility(const double* field, unsigned int nx, unsigned int ny, unsigned int nz,
                             unsigned int nv, gpu_gradient_spacing spacing,
                             const gpu_motility_input& input, const double* weights,
                             gpu_motility_output& output, gpu_motility_random random)
{
    double generated[3];
    const double* random_direction;
    if (random.enabled)
    {
        constexpr unsigned int motility_purpose = 1;
        const auto& draw = input.draw;
        const auto uniform = [&](unsigned int index) {
            return cell_random(random.seed, random.step, draw.cell_id, motility_purpose, index);
        };
        if (!(uniform(0) < random.dt / draw.persistence_time || draw.persistence_time < random.dt))
        {
            output = {};
            return;
        }
        random_unit_direction(uniform(1), uniform(2), draw.restrict_to_2D, generated);
        random_direction = generated;
    }
    else
        random_direction = input.random_direction;
    output.redrawn = true;
    auto& direction = output.bias_direction;
    if (input.mode == gpu_motility_bias::none)
    {
        for (int axis = 0; axis < 3; ++axis)
            direction[axis] = input.bias_direction[axis];
    }
    else if (input.mode == gpu_motility_bias::single)
    {
        sample_gradient(field, nx, ny, nz, nv, input.voxel, input.substrate, spacing, direction);
        for (double& v : direction)
            v *= input.direction;
        normalize_motility(direction);
    }
    else
    {
        for (double& v : direction)
            v = 0.0;
        for (unsigned int s = 0; s < input.weight_count; ++s)
        {
            double gradient[3];
            sample_gradient(field, nx, ny, nz, nv, input.voxel, s, spacing, gradient);
            if (input.mode == gpu_motility_bias::normalized_weighted)
                normalize_motility(gradient);
            for (int axis = 0; axis < 3; ++axis)
                direction[axis] += weights[input.weight_offset + s] * gradient[axis];
        }
        normalize_motility(direction);
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        output.velocity[axis] = input.bias * direction[axis];
        output.velocity[axis] += (1.0 - input.bias) * random_direction[axis];
    }
    normalize_motility(output.velocity);
    for (double& v : output.velocity)
        v *= input.speed;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static int motion_voxel(const gpu_motion_grid& grid, const double (&position)[3])
{
    unsigned int coordinates[3];
    for (int axis = 0; axis < 3; ++axis)
    {
        if (!(position[axis] >= grid.minimum[axis] && position[axis] <= grid.maximum[axis]))
            return -1;
        const auto coordinate = floor((position[axis] - grid.minimum[axis]) / grid.spacing[axis]);
        coordinates[axis] = coordinate >= grid.extent[axis]
            ? grid.extent[axis] - 1 : static_cast<unsigned int>(coordinate);
    }
    return static_cast<int>((coordinates[2] * grid.extent[1] + coordinates[1]) *
                            grid.extent[0] + coordinates[0]);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void integrate_motion(const gpu_motion_step& step, gpu_motion_row& row)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        row.position[axis] += step.current_scale * row.velocity[axis];
        row.position[axis] += step.previous_scale * row.previous_velocity[axis];
    }
    row.mechanics_voxel = motion_voxel(step.mechanics_grid, row.position);
    row.diffusion_voxel = motion_voxel(step.diffusion_grid, row.position);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_cell_location integrate_pair_motion(const gpu_motion_step& step, const gpu_pair_cell& cell,
                                                    const gpu_cell_location& position, const gpu_pair_result& pair,
                                                    const gpu_pair_motion_input& input, bool velocity_includes_motility)
{
    gpu_motion_row row{};
    for (int axis = 0; axis < 3; ++axis)
    {
        row.position[axis] = position.position[axis];
        row.velocity[axis] = velocity_includes_motility ? pair.velocity[axis]
            : cell.evaluate ? pair.velocity[axis] + input.motility[axis] : cell.velocity[axis];
        row.previous_velocity[axis] = input.previous_velocity[axis];
    }
    integrate_motion(step, row);
    return {{row.position[0], row.position[1], row.position[2]}, row.mechanics_voxel, row.diffusion_voxel};
}

bool gpu_pair_batch::append_affinity_override(std::size_t slot, const std::vector<double>& cell_affinities)
{
    if (types == 0 || cell_affinities.size() < types || cells[slot].type < 0 ||
        static_cast<unsigned int>(cells[slot].type) >= types)
        return false;

    const auto offset = static_cast<std::size_t>(cells[slot].type) * types;
    if (std::memcmp(affinities.data() + offset, cell_affinities.data(), types * sizeof(double)) == 0)
        return true;
    const auto row = affinities.size() / types;
    if (row >= std::numeric_limits<unsigned int>::max())
        return false;
    if (affinity_overrides.empty())
        affinity_overrides.resize(cells.size(), 0);
    affinity_overrides[slot] = static_cast<unsigned int>(row) + 1;
    affinities.insert(affinities.end(), cell_affinities.begin(), cell_affinities.begin() + types);
    return true;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_phenotype_output update_phenotype_values(const gpu_phenotype_input& input, double dt)
{
    gpu_phenotype_output result{};
    result.fluid = input.fluid + dt * input.fluid_rate * (input.target_fluid * input.total - input.fluid);
    if (result.fluid < 0.0)
        result.fluid = 0.0;
    result.nuclear_fluid = (input.nuclear / (input.total + 1e-16)) * result.fluid;
    result.cytoplasmic_fluid = result.fluid - result.nuclear_fluid;
    result.nuclear_solid = input.nuclear_solid + dt * input.nuclear_rate * (input.target_nuclear - input.nuclear_solid);
    if (result.nuclear_solid < 0.0)
        result.nuclear_solid = 0.0;
    result.target_cytoplasmic = input.target_ratio * input.target_nuclear;
    result.cytoplasmic_solid = input.cytoplasmic_solid +
        dt * input.cytoplasmic_rate * (result.target_cytoplasmic - input.cytoplasmic_solid);
    if (result.cytoplasmic_solid < 0.0)
        result.cytoplasmic_solid = 0.0;
    result.nuclear = result.nuclear_solid + result.nuclear_fluid;
    result.cytoplasmic = result.cytoplasmic_solid + result.cytoplasmic_fluid;
    result.calcified = input.calcified + dt * input.calcification_rate * (1.0 - input.calcified);
    result.total = result.cytoplasmic + result.nuclear;
    result.fluid_fraction = result.fluid / (1e-16 + result.total);
    constexpr double four_thirds_pi = 4.188790204786391;
    constexpr double one_third = 0.333333333333333333333333333333333333333;
    result.radius = pow(result.total / four_thirds_pi, one_third);
    result.nuclear_radius = pow(result.nuclear / four_thirds_pi, one_third);
    result.surface_area = (result.total / result.radius) * 3.0;
    result.damage = input.damage;
    if (input.damage_rate > 1e-8 || input.repair_rate > 1e-8)
        result.damage = (result.damage + dt * input.damage_rate) / (1.0 + dt * input.repair_rate);
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static int select_transformation(const gpu_transformation_cell& cell, const double* rates,
                                 double dt, unsigned int seed, std::uint64_t step)
{
    for (auto rate = cell.first_rate; rate < cell.end_rate; ++rate)
    {
        const auto type = rate - cell.first_rate;
        if (cell_random(seed, step, cell.id, 8, type) <= rates[rate] * dt)
            return static_cast<int>(type);
    }
    return -1;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_lifecycle_result evaluate_lifecycle(const gpu_lifecycle_cell& cell, const gpu_cycle_link* links,
                                               const gpu_death_choice* deaths, double dt, unsigned int seed,
                                               std::uint64_t step)
{
    auto phase = cell.current_phase;
    auto rupture = cell.rupture_volume;
    gpu_lifecycle_result result{0.0, -1, -1, false, false};
    for (auto i = cell.first_death; i < cell.end_death; ++i)
    {
        const auto model = i - cell.first_death;
        if (cell_random(seed, step, cell.id, 2, model) < deaths[i].rate * dt)
        {
            result.death_model = static_cast<int>(model);
            phase = deaths[i].initial_phase;
            rupture = cell.total_volume * deaths[i].relative_rupture;
            break;
        }
    }
    result.elapsed = phase.elapsed + dt;
    for (auto i = phase.first_link; i < phase.end_link; ++i)
    {
        const auto& link = links[i];
        if (link.waits_for_rupture && cell.total_volume < rupture)
            continue;
        const auto transition = link.fixed_duration
            ? result.elapsed > (1.0 / link.rate) - 0.5 * dt
            : cell_random(seed, step, cell.id, 3, i - phase.first_link) < link.rate * dt;
        if (!transition)
            continue;
        result.divide = phase.divide;
        result.remove = phase.remove;
        if (!result.remove)
        {
            result.destination = link.destination;
            result.elapsed = 0.0;
        }
        break;
    }
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_interaction_result propose_interactions(unsigned int slot, const gpu_interaction_cell* cells,
                                                   const gpu_interaction_rates* rates, unsigned int types,
                                                   const unsigned int* offsets, const unsigned int* contacts,
                                                   double dt, unsigned int seed, std::uint64_t step)
{
    const auto& actor = cells[slot];
    gpu_interaction_result result{gpu_no_contact, gpu_no_contact, gpu_no_contact, false};
    if (!actor.eligible || actor.death != gpu_contact_death::live)
        return result;
    result.attack = actor.attack_target;
    const auto first = offsets ? offsets[slot] : 0;
    const auto end = offsets ? offsets[slot + 1] : 0;
    for (auto edge = first; edge < end; ++edge)
    {
        const auto target_slot = contacts[edge];
        const auto& target = cells[target_slot];
        if (target.volume < 1e-15)
            break;
        const auto draw = edge - first;
        const auto& rate = rates[static_cast<std::size_t>(slot) * types + target.type];
        auto phagocytosis = rate.phagocytosis;
        if (target.death == gpu_contact_death::apoptotic)
            phagocytosis = actor.apoptotic_phagocytosis;
        else if (target.death == gpu_contact_death::necrotic)
            phagocytosis = actor.necrotic_phagocytosis;
        else if (target.death == gpu_contact_death::other)
            phagocytosis = actor.other_phagocytosis;
        if (result.ingest == gpu_no_contact && cell_random(seed, step, actor.id, 4, draw) < phagocytosis * dt)
            result.ingest = target_slot;
        if (target.death != gpu_contact_death::live)
            continue;

        const auto immunogenicity = rates[static_cast<std::size_t>(target_slot) * types + actor.type].immunogenicity;
        if (result.attack == gpu_no_contact &&
            cell_random(seed, step, actor.id, 5, draw) < rate.attack * immunogenicity * dt)
            result.attack = target_slot;
        if (result.fuse == gpu_no_contact && cell_random(seed, step, actor.id, 6, draw) < rate.fusion * dt)
            result.fuse = target_slot;
    }
    if (result.attack != gpu_no_contact)
        result.stop_attack = cells[result.attack].death != gpu_contact_death::live ||
            cell_random(seed, step, actor.id, 7, 0) < dt / (1e-15 + actor.attack_duration);
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static unsigned long long claim_key(unsigned int id, bool fusion)
{
    return 2ULL * id + static_cast<unsigned int>(fusion);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void filter_interaction_claims(gpu_interaction_result& result, unsigned int id,
                                       const unsigned long long* claimed)
{
    if (result.ingest != gpu_no_contact && claimed[result.ingest] != claim_key(id, false))
        result.ingest = gpu_no_contact;
    if (result.fuse != gpu_no_contact && claimed[result.fuse] != claim_key(id, true))
        result.fuse = gpu_no_contact;
}

struct mechanics_membership_link
{
    unsigned int next, previous;
    int voxel;
};

struct spatial_xyz
{
    double position[3];
};

struct type_pair_strength
{
    double repulsion, adhesion;
};

template<class Cell, class Position = gpu_cell_location, class Reach = double>
struct pair_geometry
{
    gpu_motion_grid domain;
    const Cell* cells;
    const Position* positions;
    const gpu_pair_voxel_center* centers;
    const Reach* voxel_reach;
    const unsigned int *voxel_offsets, *voxel_cells, *neighbor_offsets, *neighboring_voxels;
    const double* affinities;
    const unsigned int* affinity_overrides;
    unsigned int types;
    const unsigned int* voxel_heads;
    const mechanics_membership_link* linked_members;
    const Reach* maximum_extent = nullptr;
    const resident_type* mechanical_types = nullptr;
    const type_pair_strength* type_pair_strengths = nullptr;
    unsigned int geometry_base = 0; // First sorted row stored in both geometry arrays.
};

using pair_view = pair_geometry<gpu_pair_cell>;

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static bool pair_neighbor_voxel(const gpu_cell_location& position, double reach,
                                const gpu_pair_voxel_center& home, const gpu_pair_voxel_center& other,
                                double other_reach)
{
    double squared = 0.0;
    double delta = 0.0;
    int dimensions = 0;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (home.center[axis] == other.center[axis])
            continue;
        delta = position.position[axis] - 0.5 * (home.center[axis] + other.center[axis]);
        squared += delta * delta;
        ++dimensions;
    }
    const double limit = reach + other_reach;
    return dimensions == 1 ? !(fabs(delta) > limit) : !(squared > limit * limit);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void apply_domain_wall(const gpu_motion_grid& domain, const double* position,
                              double radius, gpu_pair_result& result)
{
    double distance = 9e99;
    int face = -1;
    for (int axis = 0; axis < 3; ++axis)
    {
        const double lower = position[axis] - domain.minimum[axis];
        const double upper = domain.maximum[axis] - position[axis];
        if (lower < distance)
        {
            distance = lower;
            face = 2 * axis;
        }
        if (upper < distance)
        {
            distance = upper;
            face = 2 * axis + 1;
        }
    }

    const double x = position[0], y = position[1], z = position[2];
    constexpr double tolerance = 1e-7;
    constexpr double one_over_sqrt_3 = 0.57735026919;
    if (fabs(x - y) < tolerance && fabs(y - z) < tolerance && fabs(x - z) < tolerance)
    {
        // Preserve the 3D diagonal direction used by distance_to_domain_edge.
        if (x != 0 && y != 0)
        {
            result.displacement[0] = x > 0 ? -one_over_sqrt_3 : one_over_sqrt_3;
            result.displacement[1] = y > 0 ? -one_over_sqrt_3 : one_over_sqrt_3;
            result.displacement[2] = result.displacement[0];
        }
    }
    else
    {
        for (double& value : result.displacement)
            value = 0.0;
        if (face >= 0)
            result.displacement[face / 2] = face % 2 == 0 ? 1.0 : -1.0;
    }
    if (distance < radius)
    {
        double force = 1.0 - distance / radius;
        force *= force;
        force *= 100.0;
        if (!(fabs(force) < 1e-16))
            for (int axis = 0; axis < 3; ++axis)
                result.velocity[axis] += force * result.displacement[axis];
    }
}

template<class Cell, class Position, class Reach>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double pair_affinity(const pair_geometry<Cell, Position, Reach>& view, unsigned int slot, int target_type)
{
    const auto override_row = view.affinity_overrides ? view.affinity_overrides[slot] : 0;
    const auto row = override_row ? override_row - 1 :
        static_cast<unsigned int>(view.cells[slot - view.geometry_base].type);
    return view.affinities[static_cast<std::size_t>(row) * view.types + target_type];
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void propose_attachments(const pair_view& view, unsigned int slot, const gpu_attachment_rates* rates,
                                const unsigned int* offsets, const unsigned int* contact_offsets,
                                const unsigned int* contacts, unsigned char* attach, unsigned char* detach,
                                double dt, unsigned int seed, std::uint64_t step)
{
    const auto& rate = rates[slot];
    const auto id = static_cast<unsigned int>(view.cells[slot].id);
    for (auto edge = offsets[slot]; edge < offsets[slot + 1]; ++edge)
        detach[edge] = rate.eligible && cell_random(seed, step, id, 9, edge - offsets[slot]) <= rate.detach * dt;
    const auto first = contact_offsets ? contact_offsets[slot] : 0;
    const auto end = contact_offsets ? contact_offsets[slot + 1] : 0;
    for (auto edge = first; edge < end; ++edge)
    {
        const auto affinity = pair_affinity(view, slot, view.cells[contacts[edge]].type);
        attach[edge] = rate.eligible && cell_random(seed, step, id, 10, edge - first) <= rate.attach * dt * affinity;
    }
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_spring_velocity apply_pair_springs(const pair_view& view, unsigned int slot, gpu_pair_result& pair,
                                               const gpu_pair_motion_input& motion, const double* elasticity,
                                               const unsigned int* offsets, const unsigned int* targets)
{
    const auto& cell = view.cells[slot];
    auto& velocity = pair.velocity;
    if (cell.evaluate)
        for (int axis = 0; axis < 3; ++axis)
            velocity[axis] += motion.motility[axis];

    for (auto edge = offsets[slot]; edge < offsets[slot + 1]; ++edge)
    {
        const auto other = targets[edge];
        const auto own = elasticity[slot] * pair_affinity(view, slot, view.cells[other].type);
        const auto their = elasticity[other] * pair_affinity(view, other, cell.type);
        const auto strength = sqrt(own * their);
        for (int axis = 0; axis < 3; ++axis)
        {
            const auto displacement = view.positions[other].position[axis] - view.positions[slot].position[axis];
            velocity[axis] += strength * displacement;
        }
    }
    return {{velocity[0], velocity[1], velocity[2]}};
}

struct ignore_pair_contact
{
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
    __host__ __device__
#endif
    void operator()(unsigned int, unsigned int) const {}
};

template<class Cell>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double pair_cell_reach(const Cell& cell, const resident_type* types)
{
    if constexpr (std::is_same_v<Cell, gpu_pair_cell>)
        return cell.reach;
    else
    {
#if defined(__CUDA_ARCH__)
        return __dmul_rn(cell.radius, types[cell.type].relative_reach);
#else
        return cell.radius * types[cell.type].relative_reach;
#endif
    }
}

template<bool write_contacts, bool compact_ranges = false, class Cell, class Position, class Reach, class Contact>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void visit_pair_bin(const pair_geometry<Cell, Position, Reach>& view, unsigned int i, unsigned int voxel,
                           gpu_pair_result& result, unsigned int* contacts, Contact& contact, unsigned int& count)
{
    const auto& cell = view.cells[i - view.geometry_base];
    const auto& position = view.positions[i - view.geometry_base];
    const bool linked = !compact_ranges && view.linked_members;
    const auto first = linked ? view.voxel_heads[voxel] : view.voxel_offsets[voxel];
    const auto end = linked ? gpu_no_contact : view.voxel_offsets[voxel + 1];
    for (auto j = first; j != end; j = linked ? view.linked_members[j].next : j + 1)
    {
        constexpr bool sorted_geometry = std::is_same_v<Position, spatial_xyz>;
        const auto other_index = sorted_geometry || linked ? j : view.voxel_cells[j];
        if (i == other_index)
            continue;
        const auto& other = view.cells[other_index - view.geometry_base];
        double displacement[3];
        double distance_squared = 0.0;
        for (int axis = 0; axis < 3; ++axis)
        {
            displacement[axis] = position.position[axis] - view.positions[other_index - view.geometry_base].position[axis];
            distance_squared += displacement[axis] * displacement[axis];
            if (!write_contacts)
                result.displacement[axis] = displacement[axis];
        }
        const double reach = pair_cell_reach(cell, view.mechanical_types) + pair_cell_reach(other, view.mechanical_types);
        const double radius = cell.radius + other.radius;
        const auto& own_strength = [&]() -> const auto& {
            if constexpr (std::is_same_v<Cell, gpu_pair_cell>) return cell;
            else return view.mechanical_types[cell.type];
        }();
        const auto& other_strength = [&]() -> const auto& {
            if constexpr (std::is_same_v<Cell, gpu_pair_cell>) return other;
            else return view.mechanical_types[other.type];
        }();
        const auto* type_pairs = view.type_pair_strengths;
        const double repulsion = type_pairs ? 0.0 : own_strength.repulsion * other_strength.repulsion;
        const double limit = radius > reach ? radius : reach;
        if (distance_squared > limit * limit * (1.0 + 1e-12) &&
            repulsion >= 0.0 && repulsion <= 1.7976931348623157e308)
            continue;

        double distance = sqrt(distance_squared);
        if (distance < 0.00001)
            distance = 0.00001;
        const bool adjacent = distance < reach;
        if (write_contacts)
        {
            if (adjacent)
            {
                if (contacts)
                    contacts[count] = sorted_geometry ? view.voxel_cells[other_index] : other_index;
                contact(other_index, count++);
            }
            continue;
        }
        double force = 0.0;
        if (!(distance > radius))
        {
            force = -distance / radius + 1.0;
            force *= force;
            result.pressure += force / 0.027288820670331;
        }
        const auto* strengths = type_pairs ?
            type_pairs + static_cast<std::size_t>(cell.type) * view.types + other.type : nullptr;
        force *= strengths ? strengths->repulsion : sqrt(repulsion);
        if (adjacent)
        {
            double adhesion = -distance / reach + 1.0;
            adhesion *= adhesion;
            if (strengths)
                adhesion *= strengths->adhesion;
            else
            {
                const auto my_affinity = pair_affinity(view, i, other.type);
                const auto their_affinity = pair_affinity(view, other_index, cell.type);
                adhesion *= sqrt((own_strength.adhesion * my_affinity) * (other_strength.adhesion * their_affinity));
            }
            force -= adhesion;
            contact(other_index, count++);
        }
        if (fabs(force) < 1e-16)
            continue;
        force /= distance;
        for (int axis = 0; axis < 3; ++axis)
            result.velocity[axis] += displacement[axis] * force;
    }
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static unsigned int clamped_bin(double coordinate, unsigned int extent)
{
    return static_cast<unsigned int>(fmin(fmax(floor(coordinate), 0.0), extent - 1.0));
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double bin_axis_distance_squared(double origin, double spacing, unsigned int bin)
{
    const auto lower = bin * spacing;
    const auto delta = fmax(0.0, fmax(lower - origin, origin - (lower + spacing)));
    return delta * delta;
}

template<bool write_contacts, class Cell, class Position, class Reach, class Contact>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static unsigned int visit_implicit_bins(const pair_geometry<Cell, Position, Reach>& view, unsigned int i,
    gpu_pair_result& result, unsigned int* contacts, Contact& contact)
{
    const auto& cell = view.cells[i - view.geometry_base];
    const auto& grid = view.domain;
    const auto extent = fmax(cell.radius, pair_cell_reach(cell, view.mechanical_types));
    const auto reach = extent + *view.maximum_extent;
    double origin[3];
    unsigned int lower[3], upper[3];
    for (int axis = 0; axis < 3; ++axis)
    {
        origin[axis] = view.positions[i - view.geometry_base].position[axis] - grid.minimum[axis];
        lower[axis] = clamped_bin((origin[axis] - reach) / grid.spacing[axis], grid.extent[axis]);
        upper[axis] = clamped_bin((origin[axis] + reach) / grid.spacing[axis], grid.extent[axis]);
    }
    const auto tiles_x = (grid.extent[0] + 1) / 2;
    const auto tiles_y = (grid.extent[1] + 1) / 2;
    unsigned int count = 0;
    for (auto z = lower[2]; z <= upper[2]; ++z)
    {
        const auto dz2 = bin_axis_distance_squared(origin[2], grid.spacing[2], z);
        for (auto y = lower[1]; y <= upper[1]; ++y)
        {
            const auto dyz2 = dz2 + bin_axis_distance_squared(origin[1], grid.spacing[1], y);
            const auto offset = (z * grid.extent[1] + y) * grid.extent[0];
            const auto tile_offset = ((z / 2) * tiles_y + y / 2) * tiles_x;
            for (auto x = lower[0]; x <= upper[0]; ++x)
            {
                const auto voxel = offset + x;
                if (view.voxel_offsets[voxel] == view.voxel_offsets[voxel + 1])
                    continue;
                auto extent_row = voxel;
                // The compact path stores one conservative extent per 2×2×2 bins.
                if constexpr (std::is_same_v<Reach, float>)
                    extent_row = tile_offset + x / 2;
                const auto limit = extent + view.voxel_reach[extent_row];
                const auto distance2 = dyz2 + bin_axis_distance_squared(origin[0], grid.spacing[0], x);
                if (distance2 <= limit * limit * (1.0 + 1e-12))
                    visit_pair_bin<write_contacts, true>(view, i, voxel, result, contacts, contact, count);
            }
        }
    }
    return count;
}

template<bool write_contacts, bool implicit_bins = false, class Cell, class Position, class Reach, class Contact = ignore_pair_contact>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void visit_pairs(const pair_geometry<Cell, Position, Reach>& view, unsigned int i, gpu_pair_result& result, unsigned int* contacts,
                        Contact contact = {})
{
    const auto& cell = view.cells[i - view.geometry_base];
    if constexpr (!write_contacts)
    {
        result = {};
        if constexpr (std::is_same_v<Cell, gpu_pair_cell>)
            for (int axis = 0; axis < 3; ++axis)
            {
                result.velocity[axis] = cell.velocity[axis];
                result.displacement[axis] = cell.displacement[axis];
            }
    }
    if (!cell.evaluate)
        return;
    const auto& position = view.positions[i - view.geometry_base];
    if (!write_contacts && cell.domain_wall)
        apply_domain_wall(view.domain, position.position, cell.radius, result);

    if constexpr (implicit_bins)
    {
        const auto count = visit_implicit_bins<write_contacts>(view, i, result, contacts, contact);
        if (!write_contacts)
            result.contacts = count;
    }
    else
    {
        unsigned int count = 0;
        const auto home = static_cast<unsigned int>(position.mechanics_voxel);
        const auto local_extent = view.maximum_extent ? fmax(cell.radius, pair_cell_reach(cell, view.mechanical_types)) : pair_cell_reach(cell, view.mechanical_types);
        for (auto bin = view.neighbor_offsets[home]; bin < view.neighbor_offsets[home + 1]; ++bin)
        {
            const auto voxel = view.neighboring_voxels[bin];
            const bool empty = view.linked_members ? view.voxel_heads[voxel] == gpu_no_contact :
                view.voxel_offsets[voxel] == view.voxel_offsets[voxel + 1];
            if (empty)
                continue;
            if (voxel == home || pair_neighbor_voxel(position, local_extent, view.centers[home], view.centers[voxel],
                                                      view.voxel_reach[voxel]))
                visit_pair_bin<write_contacts>(view, i, voxel, result, contacts, contact, count);
        }
        if (view.maximum_extent)
        {
            const auto search = local_extent + *view.maximum_extent;
            const auto& grid = view.domain;
            if (search > fmin(grid.spacing[0], fmin(grid.spacing[1], grid.spacing[2])))
            {
                const unsigned int home_coordinate[]{
                    home % grid.extent[0],
                    home / grid.extent[0] % grid.extent[1],
                    home / grid.extent[0] / grid.extent[1]};
                unsigned int lower[3], upper[3];
                for (int axis = 0; axis < 3; ++axis)
                {
                    const auto origin = position.position[axis] - grid.minimum[axis];
                    lower[axis] = clamped_bin((origin - search) / grid.spacing[axis], grid.extent[axis]);
                    upper[axis] = clamped_bin((origin + search) / grid.spacing[axis], grid.extent[axis]);
                }
                for (unsigned int x = lower[0]; x <= upper[0]; ++x)
                    for (unsigned int y = lower[1]; y <= upper[1]; ++y)
                        for (unsigned int z = lower[2]; z <= upper[2]; ++z)
                        {
                            if (x + 1 >= home_coordinate[0] && x <= home_coordinate[0] + 1 &&
                                y + 1 >= home_coordinate[1] && y <= home_coordinate[1] + 1 &&
                                z + 1 >= home_coordinate[2] && z <= home_coordinate[2] + 1)
                                continue;
                            const auto voxel = (z * grid.extent[1] + y) * grid.extent[0] + x;
                            const auto bound = local_extent + view.voxel_reach[voxel];
                            double squared = 0.0;
                            for (int axis = 0; axis < 3; ++axis)
                            {
                                const auto delta = fmax(0.0, fabs(position.position[axis] -
                                    view.centers[voxel].center[axis]) - 0.5 * grid.spacing[axis]);
                                squared += delta * delta;
                            }
                            if (squared <= bound * bound * (1.0 + 1e-12))
                                visit_pair_bin<write_contacts>(view, i, voxel, result, contacts, contact, count);
                        }
            }
        }
        if (!write_contacts)
            result.contacts = count;
    }
}

static void prepare_contact_offsets(gpu_pair_batch& batch)
{
    batch.contact_offsets.resize(batch.cells.size() + 1);
    batch.contact_offsets[0] = 0;
    for (std::size_t i = 0; i < batch.results.size(); ++i)
    {
        const auto total = static_cast<unsigned long long>(batch.contact_offsets[i]) + batch.results[i].contacts;
        if (total > 0xffffffffULL)
            throw std::length_error("Too many mechanics contacts for one CUDA batch");
        batch.contact_offsets[i + 1] = static_cast<unsigned int>(total);
    }
    batch.contact_cells.resize(batch.contact_offsets.back());
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double evaluate_density_rule(const double* density, unsigned int voxels,
                                    const gpu_rule_signal* signals, const gpu_rule& rule,
                                    const gpu_rule_job& job)
{
    double up = 0.0, down = 0.0;
    bool applies = false;
    for (auto i = rule.first_signal; i < rule.end_signal; ++i)
    {
        const auto& input = signals[i];
        const bool use_signal = !job.dead || input.applies_to_dead;
        const auto offset = static_cast<std::size_t>(input.substrate) * voxels + job.voxel;
        const double signal = use_signal ? density[offset] / input.scale : 0.0;
        const double term = pow(signal / input.half, input.power);
        if (input.increases)
            up += term;
        else
            down += term;
        applies |= use_signal;
    }
    if (!applies)
        return -9e99;
    const double raised = rule.base + (rule.maximum - rule.base) * (up / (1.0 + up));
    return raised + (rule.minimum - raised) * (down / (1.0 + down));
}
