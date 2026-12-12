// Private CUDA implementation detail. Included in the runtime translation unit.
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
