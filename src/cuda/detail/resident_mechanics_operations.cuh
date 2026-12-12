// Private CUDA implementation detail. Included in the runtime translation unit.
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
