#pragma once

#include "interactions.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <limits>
#include <type_traits>

namespace BioFVM
{
struct resident_contact_geometry
{
    gpu_cell_location* locations;
    mechanics_membership_link* members;
    unsigned int* heads;
    unsigned int* population;
    unsigned int* ids;
    unsigned int voxels;
};

static __global__ void resident_pack_mechanics(unsigned int first, unsigned int total_blocks,
                                               resident_view view, resident_pair_cell* pairs, double* voxel_reach,
                                               float* block_reach,
                                               resident_contact_geometry contacts,
                                               unsigned int* keys, unsigned int* slots, unsigned int* masks)
{
    const auto block = first + blockIdx.x;
    const auto row = block * blockDim.x + threadIdx.x;
    const auto active = view.control->count;
    const auto voxel = row >= active ? -1 :
        (view.members ? view.members[row].voxel : view.locations[row].mechanics_voxel);
    if (keys && row < view.capacity)
    {
        keys[row] = voxel < 0 ? contacts.voxels : static_cast<unsigned int>(voxel);
        if (slots)
            slots[row] = row;
        if (masks && voxel >= 0)
        {
            const auto bin = static_cast<unsigned int>(voxel);
            resident_set_bits(masks + bin / 32, 1u << (bin % 32), view.distributed);
        }
    }
    if (contacts.population)
    {
        if (row == 0)
            *contacts.population = active;
        if (contacts.heads)
            for (std::size_t voxel = row; voxel < contacts.voxels;
                 voxel += static_cast<std::size_t>(total_blocks) * blockDim.x)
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
    double extent = 0.0;
    if (row < active)
    {
        const auto& cell = view.cells[row];
        const auto& type = view.types[cell.type];
        if (voxel >= 0)
            extent = fmax(cell.radius, cell.radius * type.relative_reach);
        if (pairs)
            pairs[row] = {cell.radius, static_cast<int>(cell.type), cell.movable && !cell.outside, type.wall};
    }
    if (block_reach)
    {
        // Every thread participates, including spare slots. Round the
        // search bound outward and keep actual forces in FP64.
        using Reduction = cub::BlockReduce<float, resident_block>;
        __shared__ typename Reduction::TempStorage scratch;
        const auto maximum = Reduction(scratch).Reduce(__double2float_ru(extent), cuda::maximum<>{});
        if (threadIdx.x == 0)
            block_reach[block] = maximum;
    }
    else if (extent > 0.0)
    {
        auto* reach = reinterpret_cast<unsigned long long*>(voxel_reach + voxel);
        const auto value = static_cast<unsigned long long>(__double_as_longlong(extent));
        if (view.distributed)
            atomicMax_system(reach, value);
        else
            atomicMax(reach, value);
    }
}

template<class Cell>
static __global__ void resident_pack_sorted_geometry(unsigned int first, resident_view view, const unsigned int* rows,
    Cell* pairs, spatial_xyz* positions)
{
    const auto rank = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (rank >= view.control->count)
        return;
    const auto row = rows[rank];
    const auto& xyz = view.locations[row].position;
    positions[rank] = {{xyz[0], xyz[1], xyz[2]}};
    if constexpr (std::is_same_v<Cell, single_type_radius>)
        pairs[rank] = {view.cells[row].radius};
    else
        pairs[rank] = resident_force_input(view, row);
}

static __device__ void resident_integrate_motion(resident_view view, unsigned int row,
    const double* force, gpu_motion_step motion, bool springs)
{
    auto& cell = view.cells[row];
    if (cell.outside || !cell.movable)
        return;
    auto& location = view.locations[row];
    const auto motility = springs ? resident_direction{} : view.motility_or_zero(row);
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto velocity = springs ? force[axis] : force[axis] + motility.axes[axis];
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
    boundaries[z + 1] = geometry.voxel_offsets[geometry.occupied.rank(z * plane)];
    if (z == 0)
    {
        const double halo = ceil(2.0 * *geometry.maximum_extent / grid.spacing[2]) + 1.0;
        boundaries[0] = halo < grid.extent[2] ? static_cast<unsigned int>(halo) : grid.extent[2];
    }
}

struct slot_interval
{
    unsigned int first = 0, end = std::numeric_limits<unsigned int>::max();
    __device__ bool contains(unsigned int slot) const { return slot >= first && slot < end; }
};

static __global__ void resident_stage_slab(unsigned int first, resident_view view, const unsigned int* sorted_slots,
    resident_pair_cell* pairs, spatial_xyz* output, const spatial_xyz* previous,
    resident_slab_rows window, unsigned int previous_first, slot_interval owned = {})
{
    const auto row = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= window.end - window.first)
        return;
    const auto rank = window.first + row;
    const auto slot = sorted_slots[rank];
    if (!owned.contains(slot))
        return;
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

static __device__ void resident_update_motility(resident_view view, unsigned int row,
    const double* density, unsigned int nx, unsigned int ny, unsigned int nz, unsigned int voxels,
    gpu_gradient_spacing spacing, double dt, std::uint64_t epoch)
{
    const auto& cell = view.cells[row];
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
        {
            auto& direction = *view.motility_at(row);
            for (int axis = 0; axis < 3; ++axis)
            {
                if (view.bias_direction)
                    view.bias_direction[row].axes[axis] = motility.bias_direction[axis];
                direction.axes[axis] = motility.velocity[axis];
            }
        }
    }
}

template<bool implicit_bins, class Cell, class Position, class Reach>
static __global__ void resident_mechanics(unsigned int first, resident_view view, pair_geometry<Cell, Position, Reach> pairs,
                                          resident_velocity* velocities, unsigned int* contact_counts,
                                          const double* density, unsigned int nx, unsigned int ny, unsigned int nz,
                                          unsigned int voxels, gpu_gradient_spacing spacing,
                                          double dt, std::uint64_t epoch,
                                          gpu_interaction_result* events, unsigned long long* claims,
                                          std::uint64_t* order, gpu_motion_step motion,
                                          resident_slab_rows slab = {})
{
    auto rank = (first + blockIdx.x) * blockDim.x + threadIdx.x;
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
    if (rank >= view.capacity || (spatial_geometry && rank >= view.control->count))
        return;
    const auto row = spatial_geometry ? pairs.voxel_cells[rank] : rank;
    if (!implicit_bins && order && row < view.capacity)
        order[row] = ~std::uint64_t{0};
    if (row >= view.control->count || view.control->exhausted)
        return;
    const auto geometry_row = spatial_geometry ? rank : row;
    if (!view.cells[row].movable || view.cells[row].outside)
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
    resident_update_motility(view, row, density, nx, ny, nz, voxels, spacing, dt, epoch);
    gpu_pair_result result{};
    if (!implicit_bins && events && cell.death < 0)
    {
        events[row] = {gpu_no_contact, gpu_no_contact, view.attacks ? view.attacks[row].target : gpu_no_contact, false};
        bool blocked = false;
        resident_contact_event contact{view, cell, dt, epoch, events[row], blocked};
        visit_pairs<false, implicit_bins>(pairs, geometry_row, result, nullptr, contact);
        const auto submit = [&](unsigned int target, bool fuse) {
            if (target == gpu_no_contact)
                return;
            const auto key = claim_key(cell.id, fuse);
            if (view.distributed)
                atomicMin_system(claims + target, key);
            else
                atomicMin(claims + target, key);
        };
        submit(contact.event.ingest, false);
        submit(contact.event.fuse, true);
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
    const auto motility = view.motility_or_zero(slot);
    for (int axis = 0; axis < 3; ++axis)
        velocity[axis] += motility.axes[axis];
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

static __global__ void resident_move(unsigned int first, resident_view view, const resident_velocity* velocities,
                                     gpu_motion_step motion, bool springs)
{
    const auto row = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < view.control->count && !view.control->exhausted)
        resident_integrate_motion(view, row, velocities[row].axes, motion, springs);
}
} // namespace BioFVM
