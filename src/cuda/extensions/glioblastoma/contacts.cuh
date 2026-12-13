#pragma once

#include "../../population/mechanics.cuh"
#include "../../population/phenotype.cuh"

namespace BioFVM
{
namespace glioblastoma
{
// A CAR T cell owns at most one link and only tumors accept links. A tumor
// can therefore process both ends of every existing spring independently.
struct contact_events
{
    cell_slot* first_kill;
    // Each tumor heads a list of changed actors. A retained actor points to
    // itself, which cannot occur in a list of distinct actors.
    cell_slot* next;

    __device__ void propose(cell_slot tumor, cell_slot actor, bool distributed) const
    {
        next[actor] = distributed ? atomicExch_system(next + tumor, actor) : atomicExch(next + tumor, actor);
    }

    // Swap-removal makes event order observable in subsequent spring forces.
    // Only actors editing this one tumor need to observe slot order.
    __device__ cell_slot take_first(cell_slot& head) const
    {
        auto first = head;
        auto previous = gpu_no_contact;
        for (auto row = head; next[row] != gpu_no_contact; row = next[row])
        {
            if (next[row] < first)
            {
                first = next[row];
                previous = row;
            }
        }
        if (previous == gpu_no_contact)
            head = next[first];
        else
            next[previous] = next[first];
        return first;
    }
};

static constexpr unsigned int draw_purpose = 14;

static __device__ resident_velocity displacement(resident_view view, cell_slot from, cell_slot to)
{
    resident_velocity delta{};
    for (int axis = 0; axis < 3; ++axis)
        delta.axes[axis] = coordinate_delta(view.locations[to].position[axis], view.locations[from].position[axis]);
    return delta;
}

static __device__ real distance_squared(const resident_velocity& delta)
{
    const auto& d = delta.axes;
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
}

static __device__ real antigen(resident_view view, cell_slot tumor, const glioblastoma_car& car)
{
    return glioblastoma_scalar(view, tumor, car.antigen, car.antigen_default);
}

static __device__ void add_force(resident_view view, resident_velocity* velocities, cell_slot slot,
                                 const resident_velocity& delta)
{
    const auto& cell = view.cells[slot];
    if (!cell.movable || cell.outside)
        return;
    const auto elasticity = view.types[cell.type].elasticity;
    for (int axis = 0; axis < 3; ++axis)
        velocities[slot].axes[axis] += elasticity * delta.axes[axis];
}

static __global__ void resolve_springs(unsigned int first, resident_view view, contact_events events,
    const glioblastoma_car* cars, unsigned int tumor_type, real cutoff_squared, resident_velocity* velocities,
    real dt, std::uint64_t epoch)
{
    const auto tumor = (static_cast<cell_slot>(first) + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tumor >= view.control->count || view.cells[tumor].type != tumor_type)
        return;

    auto killer = gpu_no_contact;
    auto broken = gpu_no_contact;
    auto releases = gpu_no_contact;
    const auto* links = resident_springs(view, tumor);
    const auto count = view.control->exhausted ? 0u : view.spring_counts[tumor];
    for (unsigned int i = 0; i < count; ++i)
    {
        const auto slot = links[i];
        const auto delta = displacement(view, tumor, slot);
        if (distance_squared(delta) > cutoff_squared)
        {
            events.next[slot] = broken;
            broken = slot;
            continue;
        }
        add_force(view, velocities, tumor, delta);
        add_force(view, velocities, slot, displacement(view, slot, tumor));

        const auto& actor = view.cells[slot];
        events.next[slot] = slot;
        if (actor.death >= 0 || actor.outside)
            continue;
        const auto& car = cars[actor.type];
        const auto scale = glioblastoma_ramp(antigen(view, tumor, car), car.threshold, car.saturation);
        const bool kill = event_occurs(car.kill_rate * dt * scale, view.seed, epoch, actor.id, draw_purpose, 0);
        if (kill && slot < killer)
            killer = slot;
        if (kill || event_occurs(dt / car.lifetime, view.seed, epoch, actor.id, draw_purpose, 1))
        {
            events.next[slot] = releases;
            releases = slot;
        }
    }
    // A stretched spring breaks before the actor chooses whether to redock.
    // Expiry and killing consume the actor's turn, so they stay queued.
    while (broken != gpu_no_contact)
        resident_detach(view, events.take_first(broken), tumor);
    events.first_kill[tumor] = killer;
    events.next[tumor] = releases;
}

static __device__ bool suppress_motility(resident_view view, cell_slot slot, contact_events events,
    const glioblastoma_car& car, unsigned int tumor_type, real dt, std::uint64_t epoch)
{
    const bool attached = view.spring_counts[slot] != 0;
    if (attached && events.next[slot] == slot)
        return true;
    if (attached && !car.max_motile_occupancy)
        return false;
    const auto voxel = view.members[slot].voxel;
    if (voxel < 0)
        return false;
    cell_slot occupants = 0;
    for (auto other = view.heads[voxel]; other != gpu_no_contact; other = view.members[other].next)
    {
        // The published crowding check counts the actor itself. Crowding
        // can suppress active motion, but it never prevents an attachment.
        ++occupants;
        if (attached)
        {
            if (occupants > car.max_motile_occupancy)
                return true;
            continue;
        }
        const auto& target = view.cells[other];
        // Newly docked cells cannot kill until the next step. The first
        // lethal slot determines exactly which arrivals see a live target.
        if (target.type != tumor_type || target.death >= 0 || events.first_kill[other] < slot)
            continue;
        const auto level = antigen(view, other, car);
        if (level <= car.threshold)
            continue;
        const auto squared = distance_squared(displacement(view, slot, other));
        if (squared > car.max_distance * car.max_distance)
            continue;

        const auto scale = glioblastoma_ramp(level, car.threshold, car.saturation);
        const auto proximity = 1 - glioblastoma_ramp(sqrt(squared), car.min_distance, car.max_distance);
        if (event_occurs(car.attach_rate * dt * scale * proximity, view.seed, epoch, view.cells[slot].id,
                         draw_purpose, 2))
            events.propose(other, slot, view.distributed);
        // Even a failed draw ends the search and suppresses motility.
        return true;
    }
    return car.max_motile_occupancy && occupants > car.max_motile_occupancy;
}

static __global__ void dock_and_update_motility(unsigned int first, resident_view view, contact_events events,
    const glioblastoma_car* cars, unsigned int tumor_type, const real* density, unsigned int nx, unsigned int ny,
    unsigned int nz, unsigned int voxels, gpu_gradient_spacing spacing, real dt, std::uint64_t epoch)
{
    const auto slot = (static_cast<cell_slot>(first) + blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= view.control->count || view.control->exhausted)
        return;
    auto& cell = view.cells[slot];
    const auto& car = cars[cell.type];
    if (car.antigen < 0 || cell.death >= 0 || cell.outside)
        return;
    cell.motility_suppressed = suppress_motility(view, slot, events, car, tumor_type, dt, epoch);
    if (cell.motility_suppressed)
        *view.motility_at(slot) = {};
    else
        resident_update_motility(view, slot, density, nx, ny, nz, voxels, spacing, dt, epoch, car.directions);
}

static __global__ void commit_contacts(unsigned int first, resident_view view, contact_events events,
                                       unsigned int tumor_type, unsigned int apoptosis, bool defer_exchange)
{
    const auto tumor = (static_cast<cell_slot>(first) + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tumor >= view.control->count || view.cells[tumor].type != tumor_type)
        return;
    auto head = events.next[tumor];
    while (head != gpu_no_contact)
    {
        const auto actor = events.take_first(head);
        if (view.spring_counts[actor])
            resident_detach(view, actor, tumor);
        else if (!resident_attach(view, actor, tumor))
            return;
    }
    if (events.first_kill[tumor] != gpu_no_contact && view.cells[tumor].death < 0)
    {
        auto* cytoplasmic = view.cytoplasmic_target ? view.cytoplasmic_target + tumor : nullptr;
        resident_start_death(view, tumor, view.types[tumor_type], apoptosis, cytoplasmic, defer_exchange);
    }
}

static void advance_contacts(gpu_resident_cells& p, real dt, bool phenotype_due)
{
    auto& field = p.field;
    const auto blocks = resident_blocks(p.work_rows);
    const auto& tumor = p.glioblastoma;
    const auto* cars = p.car_parameters.data();
    // Movement will overwrite both arrays when it selects rows to rebin.
    const contact_events events{p.moved_slots, p.bin_keys};
    field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto count) {
        resolve_springs<<<count, resident_block>>>(first, p.view, events, cars, tumor.type,
            tumor.break_distance * tumor.break_distance, p.velocities.data(), dt, p.mechanics_epoch);
    });
    field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto count) {
        dock_and_update_motility<<<count, resident_block>>>(first, p.view, events, cars, tumor.type,
            field.concentrations.data(), field.p.nx, field.p.ny, field.p.nz, field.p.nv, p.spacing, dt, p.mechanics_epoch);
    });
    field.devices.dispatch(p.cell_scope, blocks, [&](auto first, auto count) {
        commit_contacts<<<count, resident_block>>>(first, p.view, events, tumor.type, tumor.apoptosis,
                                                   tumor.defer_exchange_after_kill && !phenotype_due);
    });
}
} // namespace glioblastoma
} // namespace BioFVM
