#pragma once

#include "oxygen.h"
#include "simulation/extensions/contacts.h"

namespace BioFVM::extensions::glioblastoma
{
// A CAR T cell owns at most one link and only tumors accept links. A tumor
// can therefore process both ends of every existing spring independently.
struct contact_events
{
    cell_slot* first_kill;
    // Each tumor heads a list of changed actors. A retained actor points to
    // itself, which cannot occur in a list of distinct actors.
    cell_slot* next;

    KOKKOS_FUNCTION void propose(cell_slot tumor, cell_slot actor, bool distributed) const
    {
        next[actor] = exchange_slot(next + tumor, actor, distributed);
    }

    // Swap-removal makes event order observable in subsequent spring forces.
    // Only actors editing this one tumor need to observe slot order.
    KOKKOS_FUNCTION cell_slot take_first(cell_slot& head) const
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

static KOKKOS_FUNCTION resident_velocity displacement(resident_view view, cell_slot from, cell_slot to)
{
    resident_velocity delta{};
    for (int axis = 0; axis < 3; ++axis)
        delta.axes[axis] = coordinate_delta(view.locations[to].position[axis], view.locations[from].position[axis]);
    return delta;
}

static KOKKOS_FUNCTION real distance_squared(const resident_velocity& delta)
{
    const auto& d = delta.axes;
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
}

static KOKKOS_FUNCTION real antigen(resident_view view, cell_slot tumor, const Car& car)
{
    return view.custom_width
        ? view.custom_values[static_cast<std::size_t>(tumor) * view.custom_width + car.antigen]
        : car.antigen_default;
}

static KOKKOS_FUNCTION void add_force(resident_view view, resident_velocity* velocities, cell_slot slot,
                                 const resident_velocity& delta)
{
    const auto& cell = view.cells[slot];
    if (!cell.movable || cell.outside)
        return;
    const auto elasticity = view.types[cell.type].elasticity;
    for (int axis = 0; axis < 3; ++axis)
        velocities[slot].axes[axis] += elasticity * delta.axes[axis];
}

static void resolve_springs(const ExecutionSpace& space, std::size_t work_items, unsigned int first, resident_view view,
                            contact_events events, const Car* cars, unsigned int tumor_type, real cutoff_squared,
                            resident_velocity* velocities, real dt, std::uint64_t epoch)
{
    Kokkos::parallel_for("resolve_springs", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto tumor = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        if (tumor >= view.control->count || view.cells[tumor].type != tumor_type)
            return;

        auto killer = gpu_no_contact;
        auto broken = gpu_no_contact;
        auto releases = gpu_no_contact;
        const auto* links = resident_springs(view, tumor);
        const auto count = view.control->exhausted ? 0u : view.spring_counts[tumor];
        for (unsigned int i = 0; i < count; ++i)
        {
            if (!resident_spring_owned_by(view, tumor, i, spring_owner::docking))
                continue;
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
            const auto scale = ramp(antigen(view, tumor, car), car.threshold, car.saturation);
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
            resident_detach(view, events.take_first(broken), tumor, spring_owner::docking);
        events.first_kill[tumor] = killer;
        events.next[tumor] = releases;
    });
}

static KOKKOS_FUNCTION bool suppress_motility(resident_view view, cell_slot slot, contact_events events,
    const Car& car, unsigned int tumor_type, real dt, std::uint64_t epoch)
{
    const bool attached = resident_first_owned_spring(view, slot, spring_owner::docking) != gpu_no_contact;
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

        const auto scale = ramp(level, car.threshold, car.saturation);
        const auto proximity = 1 - ramp(sqrt(squared), car.min_distance, car.max_distance);
        if (event_occurs(car.attach_rate * dt * scale * proximity, view.seed, epoch, view.cells[slot].id,
                         draw_purpose, 2))
            events.propose(other, slot, view.distributed);
        // Even a failed draw ends the search and suppresses motility.
        return true;
    }
    return car.max_motile_occupancy && occupants > car.max_motile_occupancy;
}

static void dock_and_update_motility(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                     resident_view view, contact_events events, const Car* cars,
                                     unsigned int tumor_type, const real* density, unsigned int nx, unsigned int ny,
                                     unsigned int nz, unsigned int voxels, gpu_gradient_spacing spacing, real dt,
                                     std::uint64_t epoch)
{
    Kokkos::parallel_for("dock_and_update_motility", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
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
    });
}

static void commit_contacts(const ExecutionSpace& space, std::size_t work_items, unsigned int first, resident_view view,
                            contact_events events, unsigned int tumor_type, unsigned int apoptosis, bool defer_exchange)
{
    Kokkos::parallel_for("commit_contacts", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto tumor = static_cast<cell_slot>(first) * resident_block + static_cast<cell_slot>(flat);
        if (tumor >= view.control->count || view.cells[tumor].type != tumor_type)
            return;
        auto head = events.next[tumor];
        while (head != gpu_no_contact)
        {
            const auto actor = events.take_first(head);
            if (resident_first_owned_spring(view, actor, spring_owner::docking) != gpu_no_contact)
                resident_detach(view, actor, tumor, spring_owner::docking);
            else if (!resident_attach(view, actor, tumor, spring_owner::docking))
                return;
        }
        if (events.first_kill[tumor] != gpu_no_contact && view.cells[tumor].death < 0)
        {
            auto* cytoplasmic = view.cytoplasmic_target ? view.cytoplasmic_target + tumor : nullptr;
            resident_start_death(view, tumor, view.types[tumor_type], apoptosis, cytoplasmic, defer_exchange);
        }
    });
}

} // namespace BioFVM::extensions::glioblastoma
