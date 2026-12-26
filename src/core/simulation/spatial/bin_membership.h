#pragma once

#include "simulation/motion_grid.h"
#include "simulation/population/state.h"

namespace BioFVM
{
static KOKKOS_FUNCTION void resident_rebin(const resident_view& view, gpu_cell_location& location,
                                      resident_cell_state& cell, const gpu_motion_step& grids)
{
    for (auto point : location.position)
        if (!valid_coordinate(point))
        {
            exchange_slot(&view.control->position_error, 1u, view.distributed);
        }
    location.mechanics_voxel = motion_voxel(grids.mechanics_grid, location.position);
    if (view.environment.well.grid)
    {
        const auto& frame = grids.diffusion_grid.frame;
        location.diffusion_voxel = view.environment.well.wet_column(frame.world(location.position[0], 0),
                                                        frame.world(location.position[1], 1));
        if (location.diffusion_voxel < 0)
            exchange_slot(&view.control->position_error, 1u, view.distributed);
    }
    else
        location.diffusion_voxel = motion_voxel(grids.diffusion_grid, location.position);
    cell.outside = location.mechanics_voxel < 0;
    cell.active &= location.diffusion_voxel >= 0 && !cell.outside;
    cell.movable &= !cell.outside;
}

static KOKKOS_FUNCTION void resident_replace_bin_slot(const resident_view& view, cell_slot slot,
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

KOKKOS_INLINE_FUNCTION void resident_relocate_bin(const resident_view& view, cell_slot tail, cell_slot slot)
{
    if (!view.members) return;
    const auto member = view.members[tail];
    view.members[slot] = member;
    resident_replace_bin_slot(view, slot, member);
}

static KOKKOS_FUNCTION void resident_remove_from_bin(const resident_view& view, cell_slot slot)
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

static KOKKOS_FUNCTION void resident_append_to_bin(const resident_view& view, cell_slot slot, int voxel)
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

static KOKKOS_FUNCTION void resident_commit_bin(const resident_view& view, cell_slot slot)
{
    const auto voxel = view.locations[slot].mechanics_voxel;
    if (!view.members || view.members[slot].voxel == voxel)
        return;
    resident_remove_from_bin(view, slot);
    resident_append_to_bin(view, slot, voxel);
}

static KOKKOS_FUNCTION int resident_secretion_voxel(const resident_view& view, cell_slot slot)
{
    const auto& cell = view.cells[slot];
    return cell.active && !cell.outside ? view.locations[slot].diffusion_voxel : -1;
}
} // namespace BioFVM
