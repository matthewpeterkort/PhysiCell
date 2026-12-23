#pragma once

#include "simulation/population/mechanics/mechanics.h"
#include "simulation/population/mechanics/springs/links.h"
#include "simulation/population/phenotype/phenotype.h"

namespace BioFVM::extensions
{
class ContactCells
{
    resident_view view;

public:
    explicit ContactCells(const resident_view& cells) : view(cells) {}

    KOKKOS_FUNCTION cell_slot count() const { return view.control->count; }
    KOKKOS_FUNCTION bool exhausted() const { return view.control->exhausted; }
    KOKKOS_FUNCTION unsigned int seed() const { return view.seed; }
    KOKKOS_FUNCTION bool distributed() const { return view.distributed; }
    KOKKOS_FUNCTION const resident_cell_attributes& cell(cell_slot slot) const { return view.cells[slot]; }
    KOKKOS_FUNCTION const coordinate* position(cell_slot slot) const { return view.locations[slot].position; }
    KOKKOS_FUNCTION real elasticity(cell_slot slot) const { return view.types[cell(slot).type].elasticity; }
    KOKKOS_FUNCTION int voxel(cell_slot slot) const { return view.members[slot].voxel; }
    KOKKOS_FUNCTION cell_slot first_in_voxel(int voxel) const { return view.heads[voxel]; }
    KOKKOS_FUNCTION cell_slot next_in_voxel(cell_slot slot) const { return view.members[slot].next; }
    KOKKOS_FUNCTION real scalar(cell_slot slot, unsigned int column, real fallback) const
    {
        return view.custom_width
            ? view.custom_values[static_cast<std::size_t>(slot) * view.custom_width + column]
            : fallback;
    }

    KOKKOS_FUNCTION unsigned int spring_count(cell_slot slot) const { return view.spring_counts[slot]; }
    KOKKOS_FUNCTION cell_slot spring_target(cell_slot slot, unsigned int link) const
    {
        return resident_springs(view, slot)[link];
    }
    KOKKOS_FUNCTION bool spring_owned_by(cell_slot slot, unsigned int link, spring_owner owner) const
    {
        return resident_spring_owned_by(view, slot, link, owner);
    }
    KOKKOS_FUNCTION cell_slot first_spring(cell_slot slot, spring_owner owner) const
    {
        return resident_first_owned_spring(view, slot, owner);
    }
    KOKKOS_FUNCTION void detach(cell_slot actor, cell_slot target, spring_owner owner) const
    {
        resident_detach(view, actor, target, owner);
    }
    KOKKOS_FUNCTION bool attach(cell_slot actor, cell_slot target, spring_owner owner) const
    {
        return resident_attach(view, actor, target, owner);
    }

    KOKKOS_FUNCTION void update_motility(cell_slot slot, bool suppressed, const real* density, unsigned int nx,
        unsigned int ny, unsigned int nz, unsigned int voxels, gpu_gradient_spacing spacing, real dt,
        std::uint64_t epoch, direction_distribution distribution) const
    {
        view.cells[slot].motility_suppressed = suppressed;
        if (suppressed)
            *view.motility_at(slot) = {};
        else
            resident_update_motility(view, slot, density, nx, ny, nz, voxels, spacing, dt, epoch, distribution);
    }

    KOKKOS_FUNCTION void start_death(cell_slot slot, unsigned int model, bool defer_exchange) const
    {
        auto* target = view.cytoplasmic_target ? view.cytoplasmic_target + slot : nullptr;
        resident_start_death(view, slot, view.types[cell(slot).type], model, target, defer_exchange);
    }
};

// Borrow these buffers only between force evaluation and position updates.
// The next movement pass reuses both scratch arrays to reindex cells.
class ContactPhase
{
    device_group& devices;
    device_scope scope;
    unsigned int blocks;

public:
    const ContactCells cells;
    resident_velocity* velocities;
    cell_slot* scratch[2];
    const real* density;
    unsigned int nx, ny, nz, voxels;
    gpu_gradient_spacing spacing;
    real dt;
    std::uint64_t epoch;
    bool phenotype_due;

    ContactPhase(gpu_resident_cells& p, real dt, bool phenotype_due)
        : devices(p.field.devices), scope(p.cell_scope), blocks(resident_blocks(p.work_rows)),
          cells(p.view), velocities(p.velocities.data()), scratch{p.moved_slots, p.bin_keys},
          density(p.field.concentrations.data()), nx(p.field.p.nx), ny(p.field.p.ny),
          nz(p.field.p.nz), voxels(p.field.p.nv), spacing(p.spacing), dt(dt),
          epoch(p.mechanics_epoch), phenotype_due(phenotype_due) {}

    template<class Launch>
    void dispatch(Launch launch) const
    {
        devices.dispatch(scope, blocks, launch);
    }
};
}
