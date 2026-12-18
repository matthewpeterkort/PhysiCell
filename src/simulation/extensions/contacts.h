#pragma once

#include "simulation/population/mechanics/mechanics.h"
#include "simulation/population/mechanics/springs.h"
#include "simulation/population/phenotype/phenotype.h"

namespace BioFVM::extensions
{
// Borrow these buffers only between force evaluation and position updates.
// The next movement pass reuses both scratch arrays to reindex cells.
class ContactPhase
{
    device_group& devices;
    device_scope scope;
    unsigned int blocks;

public:
    const resident_view& cells;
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
