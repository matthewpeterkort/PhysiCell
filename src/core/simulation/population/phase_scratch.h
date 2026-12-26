#pragma once

#include "state.h"

namespace BioFVM
{
struct secretion_input
{
    real volume;
    resident_type_index type;
    bool live_exchange;
};

static_assert(sizeof(secretion_input) == (sizeof(real) == 4 ? 8 : 16));

static KOKKOS_FUNCTION secretion_input secretion_state(const resident_cell_state& cell)
{
    return {cell.volume.total_volume, cell.type, cell.death < 0};
}

template<class T>
struct staged_row
{
    T value;
    cell_slot slot;
};

inline secretion_input* transport_secretion_scratch(gpu_resident_cells& p)
{
    // A movement or phenotype change invalidates the diffusion index and
    // these inputs together. The intervening uptake steps can reuse both.
    static_assert(sizeof(secretion_input) <= sizeof(resident_velocity));
    static_assert(alignof(secretion_input) <= alignof(resident_velocity));
    if (!p.execution.field.devices.multiple() && !p.spatial.implicit_mechanics_bins)
        return nullptr;
    return reinterpret_cast<secretion_input*>(p.kinematics.velocities.data());
}

// Mechanics stages positions before velocity output becomes live.
inline spatial_xyz* mechanics_position_staging(gpu_resident_cells& population)
{
    static_assert(sizeof(spatial_xyz) == sizeof(resident_velocity));
    static_assert(alignof(spatial_xyz) <= alignof(resident_velocity));
    return reinterpret_cast<spatial_xyz*>(population.kinematics.velocities.data());
}

// Row staging occupies the sorted geometry before mechanics packs its pairs.
inline staged_row<resident_pair_cell>* mechanics_pair_staging(gpu_resident_cells& population)
{
    return reinterpret_cast<staged_row<resident_pair_cell>*>(population.keys.sorted_positions);
}

// Transport can reuse that geometry only when snapshots do not retain it.
inline staged_row<secretion_input>* transport_row_staging(gpu_resident_cells& population)
{
    return reinterpret_cast<staged_row<secretion_input>*>(population.keys.sorted_positions);
}
}
