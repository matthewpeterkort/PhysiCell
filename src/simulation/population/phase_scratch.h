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
    return {cell.total_volume, cell.type, cell.death < 0 || cell.exchange_pending};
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
    // Ordered contacts write velocities only after this set of transport
    // steps. The next mechanics pass invalidates the gathered rows.
    if (!p.field.devices.multiple() && !p.implicit_mechanics_bins && !p.ordered_contacts)
        return nullptr;
    return reinterpret_cast<secretion_input*>(p.velocities.data());
}

// Mechanics stages positions before velocity output becomes live.
inline spatial_xyz* mechanics_position_staging(gpu_resident_cells& population)
{
    static_assert(sizeof(spatial_xyz) == sizeof(resident_velocity));
    static_assert(alignof(spatial_xyz) <= alignof(resident_velocity));
    return reinterpret_cast<spatial_xyz*>(population.velocities.data());
}

// Row staging occupies the sorted geometry before mechanics packs its pairs.
inline staged_row<resident_pair_cell>* mechanics_pair_staging(gpu_resident_cells& population)
{
    return reinterpret_cast<staged_row<resident_pair_cell>*>(population.sorted_positions);
}

// Transport can reuse that geometry only when snapshots do not retain it.
inline staged_row<secretion_input>* transport_row_staging(gpu_resident_cells& population)
{
    return reinterpret_cast<staged_row<secretion_input>*>(population.sorted_positions);
}
}
