#pragma once

#include "simulation/mechanics/contact/forces.h"
#include "simulation/population/state.h"

namespace BioFVM
{
template<class Position, class Cell>
static pair_geometry<Cell, Position, float> resident_fine_pairs(
    const gpu_resident_cells& p, const Position* positions, const Cell* cells)
{
    return {p.execution.motion.mechanics_grid, cells, positions, nullptr, nullptr,
        p.keys.mechanics_index.ranges, p.keys.mechanics_index.sorted_slots, nullptr, nullptr,
        p.adhesion.table(), p.view.adhesion.overrides(), p.view.cycle.types_count, nullptr, nullptr, p.history.compact_extent(),
        p.view.cycle.types, p.adhesion.pairs(), p.keys.mechanics_index.occupied(),
        p.view.rule_state.pair_rates(p.view.rule_program), nullptr, p.history.axial()};
}

template<class Operation>
static void with_spatial_cells(gpu_resident_cells& p, Operation operation)
{
    if (p.spatial.radii)
        operation(p.spatial.radii);
    else
        operation(p.spatial.pairs.data());
}
} // namespace BioFVM
