#pragma once

#include "simulation/cell/mechanics/contact/forces.h"
#include "simulation/population/state.h"

namespace BioFVM
{
template<class Position, class Cell>
static pair_geometry<Cell, Position, float> resident_fine_pairs(
    const gpu_resident_cells& p, const Position* positions, const Cell* cells)
{
    return {p.motion.mechanics_grid, cells, positions, nullptr, nullptr,
        p.mechanics_index.ranges, p.mechanics_index.sorted_slots, nullptr, nullptr,
        p.affinities.data(), p.view.affinity_profiles, p.types_count, nullptr, nullptr, p.compact_maximum_extent.data(),
        p.view.types, p.type_pair_strengths.data(), p.mechanics_index.occupied(),
        p.view.rule_program.changes_pair_strengths ? p.view.rule_program.rates : rule_rate_index{},
        p.view.rule_state.rates, p.view.rule_state.rate_width, nullptr, p.contact_axial};
}

template<class Operation>
static void with_spatial_cells(gpu_resident_cells& p, Operation operation)
{
    if (p.radii)
        operation(p.radii);
    else
        operation(p.pairs.data());
}
} // namespace BioFVM
