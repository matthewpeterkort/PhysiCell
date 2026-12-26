#pragma once

#include "simulation/population/setup_data.h"
#include "simulation/spatial/spatial_index.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

namespace BioFVM
{
static void prepare_force_strengths(gpu_resident_cells& p, const Population_Setup& initial)
{
    if (p.view.adhesion.overrides() || p.view.rule_program.changes_pair_strengths ||
        !p.spatial.implicit_mechanics_bins)
        return;
    std::vector<type_pair_strength> table(initial.affinities.size());
    for (std::size_t source = 0; source < initial.types.size(); ++source)
        for (std::size_t target = 0; target < initial.types.size(); ++target)
        {
            const auto row = source * initial.types.size() + target;
            const auto opposite = target * initial.types.size() + source;
            const auto& a = initial.types[source];
            const auto& b = initial.types[target];
            const auto repulsion = a.repulsion * b.repulsion;
            const auto adhesion = (a.adhesion * initial.affinities[row]) *
                                  (b.adhesion * initial.affinities[opposite]);
            if (!std::isfinite(repulsion) || !std::isfinite(adhesion) || repulsion < 0 || adhesion < 0)
                return;
            table[row] = {std::sqrt(repulsion), std::sqrt(adhesion)};
        }
    p.adhesion.cache(table);
}

static void prepare_interaction_reach(gpu_resident_cells& p, const Population_Setup& initial)
{
    const auto capacity = p.view.runtime.capacity;
    if (p.spatial.implicit_mechanics_bins)
    {
        const auto blocks = resident_blocks(capacity);
        p.spatial.block_reach.reserve(blocks);
    }
    else
    {
        p.spatial.voxel_reach.reserve(p.spatial.mechanics_voxels);
        if (initial.voxel_reach.empty())
            fill_bytes(p.spatial.voxel_reach.data(), 0, p.spatial.mechanics_voxels * sizeof(real));
        else
            p.spatial.voxel_reach.upload(initial.voxel_reach);
        const auto stencil_size = initial.stencil_size;
        p.spatial.centers.reserve(p.spatial.mechanics_voxels);
        p.spatial.neighbor_offsets.reserve(static_cast<std::size_t>(p.spatial.mechanics_voxels) + 1);
        p.spatial.neighbors.reserve(stencil_size);
        resident_build_stencil(static_cast<std::size_t>(resident_blocks(p.spatial.mechanics_voxels)) * resident_block, p.execution.motion.mechanics_grid,
            p.spatial.mechanics_voxels, p.spatial.centers.data(), p.spatial.neighbor_offsets.data(), p.spatial.neighbors.data(), stencil_size);
    }
}

// On one GPU, staging lets the movement kernel update consecutive rows.
// Keep the fused path when the buffer would use over half the spare memory.
static void try_stage_motion(gpu_resident_cells& p)
{
    if constexpr (sizeof(real) != 4)
        return;
    if (!p.spatial.implicit_mechanics_bins || p.execution.field.devices.multiple() || p.sheet.law.enabled())
        return;

    if (p.view.runtime.capacity <= p.execution.columns.free_after_growth() / (2 * sizeof(resident_velocity)))
    {
        try
        {
            p.kinematics.velocities.reserve(p.view.runtime.capacity);
            return;
        }
        catch (const std::bad_alloc&) {}
    }
    std::cerr << "Warning: using fused movement to preserve GPU memory for growth and output. "
                 "Scattered cell updates may be slower.\n";
}

static void reserve_mechanics_scratch(gpu_resident_cells& p)
{
    const auto capacity = p.view.runtime.capacity;
    const auto occupied = p.execution.columns.occupied_rows();
    p.keys.reserve(p.execution.columns, capacity, p.spatial.implicit_mechanics_bins, p.history.enabled(), p.execution.field.devices.multiple());
    if (!p.spatial.implicit_mechanics_bins || p.execution.field.devices.multiple() || p.sheet.law.enabled())
        p.kinematics.velocities.reserve(capacity, occupied);
    p.sheet.reserve(capacity, occupied);
    if (p.spatial.implicit_mechanics_bins && p.view.cycle.types_count == 1)
        p.spatial.radii = p.execution.columns.allocate<single_type_radius>(capacity);
    else
        p.spatial.pairs.reserve(capacity, occupied);
}
} // namespace BioFVM
