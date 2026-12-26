#pragma once

#include "simulation/mechanics/voronoi/dissipation.h"
#include "simulation/mechanics/plate/records.h"

namespace BioFVM
{
struct sheet_step;

// Rebuilt on each mechanics step. No row history survives between solves.
struct sheet_workspace
{
    using snapshot_type = sheet_snapshot;
    voronoi::parameters law{};
    void apply(const sheet_step& step);

    void reserve(std::size_t capacity, std::size_t occupied)
    {
        if (law.enabled()) geometry.reserve(capacity, occupied);
        if (law.normal_drag_pN_min_per_um > 0) dissipation.reserve(capacity);
    }

  private:
    device_buffer<voronoi::shape> geometry;
    voronoi::dissipation_system dissipation;
};
}
