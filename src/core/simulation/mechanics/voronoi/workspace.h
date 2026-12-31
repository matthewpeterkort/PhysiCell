#pragma once

#include "simulation/mechanics/voronoi/dissipation.h"
#include "simulation/mechanics/plate/records.h"

namespace BioFVM
{
struct sheet_frame;
struct sheet_step;

struct sheet_rule_signals
{
    const voronoi::shape* shapes{};
    const real* means{};

    KOKKOS_FUNCTION real area(cell_slot i) const { return shapes[i].area; }
    KOKKOS_FUNCTION real local_area(cell_slot i) const { return means[i]; }
    KOKKOS_FUNCTION real free_edge_fraction(cell_slot i) const
    {
        return shapes[i].perimeter > 0 ? voronoi::free_edge_fraction(shapes[i]) : real(0);
    }
};

// Rebuild for each use. Phenotype reads the sampled shapes before mechanics
// reuses the shape buffer. There is no history to copy across cell events.
struct sheet_workspace
{
    using snapshot_type = sheet_snapshot;
    voronoi::parameters law{};
    void apply(const sheet_step& step);
    void sample_signals(const sheet_frame& frame);

    void reserve(std::size_t capacity, std::size_t occupied)
    {
        if (law.enabled()) geometry.reserve(capacity, occupied);
        if (law.reads_local_area) mean_areas.reserve(capacity, occupied);
        if (law.nuclear_repulsion_pN > 0) nuclear_radii.reserve(capacity, occupied);
        if (law.neighbor_alignment.rate_per_min > 0) neighbor_turns.reserve(capacity, occupied);
        if (law.normal_drag_pN_min_per_um > 0) dissipation.reserve(capacity);
    }

    sheet_rule_signals rule_signals() const { return {geometry.data(), mean_areas.data()}; }

  private:
    device_buffer<voronoi::shape> geometry;
    device_buffer<real> mean_areas;
    device_buffer<real> nuclear_radii;
    device_buffer<real> neighbor_turns;
    voronoi::dissipation_system dissipation;
};
}
