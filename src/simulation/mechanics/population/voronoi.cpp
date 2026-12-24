#include "simulation/mechanics/population/force_dispatch.h"
#include "simulation/mechanics/voronoi/geometry.h"
#include "simulation/population/phases.h"

namespace BioFVM
{
namespace
{
struct sheet_neighborhood
{
    gpu_motion_grid grid;
    occupied_bins occupied;
    const cell_slot* ranges;
    const cell_slot* slots;
    const gpu_cell_location* locations;
    const resident_cell_state* cells;
    const plate_attachment* plate;
    real reach;

    KOKKOS_FUNCTION bool included(cell_slot i) const
    {
        return !cells[i].outside && (!plate || plate[i].attached);
    }

    KOKKOS_FUNCTION real volume(cell_slot i) const { return cells[i].total_volume; }

    template<class Visit>
    KOKKOS_FUNCTION bool each(cell_slot i, Visit visit) const
    {
        const auto& origin = locations[i].position;
        unsigned int first[2], last[2];
        for (int axis = 0; axis < 2; ++axis)
        {
            const auto x = local_real(origin[axis]) - grid.minimum[axis];
            first[axis] = clamped_bin((x - reach - grid.padding) / grid.spacing[axis], grid.extent[axis]);
            last[axis] = clamped_bin((x + reach + grid.padding) / grid.spacing[axis], grid.extent[axis]);
        }
        for (auto y = first[1]; y <= last[1]; ++y)
        {
            const auto start = y * grid.extent[0];
            const auto end = ranges[occupied.rank(start + last[0] + 1)];
            for (auto cursor = ranges[occupied.rank(start + first[0])]; cursor < end; ++cursor)
            {
                const auto j = slots[cursor];
                if (j == i || !included(j)) continue;
                const auto& point = locations[j].position;
                const voronoi::vector delta{coordinate_delta(point[0], origin[0]), coordinate_delta(point[1], origin[1])};
                if (dot(delta, delta) < reach * reach && !visit(j, delta)) return false;
            }
        }
        return true;
    }
};
}

void add_sheet_forces(gpu_resident_cells& p)
{
    const auto law = p.sheet;
    const auto& bins = p.mechanics_index;
    const sheet_neighborhood sheet{p.motion.mechanics_grid, bins.occupied(), bins.ranges, bins.sorted_slots,
                                   p.view.locations, p.view.cells, p.view.plate, 2 * law.radius_um};
    const auto rows = RowRange(ExecutionSpace{}, 0, p.work_rows);
    auto* control = p.view.control;
    auto* shapes = p.sheet_shapes.data();
    auto* velocities = p.velocities.data();
    const auto* basal = p.view.footprints;
    Kokkos::parallel_for("sheet_shapes", rows, KOKKOS_LAMBDA(std::size_t i) {
        if (i >= control->count || !sheet.included(i)) return;
        const auto cell = voronoi::measure(sheet, cell_slot(i), law.radius_um);
        if (!(cell.area > 0 && cell.area <= largest_real && cell.perimeter <= largest_real))
            resident_set_bits(&control->exhausted, invalid_sheet_geometry, false);
        shapes[i] = cell;
    });
    Kokkos::parallel_for("sheet_forces", rows, KOKKOS_LAMBDA(std::size_t i) {
        if (i >= control->count || !sheet.included(i) || !sheet.cells[i].movable) return;
        const auto load = basal && sheet.cells[i].death < 0 ? basal[i].traction : real(0);
        const auto force = voronoi::elastic_force(sheet, cell_slot(i), shapes, law) +
                           voronoi::edge_propulsion(shapes[i], load, law);
        auto& v = velocities[i].axes;
        v[0] += force.x / law.drag_pN_min_per_um;
        v[1] += force.y / law.drag_pN_min_per_um;
        if (!(fabs(v[0]) <= largest_real && fabs(v[1]) <= largest_real))
            resident_set_bits(&control->exhausted, invalid_sheet_geometry, false);
    });
}
} // namespace BioFVM
