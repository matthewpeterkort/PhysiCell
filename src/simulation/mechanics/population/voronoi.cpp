#include "simulation/mechanics/population/force_dispatch.h"
#include "simulation/mechanics/voronoi/basal_fibers.h"
#include "simulation/population/phases.h"
#include "simulation/spatial/spatial_forces.h"
#include "gpu/algorithms.h"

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

void resolve_normal_drag(gpu_resident_cells& p, const sheet_neighborhood& sheet, real dt)
{
    auto& system = p.sheet_dissipation;
    auto* nodes = system.nodes();
    auto* links = system.links();
    const auto capacity = system.link_capacity();
    const auto view = p.view;
    const auto law = p.sheet;
    const auto scale = double(law.normal_drag_pN_min_per_um) / law.drag_pN_min_per_um;
    const auto* shapes = p.sheet_shapes.data();
    const bool prepared = law.prepares_drive();
    const auto count = static_cast<std::size_t>(p.work_rows);
    const auto range = RowRange(ExecutionSpace{}, 0, count);
    const auto* density = p.field.concentrations.data();
    const auto nx = p.field.p.nx, ny = p.field.p.ny, nz = p.field.p.nz, nv = p.field.p.nv;
    const auto spacing = p.spacing;
    const auto epoch = p.mechanics_epoch;
    auto* velocities = p.velocities.data();
    Kokkos::parallel_for("normal_drag_rows", range, KOKKOS_LAMBDA(std::size_t i) {
        auto& row = nodes[i];
        row.begin = row.end = 0;
        row.relative_drag = 1;
        row.drive = {};
        if (i >= view.control->count || !view.cells[i].movable || view.cells[i].outside) return;
        const auto& v = velocities[i].axes;
        row.drive = {v[0], v[1]};
        if (!prepared)
        {
            prepare_spatial_drive(view, cell_slot(i), velocities, density, nx, ny, nz, nv,
                                  spacing, dt, epoch, law.alignment_per_min);
            const auto active = view.motility_or_zero(cell_slot(i));
            row.drive.x += active.axes[0];
            row.drive.y += active.axes[1];
        }
        if (sheet.included(cell_slot(i)))
        {
            row.relative_drag = voronoi::basal_anchorage::measure(sheet, cell_slot(i), shapes, law).drag_ratio;
            voronoi::visit_edges<true>(sheet, cell_slot(i), law.radius_um,
                [&](cell_slot, const voronoi::edge&) { ++row.end; });
        }
    });
    scan_rows<std::size_t>("normal_drag_offsets", count,
        KOKKOS_LAMBDA(std::size_t i, std::size_t& next, bool final) {
            const auto entries = nodes[i].end;
            if (final)
            {
                nodes[i].begin = next;
                nodes[i].end = next + entries;
                if (nodes[i].end > capacity)
                {
                    nodes[i].begin = nodes[i].end = 0;
                    resident_set_bits(&view.control->exhausted, invalid_sheet_geometry, false);
                }
            }
            next += entries;
        });
    Kokkos::parallel_for("normal_drag_faces", range, KOKKOS_LAMBDA(std::size_t i) {
        auto& row = nodes[i];
        auto k = row.begin;
        if (k == row.end) return;
        voronoi::visit_edges<true>(sheet, cell_slot(i), law.radius_um, [&](cell_slot j, const voronoi::edge& face) {
            const double weight = scale * (face.hi.s - face.lo.s) / face.distance;
            const double x = face.n.x, y = face.n.y;
            if (k < row.end)
                links[k] = {j, weight*x*x, weight*x*y, weight*y*y};
            ++k;
        });
        if (k != row.end)
        {
            row.end = row.begin;
            resident_set_bits(&view.control->exhausted, invalid_sheet_geometry, false);
        }
    });
    system.solve(count);
    Kokkos::parallel_for("normal_drag_commit", range, KOKKOS_LAMBDA(std::size_t i) {
        if (i >= view.control->count) return;
        const auto v = nodes[i].velocity;
        if (!(fabs(v.x) <= largest_real && fabs(v.y) <= largest_real))
            resident_set_bits(&view.control->exhausted, invalid_sheet_geometry, false);
        velocities[i] = {{real(v.x), real(v.y), 0}};
    });
}
}

void add_sheet_forces(gpu_resident_cells& p, real dt)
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
    const bool prepare = law.prepares_drive();
    const auto view = p.view;
    const auto* density = p.field.concentrations.data();
    const auto nx = p.field.p.nx, ny = p.field.p.ny, nz = p.field.p.nz, nv = p.field.p.nv;
    const auto spacing = p.spacing;
    const auto epoch = p.mechanics_epoch;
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
        const auto budget = voronoi::basal_force_budget::recruit(shapes[i], load, law);
        const auto force = voronoi::elastic_force(sheet, cell_slot(i), shapes, law) +
                           voronoi::edge_propulsion(shapes[i], budget.recruited_pN, law);
        auto& v = velocities[i].axes;
        v[0] += force.x / law.drag_pN_min_per_um;
        v[1] += force.y / law.drag_pN_min_per_um;
        if (prepare)
        {
            prepare_spatial_drive(view, cell_slot(i), velocities, density, nx, ny, nz, nv,
                                  spacing, dt, epoch, law.alignment_per_min);
            const auto preferred = view.motility_or_zero(cell_slot(i));
            if (law.basal_fibers.half_area_um2 > 0)
            {
                const auto active = budget.allocate({preferred.axes[0], preferred.axes[1]}, law);
                v[0] += active.crawl_pN.x / law.drag_pN_min_per_um;
                v[1] += active.crawl_pN.y / law.drag_pN_min_per_um;
            }
            else
            {
                v[0] += preferred.axes[0];
                v[1] += preferred.axes[1];
            }
            if (!law.normal_drag_pN_min_per_um && law.anchorage.half_area_um2 > 0)
            {
                const auto scale = voronoi::basal_anchorage::measure(sheet, cell_slot(i), shapes, law).drag_ratio;
                v[0] /= scale;
                v[1] /= scale;
            }
        }
        if (!(fabs(v[0]) <= largest_real && fabs(v[1]) <= largest_real))
            resident_set_bits(&control->exhausted, invalid_sheet_geometry, false);
    });
    if (law.normal_drag_pN_min_per_um > 0)
        resolve_normal_drag(p, sheet, dt);
}
} // namespace BioFVM
