#include "simulation/mechanics/population/force_dispatch.h"
#include "simulation/mechanics/voronoi/basal_fibers.h"
#include "simulation/population/phases.h"
#include "simulation/spatial/spatial_forces.h"
#include "gpu/algorithms.h"

namespace BioFVM
{
struct sheet_step
{
    const resident_view& cells;
    const resident_bin_index& bins;
    const gpu_motion_grid& grid;
    resident_velocity* velocities;
    const real* density;
    unsigned nx, ny, nz, nv;
    gpu_gradient_spacing spacing;
    std::size_t count;
    std::uint64_t epoch;
    real dt;
};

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
    resident_plate_attachment plate;
    real reach;

    KOKKOS_FUNCTION bool included(cell_slot i) const
    {
        return !cells[i].outside && plate.attached(i);
    }

    KOKKOS_FUNCTION real volume(cell_slot i) const { return cells[i].volume.total_volume; }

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

void resolve_normal_drag(const sheet_step& step, const sheet_neighborhood& sheet,
                         voronoi::dissipation_system& system, const voronoi::shape* shapes, voronoi::parameters law)
{
    auto* nodes = system.nodes();
    auto* links = system.links();
    const auto capacity = system.link_capacity();
    const auto scale = double(law.normal_drag_pN_min_per_um) / law.drag_pN_min_per_um;
    const bool prepared = law.prepares_drive();
    const auto view = step.cells;
    const auto count = step.count;
    const auto range = RowRange(ExecutionSpace{}, 0, count);
    const auto* density = step.density;
    const auto nx = step.nx, ny = step.ny, nz = step.nz, nv = step.nv;
    const auto spacing = step.spacing;
    const auto epoch = step.epoch;
    const auto dt = step.dt;
    auto* velocities = step.velocities;
    Kokkos::parallel_for("normal_drag_rows", range, KOKKOS_LAMBDA(std::size_t i) {
        auto& row = nodes[i];
        row.begin = row.end = 0;
        row.relative_drag = 1;
        row.drive = {};
        if (i >= view.runtime.control->count || !view.cells[i].movable || view.cells[i].outside) return;
        const auto& v = velocities[i].axes;
        row.drive = {v[0], v[1]};
        if (!prepared)
        {
            prepare_spatial_drive(view, cell_slot(i), velocities, density, nx, ny, nz, nv,
                                  spacing, dt, epoch, law.alignment_per_min);
            const auto active = view.kinematics.motility(cell_slot(i));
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
                    resident_set_bits(&view.runtime.control->exhausted, invalid_sheet_geometry, false);
                }
            }
            next += entries;
        });
    Kokkos::parallel_for("normal_drag_faces", range, KOKKOS_LAMBDA(std::size_t i) {
        auto& row = nodes[i];
        auto k = row.begin;
        if (k == row.end) return;
        voronoi::visit_edges<true>(sheet, cell_slot(i), law.radius_um, [&](cell_slot j, const voronoi::edge& face) {
            if (k < row.end)
                links[k] = voronoi::dissipative_link::across(j, face, scale);
            ++k;
        });
        if (k != row.end)
        {
            row.end = row.begin;
            resident_set_bits(&view.runtime.control->exhausted, invalid_sheet_geometry, false);
        }
    });
    system.solve(count);
    Kokkos::parallel_for("normal_drag_commit", range, KOKKOS_LAMBDA(std::size_t i) {
        if (i >= view.runtime.control->count) return;
        const auto v = nodes[i].velocity;
        if (!(fabs(v.x) <= largest_real && fabs(v.y) <= largest_real))
            resident_set_bits(&view.runtime.control->exhausted, invalid_sheet_geometry, false);
        velocities[i] = {{real(v.x), real(v.y), 0}};
    });
}
}

void add_sheet_forces(gpu_resident_cells& p, real dt)
{
    const auto& field = p.execution.field;
    p.sheet.apply({p.view, p.keys.mechanics_index, p.execution.motion.mechanics_grid, p.kinematics.velocities.data(),
                   field.concentrations.data(), field.p.nx, field.p.ny, field.p.nz, field.p.nv,
                   p.execution.spacing, static_cast<std::size_t>(p.execution.work_rows), p.clocks.mechanics_epoch, dt});
}

void sheet_workspace::apply(const sheet_step& step)
{
    const auto law = this->law;
    const auto& bins = step.bins;
    const auto view = step.cells;
    const sheet_neighborhood sheet{step.grid, bins.occupied(), bins.ranges, bins.sorted_slots,
                                   view.locations, view.cells.data(), view.plate, 2 * law.radius_um};
    const auto rows = RowRange(ExecutionSpace{}, 0, step.count);
    auto* control = view.runtime.control;
    auto* shapes = geometry.data();
    auto* velocities = step.velocities;
    const auto basal = view.footprints;
    const bool prepare = law.prepares_drive();
    const auto* density = step.density;
    const auto nx = step.nx, ny = step.ny, nz = step.nz, nv = step.nv;
    const auto spacing = step.spacing;
    const auto epoch = step.epoch;
    const auto dt = step.dt;
    Kokkos::parallel_for("sheet_shapes", rows, KOKKOS_LAMBDA(std::size_t i) {
        if (i >= control->count || !sheet.included(i)) return;
        const auto cell = voronoi::measure(sheet, cell_slot(i), law.radius_um);
        if (!(cell.area > 0 && cell.area <= largest_real && cell.perimeter <= largest_real))
            resident_set_bits(&control->exhausted, invalid_sheet_geometry, false);
        shapes[i] = cell;
    });
    Kokkos::parallel_for("sheet_forces", rows, KOKKOS_LAMBDA(std::size_t i) {
        if (i >= control->count || !sheet.included(i) || !sheet.cells[i].movable) return;
        const auto load = sheet.cells[i].death < 0 ? basal.traction(i) : real(0);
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
            const auto preferred = view.kinematics.motility(cell_slot(i));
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
        resolve_normal_drag(step, sheet, dissipation, shapes, law);
}
} // namespace BioFVM
