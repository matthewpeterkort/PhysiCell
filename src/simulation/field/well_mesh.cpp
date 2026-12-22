#include "well_mesh.h"
#include "storage.h"
#include "gpu/execution.h"

#include <cmath>

namespace BioFVM
{
void well_mesh::initialize(const gpu_solver_params& params)
{
    const auto& plan = params.fluid;
    if (!plan.wet_columns) return;
    const auto plane = params.nx * params.ny;
    dx = plan.dx;
    dy = plan.dy;
    area_per_site = plan.area_um2 / plan.wet_columns;
    std::vector<wet_column> columns(plane);
    std::vector<unsigned int> active;
    active.reserve(plan.wet_columns);
    const auto reference = dx * dy * plan.grid_depth_um;
    for (unsigned int i = 0; i < plane; ++i)
    {
        const auto share = plan.column_fraction[i];
        if (!share) continue;
        const auto ratio = real(share * plan.initial_ml * 1e12 / reference);
        columns[i] = {share * plan.wet_columns, ratio, real(1) / ratio};
        active.push_back(i);
    }
    const floor_grid outline{plan.xmin, plan.ymin, dx, dy, plan.center_x, plan.center_y,
                             plan.radius, params.nx, params.ny, plan.wet_columns};
    floor = {{sizes.upload(columns), plane}, wet.upload(active), grid.upload(std::span(&outline, 1))};
    for (const auto s : params.diff_subs)
        mobile.push_back({s, params.diffusion_dt * params.diffusion_um2_per_min.at(s), params.axis_decay.at(s)});
    if (!mobile.empty()) incoming.reserve(params.nv);
}

namespace
{
// Finite-volume backward Euler on one axis. Adjacent lateral cells share
// the smaller liquid face. A zero-height column ends a no-flux segment.
// Store one eliminated coefficient per voxel and reuse across all fields.
struct well_sweep
{
    real* values;
    double* incoming;
    const wet_column* columns;
    unsigned int plane, length, stride;
    double rate, loss;
    bool vertical;

    KOKKOS_FUNCTION void operator()(std::size_t line) const
    {
        const auto first = line % stride + (line / stride) * length * stride;
        double previous{}, conductance{}, carry{};
        for (unsigned int i = 0; i < length; ++i)
        {
            const auto index = first + i * stride;
            const auto h = columns[index % plane].depth_scale;
            if (!(h > 0))
            {
                values[index] = 0;
                incoming[index] = 0;
                conductance = carry = 0;
                continue;
            }
            incoming[index] = conductance;
            const double capacity = h * (1 + loss) + conductance;
            const double before = values[index];
            const auto change = (previous - before) * conductance - before * (h * loss) + carry;
            values[index] = real(fmax(0.0, before + change / capacity));
            previous = values[index];
            carry = change - (previous - before) * capacity;
            const auto next = i + 1 < length ? columns[(index + stride) % plane].depth_scale : 0.;
            const auto face = vertical ? rate / h : rate * fmin(h, next);
            conductance = capacity * (face / (capacity + face));
        }
        double leaving{};
        for (auto i = length; i > 0; --i)
        {
            const auto index = first + (i - 1) * stride;
            const auto h = columns[index % plane].depth_scale;
            if (!(h > 0))
            {
                leaving = carry = 0;
                continue;
            }
            const auto capacity = h * (1 + loss) + incoming[index];
            const double before = values[index];
            const auto change = (previous - before) * leaving + carry;
            values[index] = real(fmax(0.0, before + change / capacity));
            previous = values[index];
            carry = change - (previous - before) * capacity;
            leaving = incoming[index];
        }
    }
};
}

void well_mesh::diffuse(gpu_field& field) const
{
    const auto& g = field.p;
    const auto depth = field.liquid.capture().depth_um() / g.nz;
    for (const auto& c : mobile)
    {
        const auto solve = [&](unsigned int length, unsigned int stride, double rate, bool vertical) {
            const well_sweep sweep{field.concentrations.data() + std::size_t(c.index) * g.nv,
                                   incoming.data(), sizes.data(), floor.section.plane, length, stride,
                                   rate, vertical ? 0.0 : c.decay, vertical};
            Kokkos::parallel_for("wet_diffusion", RowRange(ExecutionSpace{}, 0, g.nv / length), sweep);
        };
        solve(g.nx, 1, c.displacement * dy / (area_per_site * dx), false);
        solve(g.ny, g.nx, c.displacement * dx / (area_per_site * dy), false);
        if (g.nz > 1) solve(g.nz, g.nx * g.ny, c.displacement / (depth * depth), true);
    }
}
}
