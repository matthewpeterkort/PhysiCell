#include "simulation/field/device/fluid/circulation.h"
#include "gpu/execution.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace BioFVM
{
void well_circulation::initialize(const gpu_solver_params& params)
{
    const auto& program = params.fluid;
    if (program.regions.empty()) return;
    dt = params.diffusion_dt;
    opening_ml = program.initial_ml;
    voxels = params.nv;
    for (const auto& region : program.regions)
        largest_rate = std::max(largest_rate, region.turnover_per_min);
    regions.upload(program.regions);
    inlets.upload(program.inlets);
    next.reserve(program.regions.size() * params.ns);
}

void well_circulation::transport(real* concentrations, const fluid_snapshot& fill)
{
    const auto interval = dt * (opening_ml / fill.volume_ml);
    const double needed = std::max(1.0, std::ceil(largest_rate * interval));
    if (!std::isfinite(needed) || needed > std::numeric_limits<unsigned int>::max())
        throw std::overflow_error("Well circulation exceeds representable substeps");
    const double dt_slice = interval / needed;
    const auto* rows = regions.data();
    const auto* links = inlets.data();
    const auto count = regions.capacity();
    const auto pitch = voxels;
    auto* buffer = next.data();
    const RowRange range(ExecutionSpace{}, 0, next.capacity());
    for (unsigned int pass = 0; pass < static_cast<unsigned int>(needed); ++pass)
    {
        Kokkos::parallel_for("circulation_inflow", range, KOKKOS_LAMBDA(std::size_t flat) {
            const auto row = rows[flat % count];
            const auto* values = concentrations + flat / count * pitch;
            const double before = values[row.target];
            double change{};
            for (auto i = row.first; i < row.end; ++i)
                change += links[i].fraction * (double(values[links[i].source]) - before);
            buffer[flat] = real(fmax(0.0, before + fmin(1.0, dt_slice * row.turnover_per_min) * change));
        });
        Kokkos::parallel_for("circulation_commit", range, KOKKOS_LAMBDA(std::size_t flat) {
            concentrations[flat / count * pitch + rows[flat % count].target] = buffer[flat];
        });
    }
}
}
