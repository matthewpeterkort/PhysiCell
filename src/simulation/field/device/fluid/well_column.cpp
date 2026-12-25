#include "simulation/field/device/fluid/well_column.h"
#include "gpu/execution.h"
#include "simulation/field/device/storage.h"

#include <cmath>
#include <numeric>
#include <stdexcept>

namespace BioFVM
{
void well_column::initialize(const gpu_solver_params& params)
{
    if (!params.fluid.enabled()) return;
    layers = params.fluid.layers;
    plane = params.nx * params.ny;
    wet = params.fluid.floor.wet_columns ? params.fluid.floor.wet_columns : plane;
    dt = params.diffusion_dt;
    diffusivity = params.diffusion_um2_per_min;
    gases = params.fluid.gases;
    for (const auto& gas : gases)
        units.push_back(params.fluid.field_units_per_mM.at(gas.substrate));
    if (!gases.empty()) exchanged.upload(std::vector<double>(gases.size() * plane));
}

void well_column::update_sweep(double depth)
{
    if (!layered() || depth == previous_depth) return;
    const auto spacing = depth / layers;
    std::vector<layer_weight> factors(layers * diffusivity.size());
    for (std::size_t s = 0; s < diffusivity.size(); ++s)
    {
        const auto a = dt * diffusivity[s] / (spacing * spacing);
        if (!std::isfinite(a)) throw std::overflow_error("Liquid diffusion scale overflow");
        double incoming = 0;
        for (unsigned int z = 0; z < layers; ++z)
        {
            factors[s * layers + z] = {incoming, 1.0 / (1.0 + incoming)};
            incoming = (1 + incoming) * (a / (1 + incoming + a));
        }
    }
    weights.upload(factors);
    previous_depth = depth;
}

namespace
{
// No-flux backward Euler, using the normalized Thomas recurrence. A rounded
// eliminated row leaves a small balance in its right hand side. Pass that
// remainder to the adjacent row, including during back substitution.
struct vertical_sweep
{
    real* field;
    const layer_weight* weights;
    const unsigned int* diffusing;
    unsigned int plane, layers;

    KOKKOS_FUNCTION static double blend(real& value, double adjacent, layer_weight w,
                                        double transfer, double& carry)
    {
        const double opening = value;
        const auto change = transfer * (adjacent - opening) + carry;
        value = real(fmax(0.0, opening + w.inverse * change));
        carry = change - (double(value) - opening) * (1 + w.incoming);
        return value;
    }

    KOKKOS_FUNCTION void operator()(std::size_t line) const
    {
        const auto s = std::size_t(diffusing[line / plane]);
        auto* values = field + s * plane * layers + line % plane;
        const auto* coefficient = weights + s * layers;
        double previous = 0, carry = 0;
        for (unsigned int z = 0; z < layers; ++z)
        {
            const auto w = coefficient[z];
            previous = blend(values[z * plane], previous, w, w.incoming, carry);
        }
        double outgoing = 0;
        for (auto z = layers; z > 0; --z)
        {
            const auto w = coefficient[z - 1];
            previous = blend(values[(z - 1) * plane], previous, w, outgoing, carry);
            outgoing = w.incoming;
        }
    }
};
}

void well_column::diffuse(gpu_field& field) const
{
    const vertical_sweep sweep{field.concentrations.data(), weights.data(), field.diffusing.data(), plane, layers};
    field.devices.dispatch(field.transport, plane, [&](const ExecutionSpace& space, auto first, auto count) {
        const auto begin = std::size_t(first) * field.nd;
        Kokkos::parallel_for("well_depth", RowRange(space, begin, begin + std::size_t(count) * field.nd), sweep);
    });
}

void well_column::advance_surface(real* concentrations, const fluid_snapshot& fill, well_section section)
{
    if (!layers) return;
    const auto depth = fill.depth_um();
    if (!section.columns) update_sweep(depth);
    const auto thickness = depth / layers;
    for (std::size_t i = 0; i < gases.size(); ++i)
    {
        const auto& gas = gases[i];
        if (gas.velocity_um_per_min == 0) continue;
        const auto exponent = -dt * gas.velocity_um_per_min / thickness;
        const auto uniform_fraction = -std::expm1(exponent);
        const auto to_fmol = thickness * fill.area_um2 / wet * 0.001 / units[i];
        const auto target = gas.equilibrium;
        auto* top = concentrations + ((std::size_t(gas.substrate) + 1) * layers - 1) * plane;
        auto* ledger = exchanged.data() + i * plane;
        Kokkos::parallel_for("gas_boundary", RowRange(ExecutionSpace{}, 0, plane), KOKKOS_LAMBDA(std::size_t xy) {
            const double height = section.columns ? section.columns[xy].depth_scale : 1.;
            if (!height) return;
            const auto fraction = section.columns ? -expm1(exponent / height) : uniform_fraction;
            const auto before = top[xy];
            const auto after = real(double(before) + fraction * (double(target) - before));
            top[xy] = after;
            ledger[xy] += (double(after) - before) * to_fmol * height;
        });
    }
}

std::vector<double> well_column::net_fmol() const
{
    std::vector<double> result(gases.size());
    if (result.empty()) return result;
    std::vector<double> values(plane);
    for (std::size_t i = 0; i < gases.size(); ++i)
    {
        download_bytes(values.data(), exchanged.data() + i * plane, plane * sizeof(double));
        result[i] = std::accumulate(values.begin(), values.end(), 0.0);
    }
    return result;
}
}
