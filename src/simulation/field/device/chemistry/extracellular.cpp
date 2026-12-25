#include "simulation/field/device/chemistry/extracellular.h"
#include "simulation/primitives/reactions/reversible_binding.h"
#include "gpu/execution.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace BioFVM
{
namespace
{
std::size_t checked_size(std::size_t rows, std::size_t width)
{
    if (rows && width > std::numeric_limits<std::size_t>::max() / rows)
        throw std::length_error("Extracellular chemistry storage exceeds addressable size");
    return rows * width;
}

template<class T>
struct bath_table
{
    const T* data;
    std::size_t size;
    explicit bath_table(const device_buffer<T>& items) : data(items.data()), size(items.capacity()) {}
    KOKKOS_FUNCTION const T& operator[](std::size_t index) const { return data[index]; }
};

struct strided_row
{
    double* base;
    std::size_t stride;
    KOKKOS_FUNCTION double& operator[](std::size_t index) const { return base[index * stride]; }
    KOKKOS_FUNCTION strided_row skip(std::size_t n) const { return {base + n * stride, stride}; }
};

struct local_bath
{
    bath_table<bath_species> species;
    bath_table<mobile_pair> pairs;
    bath_table<soluble_conversion> conversion;
    bath_table<mobile_product> products;
    bath_table<adsorption_site> sites;
    const double* capacity;
    surface_state* surface;
    double* extent;
    std::size_t plane, count;

    // Opening amounts are authoritative for all requests. Products of
    // accepted extents become available in the following substep.
    KOKKOS_FUNCTION void react(std::size_t voxel, double dt, double volume, strided_row amount) const
    {
        auto demand = amount.skip(species.size);
        auto request = demand.skip(species.size);
        for (std::size_t i = 0; i < species.size; ++i) demand[i] = 0;
        for (std::size_t i = 0; i < pairs.size; ++i)
        {
            const auto& p = pairs[i];
            const auto dx = BioFVM::primitives::binding_extent(amount[p.solute], amount[p.partner], amount[p.complex],
                                           p.association / volume, p.dissociation, dt);
            request[i] = dx;
            if (dx < 0)
                demand[p.complex] -= dx;
            else
            {
                demand[p.solute] += dx;
                demand[p.partner] += dx;
            }
        }
        for (std::size_t i = 0; i < conversion.size; ++i)
        {
            const auto& p = conversion[i];
            const double converted = amount[p.reactant] * -expm1(-dt * p.rate);
            request[pairs.size + i] = converted;
            demand[p.reactant] += converted;
        }
        const auto contact = voxel < plane ? sites.size : 0;
        for (std::size_t i = 0; i < contact; ++i)
        {
            const auto offset = i * plane + voxel;
            const auto& p = sites[i];
            auto& state = surface[offset];
            const auto lost = state.bound * -expm1(-dt * p.loss);
            state.lost += lost;
            state.bound -= lost;
            const auto dx = BioFVM::primitives::binding_extent(amount[p.solute], fmax(0., capacity[offset] - state.bound),
                                           state.bound, p.association / volume, p.dissociation, dt);
            request[pairs.size + conversion.size + i] = dx;
            if (dx > 0) demand[p.solute] += dx;
        }

        for (std::size_t i = 0; i < species.size; ++i)
            demand[i] = demand[i] > amount[i] ? amount[i] / demand[i] : 1.;
        for (std::size_t i = 0; i < pairs.size; ++i)
        {
            const auto& p = pairs[i];
            const double fraction = request[i] < 0 ? demand[p.complex] : fmin(demand[p.solute], demand[p.partner]);
            const auto dx = request[i] * fraction;
            amount[p.solute] -= dx;
            amount[p.partner] -= dx;
            amount[p.complex] += dx;
            extent[i * count + voxel] += dx;
        }
        for (std::size_t i = 0; i < conversion.size; ++i)
        {
            const auto& p = conversion[i];
            const double converted = request[pairs.size + i] * demand[p.reactant];
            amount[p.reactant] -= converted;
            for (auto j = p.first; j < p.end; ++j)
                amount[products[j].species] += products[j].coefficient * converted;
            extent[(pairs.size + i) * count + voxel] += converted;
        }
        for (std::size_t i = 0; i < contact; ++i)
        {
            const auto& p = sites[i];
            const auto dx = request[pairs.size + conversion.size + i];
            const auto committed = dx > 0 ? dx * demand[p.solute] : dx;
            amount[p.solute] -= committed;
            surface[i * plane + voxel].bound += committed;
        }
        for (std::size_t i = 0; i < species.size; ++i) amount[i] = fmax(0., amount[i]);
    }
};
}

void extracellular_chemistry::initialize(const gpu_solver_params& p)
{
    const auto& plan = p.fluid.chemistry;
    count = p.nv;
    if (!plan.enabled()) return;
    substeps = plan.substeps;
    plane = p.nx * p.ny;
    liquid_sites = static_cast<std::size_t>(p.fluid.floor.wet_columns ? p.fluid.floor.wet_columns : plane) * p.nz;
    species.upload(plan.species);
    binding.upload(plan.binding);
    conversions.upload(plan.conversions);
    products.upload(plan.products);
    adsorption.upload(plan.adsorption);
    capacity.upload(plan.capacity);
    std::vector<surface_state> wall(plan.capacity.size());
    for (std::size_t i = 0; i < wall.size(); ++i) wall[i] = plan.initial(i, plane);
    surface.upload(wall);
    extent.reserve(checked_size(plan.channels.size(), count));
    if (extent.capacity()) fill_bytes(extent.data(), 0, extent.capacity() * sizeof(double));
    if constexpr (sizeof(real) < sizeof(double))
    {
        residual.reserve(checked_size(plan.species.size(), count));
        if (residual.capacity()) fill_bytes(residual.data(), 0, residual.capacity() * sizeof(float));
    }

    // Bound scratch independent of grid size. Two species columns and
    // one request per process share a 4 MiB batch across all substeps.
    const auto width = 2 * plan.species.size() + plan.channels.size() + plan.sites.size();
    constexpr auto doubles = 4u * 1024u * 1024u / sizeof(double);
    batch = std::min(count, std::max<std::size_t>(1, doubles / width));
    scratch.reserve(checked_size(batch, width));
}

void extracellular_chemistry::advance(real* values, well_section section, double volume_ml, double dt)
{
    const local_bath program{bath_table(species), bath_table(binding), bath_table(conversions), bath_table(products),
                             bath_table(adsorption), capacity.data(), surface.data(), extent.data(), plane, count};
    const double mean = volume_ml * 1e9 / liquid_sites;
    auto* work = scratch.data();
    const auto stride = batch;
    const auto steps = substeps;
    const auto rounding = roundoff();
    for (std::size_t base = 0; base < count; base += stride)
    {
        const auto n = std::min(count - base, stride);
        Kokkos::parallel_for("extracellular_reactions", RowRange(ExecutionSpace{}, 0, n), KOKKOS_LAMBDA(std::size_t row) {
            const auto voxel = base + row;
            const double volume = section.columns ? mean * section.columns[voxel % section.plane].depth_scale : mean;
            if (!(volume > 0)) return;
            const strided_row amount{work + row, stride};
            for (std::size_t i = 0; i < program.species.size; ++i)
            {
                const auto& s = program.species[i];
                amount[i] = rounding.row(values, i).load(voxel) * volume / s.units_per_mM;
            }
            for (unsigned int step = 0; step < steps; ++step)
                program.react(voxel, dt / steps, volume, amount);
            for (std::size_t i = 0; i < program.species.size; ++i)
            {
                const auto& s = program.species[i];
                rounding.row(values, i).store(voxel, amount[i] * s.units_per_mM / volume);
            }
        });
    }
}

void extracellular_chemistry::capture(extracellular_snapshot& out) const
{
    out.surface.resize(surface.capacity());
    out.extent.resize(extent.capacity());
    if (!out.surface.empty()) surface.download(out.surface);
    if (!out.extent.empty()) extent.download(out.extent);
}
}
