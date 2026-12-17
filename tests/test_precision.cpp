#include "components/batches.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace BioFVM;

namespace
{
using Field = std::unique_ptr<batch_field, decltype(&batch_field_free)>;

constexpr unsigned int nx = 17, ny = 13, nz = 11;
constexpr unsigned int nv = nx * ny * nz;
constexpr unsigned int diffusion_steps = 10000;

void setup_axis(unsigned int length, double c1, std::vector<double>& denominator,
                std::vector<double>& coefficient)
{
    denominator.resize(length);
    coefficient.resize(length);
    const double center = 1.0 + 2.0 * c1;
    const double edge = 1.0 + c1;
    for (unsigned int i = 0; i < length; ++i)
    {
        auto diagonal = i == 0 || i + 1 == length ? edge : center;
        if (i != 0)
            diagonal += c1 * coefficient[i - 1];
        denominator[i] = diagonal;
        coefficient[i] = -c1 / diagonal;
    }
}

gpu_solver_params make_diffusion_params()
{
    gpu_solver_params params;
    params.nx = nx;
    params.ny = ny;
    params.nz = nz;
    params.ns = 1;
    params.nv = nv;
    params.c1 = {0.1};
    params.axis_decay = {0.0};
    params.diff_subs = {0};
    setup_axis(nx, params.c1[0], params.denom_x, params.cx);
    setup_axis(ny, params.c1[0], params.denom_y, params.cy);
    setup_axis(nz, params.c1[0], params.denom_z, params.cz);
    return params;
}

bool emit(std::string_view kernel, std::size_t index, double value)
{
    if (!std::isfinite(value))
    {
        std::cerr << kernel << " produced a nonfinite result at index " << index << '\n';
        return false;
    }
    std::cout << "SAMPLE " << kernel << ' ' << index << ' ' << value << '\n';
    return true;
}

bool diffusion(Field& field)
{
    std::vector<double> values(nv);
    for (unsigned int k = 0; k < nz; ++k)
        for (unsigned int j = 0; j < ny; ++j)
            for (unsigned int i = 0; i < nx; ++i)
            {
                const auto voxel = i + nx * (j + ny * k);
                values[voxel] = 1.0 + 0.5 * i / nx + 0.25 * j / ny + 0.125 * k / nz;
            }

    batch_upload(field.get(), values.data());
    batch_download(field.get(), values.data());
    double initial_mass = 0.0;
    for (const auto value : values)
        initial_mass += value;

    for (unsigned int step = 0; step < diffusion_steps; ++step)
        batch_solve_3D_LOD(field.get());

    batch_download(field.get(), values.data());
    double final_mass = 0.0;
    for (std::size_t voxel = 0; voxel < values.size(); ++voxel)
    {
        if (!emit("diffusion", voxel, values[voxel]))
            return false;
        final_mass += values[voxel];
    }
    std::cout << "MASS " << initial_mass << ' ' << final_mass << '\n';
    return std::isfinite(initial_mass) && std::isfinite(final_mass);
}

bool rules(Field& field)
{
    constexpr std::array<double, 12> signals{
        0.0, 1e-30, 1e-24, 1e-18, 1e-12, 1e-6, 1e-3, 1.0, 1e3, 1e12, 1e24, 1e30};
    constexpr std::array<double, 12> halves{
        1e-30, 1e-24, 1e-18, 1e-12, 1e-6, 1e-3, 1.0, 1e3, 1e12, 1e18, 1e24, 1e30};
    constexpr std::array<double, 6> powers{0.0, 1.0, 2.0, 10.0, 50.0, 100.0};

    gpu_rule_batch batch;
    std::vector<double> density(nv, 0.0);
    for (const auto signal : signals)
        for (const auto half : halves)
            for (const auto power : powers)
            {
                const auto index = batch.rules.size();
                density[index] = signal;
                batch.signals.push_back({real(1), static_cast<real>(half), static_cast<real>(power), 0,
                                         index % 2 == 0, true});
                batch.rules.push_back({real(0.2), real(0.1), real(0.9), static_cast<unsigned int>(index),
                                       static_cast<unsigned int>(index + 1)});
                batch.jobs.push_back({static_cast<unsigned int>(index), static_cast<unsigned int>(index), false});
            }

    const auto sentinel_index = static_cast<unsigned int>(batch.rules.size());
    batch.signals.push_back({real(1), real(1), real(1), 0, true, false});
    batch.rules.push_back({real(0.2), real(0.1), real(0.9), sentinel_index, sentinel_index + 1});
    batch.jobs.push_back({0, sentinel_index, true});
    batch_upload(field.get(), density.data());
    gpu_evaluate_rules(field.get(), batch);

    for (std::size_t index = 0; index < sentinel_index; ++index)
        if (!emit("rule", index, batch.values[index]))
            return false;
    const auto no_rule = sizeof(real) == 4 ? -largest_real : real(-9e99);
    if (batch.values.back() != no_rule)
    {
        std::cerr << "dead-cell rule applicability did not return the precision-specific sentinel\n";
        return false;
    }
    std::cout << "SENTINEL 1\n";
    return true;
}

bool volume(Field& field)
{
    constexpr std::size_t cases = 128;
    std::vector<gpu_phenotype_input> inputs;
    inputs.reserve(cases);
    for (std::size_t i = 0; i < cases; ++i)
    {
        const auto total = 0.5 + 0.125 * i;
        inputs.push_back({
            static_cast<real>(total),
            static_cast<real>(total * (0.25 + 0.0625 * (i % 8))),
            static_cast<real>(total * (0.125 + 0.03125 * (i % 8))),
            static_cast<real>(0.25 + 0.0625 * (i % 16)),
            static_cast<real>(0.25 + 0.125 * (i % 16)),
            static_cast<real>(0.125 * (i % 5)),
            static_cast<real>(0.125 + 0.0625 * (i % 8)),
            static_cast<real>(0.5 + 0.125 * (i % 8)),
            static_cast<real>(0.5 + 0.125 * (i % 5)),
            static_cast<real>(0.125 + 0.0625 * (i % 5)),
            static_cast<real>(0.0625 + 0.03125 * (i % 5)),
            static_cast<real>(0.0625 + 0.015625 * (i % 7)),
            static_cast<real>(0.015625 + 0.0078125 * (i % 5)),
            static_cast<real>(0.03125 * (i % 8)),
            static_cast<real>(0.015625 * (i % 5)),
            static_cast<real>(0.03125 * (i % 7))});
    }

    std::vector<gpu_phenotype_output> outputs;
    gpu_update_phenotype(field.get(), 0.1, inputs, outputs);
    for (std::size_t cell = 0; cell < outputs.size(); ++cell)
    {
        const auto& output = outputs[cell];
        const std::array<real, 15> components{
            output.total, output.fluid, output.fluid_fraction, output.nuclear, output.nuclear_fluid,
            output.nuclear_solid, output.cytoplasmic, output.cytoplasmic_fluid, output.cytoplasmic_solid,
            output.calcified, output.target_cytoplasmic, output.radius, output.nuclear_radius,
            output.surface_area, output.damage};
        for (std::size_t component = 0; component < components.size(); ++component)
            if (!emit("volume", cell * components.size() + component, components[component]))
                return false;
    }
    return true;
}

bool lifecycle(Field& field)
{
    constexpr real dt = real(0.03);
    constexpr std::array<real, 4> durations{real(0.3), real(1.25), real(10.0), real(40.0)};
    constexpr std::array<real, 5> offsets{real(2.0), real(1.5), real(1.0), real(0.5), real(0.0)};
    gpu_lifecycle_batch batch;
    for (const auto duration : durations)
        for (const auto offset : offsets)
        {
            const auto index = batch.cells.size();
            const auto elapsed = duration - offset * dt;
            batch.links.push_back({real(1) / duration, 1, true, false});
            batch.cells.push_back({1.0, 0.0, {elapsed, static_cast<unsigned int>(index),
                                              static_cast<unsigned int>(index + 1), false, false},
                                   static_cast<gpu_cell_id>(index + 1), 0, 0});
        }
    gpu_evaluate_lifecycle(field.get(), dt, 0, 0, batch);
    for (std::size_t index = 0; index < batch.results.size(); ++index)
    {
        const auto& cell = batch.cells[index];
        const auto decision = batch.results[index].destination == 1 ? 1 : 0;
        std::cout << "LIFE " << index << ' ' << decision << ' '
                  << cell.current_phase.elapsed << ' ' << durations[index / offsets.size()] << ' ' << dt << '\n';
        if (!std::isfinite(batch.results[index].elapsed))
        {
            std::cerr << "lifecycle produced a nonfinite elapsed time at index " << index << '\n';
            return false;
        }
    }
    return true;
}
} // namespace

int main()
{
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::cout << "META " << (uses_kokkos() ? batch_backend() : "host") << ' ' << sizeof(real) * 8 << '\n';
    try
    {
        auto params = make_diffusion_params();
        Field field(batch_field_alloc(params), batch_field_free);
        if (!diffusion(field) || !rules(field) || !volume(field) || !lifecycle(field))
            return EXIT_FAILURE;
    }
    catch (const std::exception& error)
    {
        std::cerr << "precision kernel check failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
