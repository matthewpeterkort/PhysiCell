#include "simulation/field/setup/pack.h"

#include "simulation/field/host/microenvironment.h"
#include "simulation/numerics/vector_math.h"

#include <algorithm>

namespace BioFVM
{
gpu_solver_params resident_diffusion_parameters(const Microenvironment& field, double dt)
{
    gpu_solver_params params;
    params.nx = field.mesh.x_coordinates.size();
    params.ny = field.mesh.y_coordinates.size();
    params.nz = field.mesh.z_coordinates.size();
    params.ns = field.number_of_densities();
    params.nv = field.number_of_voxels();
    params.fixed_faces = field.options.fixed_faces;
    params.boundary_schedule = field.options.boundary_schedule;
    params.medium_schedule = field.options.medium_schedule;
    params.fluid = field.options.fluid;
    params.diffusion_dt = dt;
    if (params.fluid.layers > 1 || params.fluid.floor.wet_columns)
        params.diffusion_um2_per_min = field.diffusion_coefficients;
    const auto& buffer = field.options.buffer;
    params.buffer.active = buffer.active;
    params.buffer.share_voxel_response = buffer.share_voxel_response;
    params.buffer.acid_substrate = buffer.acid_substrate;
    params.buffer.initial_ph = real(buffer.initial_ph);
    params.buffer.water_p_kw = real(buffer.water_p_kw);
    params.buffer.component_count = static_cast<unsigned int>(buffer.components.size());
    params.buffer.components.reserve(buffer.components.size());
    for (const auto& component : buffer.components)
        params.buffer.components.push_back({real(component.pka), real(component.total_mM), real(component.co2_mM)});
    params.vessels = field.options.vessels;
    params.fibers = field.options.fibers;
    params.dimension = model_dimension(field.options.simulate_2D);

    // Keep the operation order of the reference LOD coefficient setup.
    params.c1 = field.diffusion_coefficients;
    params.c1 *= dt;
    params.c1 /= field.mesh.dx;
    params.c1 /= field.mesh.dx;
    auto decay = field.decay_rates;
    decay *= dt;
    decay /= active_axes(params.dimension);
    params.axis_decay = decay;

    std::vector<double> center(params.ns, 1.0);
    std::vector<double> edge = center;
    center += params.c1;
    center += params.c1;
    center += decay;
    edge += params.c1;
    edge += decay;

    auto negative_diffusion = params.c1;
    negative_diffusion *= -1.0;
    const auto setup_axis = [&](unsigned int length, std::vector<double>& denom, std::vector<double>& c) {
        denom.reserve(static_cast<std::size_t>(length) * params.ns);
        c.reserve(static_cast<std::size_t>(length) * params.ns);
        std::vector<double> previous(params.ns);
        std::vector<double> diagonal(params.ns);
        for (unsigned int i = 0; i < length; ++i)
        {
            diagonal = (i == 0 || i + 1 == length) ? edge : center;
            if (length == 1)
            {
                std::fill(diagonal.begin(), diagonal.end(), 1.0);
                diagonal += decay;
            }
            if (i)
                axpy(&diagonal, params.c1, previous);
            previous = negative_diffusion;
            previous /= diagonal;
            denom.insert(denom.end(), diagonal.begin(), diagonal.end());
            c.insert(c.end(), previous.begin(), previous.end());
        }
    };
    setup_axis(params.nx, params.denom_x, params.cx);
    setup_axis(params.ny, params.denom_y, params.cy);
    if (!is_planar(params.dimension))
        setup_axis(params.nz, params.denom_z, params.cz);

    for (unsigned int s = 0; s < params.ns; ++s)
        if (field.diffusion_coefficients[s] == 0.0)
        {
            const auto factor = 1.0 + decay[s];
            params.nodiff_subs.push_back(s);
            params.nodiff_decay.push_back(1.0 / (factor * factor * (is_planar(params.dimension) ? 1.0 : factor)));
        }
        else
            params.diff_subs.push_back(s);
    return params;
}

Device_Field prepare_device_field(const Microenvironment& field, double dt, unsigned int devices)
{
    auto device = make_device_field(resident_diffusion_parameters(field, dt), devices);
    const auto values = field.initial_concentrations();
    if (field.has_spatial_initial_field())
        upload_field(*device, values);
    else if (values.empty())
        fill_field(*device, std::vector<real>(field.number_of_densities(), 0.0));
    else
        fill_field(*device, values);
    return device;
}
}
