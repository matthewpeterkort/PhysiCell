#pragma once

#include "../device_buffer.cuh"
#include "../field.h"

namespace BioFVM
{
// Device ownership common to the simulation and isolated kernel tests.
struct gpu_field
{
    gpu_field(const gpu_solver_params& params, unsigned int count = 1);

    device_group devices;
    device_scope transport = device_scope::primary;

    gpu_telemetry telemetry;
    struct { unsigned int nx, ny, nz, ns, nv; } p{};
    device_buffer<double> concentrations;
    device_buffer<double> diffusion_scale, decay;
    device_buffer<double> denom_x, cx, denom_y, cy, denom_z, cz;
    device_buffer<unsigned int> diffusing, non_diffusing;
    unsigned int nd = 0, nn = 0;
};

void enqueue_3D_LOD(gpu_field* field);
} // namespace BioFVM
