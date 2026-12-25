#pragma once

#include "gpu/device_buffer.h"
#include "simulation/field/device.h"
#include "simulation/field/device/fluid/well_column.h"
#include "simulation/field/device/fluid/circulation.h"
#include "simulation/field/device/mesh/well_mesh.h"
#include "simulation/field/device/chemistry/extracellular.h"

namespace BioFVM
{
struct Fixed_Face_Work
{
    Fixed_Field_Face boundary;
    unsigned int later_faces;
};

// Device ownership common to the simulation and isolated kernel tests.
struct gpu_field
{
    gpu_field(const gpu_solver_params& params, unsigned int count = 1);

    device_group devices;
    device_scope transport = device_scope::primary;

    gpu_telemetry telemetry;
    struct { unsigned int nx, ny, nz, ns, nv; } p{};
    spatial_dimension dimension;
    device_buffer<real> concentrations;
    device_buffer<real> diffusion_scale, decay;
    device_buffer<real> denom_x, cx, denom_y, cy, denom_z, cz;
    device_buffer<unsigned int> diffusing, non_diffusing;
    device_buffer<Fixed_Face_Work> fixed_faces;
    device_buffer<vessel_exchange> vessels;
    device_buffer<fiber_direction> fibers;
    std::vector<Fixed_Face_Work> scheduled_faces;
    std::vector<Boundary_Change> boundary_schedule;
    std::size_t next_boundary_change = 0;
    std::vector<Medium_Change> medium_schedule;
    well_fluid_state liquid;
    well_column column;
    well_circulation circulation;
    well_mesh mesh;
    extracellular_chemistry chemistry;
    std::size_t next_medium_change = 0;
    resident_buffer_parameters buffer;
    unsigned int fixed_face_blocks = 0;
    unsigned int nd = 0, nn = 0;
};

inline constexpr unsigned int fixed_face_threads = 128;
enum class fixed_face_finalization { after_lod, after_exchange };
void deliver_locally(gpu_field& field, const liquid_event& event, const fluid_transfer& transfer,
                     std::vector<Medium_Receipt>* receipts);
void enqueue_vessel_exchange(gpu_field& field);
void enqueue_fixed_field_faces(gpu_field& field);
void enqueue_LOD(gpu_field* field,
    fixed_face_finalization finalization = fixed_face_finalization::after_lod);
} // namespace BioFVM
