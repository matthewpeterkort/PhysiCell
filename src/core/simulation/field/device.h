#pragma once

#include "simulation/geometry.h"
#include "simulation/precision.h"
#include "simulation/field/host/boundary.h"
#include "simulation/field/host/vascular_supply.h"
#include "simulation/field/records/mesh/fiber.h"
#include "simulation/field/records/chemistry/buffer_parameters.h"

// Field storage, diffusion solver, and transfer telemetry API.
#include <vector>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace BioFVM {

class Microenvironment;

// Host callers can hold a device field without including Kokkos headers.
struct gpu_field;
struct Gpu_Field_Deleter
{
    void operator()(gpu_field* field) const noexcept;
};

using Device_Field = std::unique_ptr<gpu_field, Gpu_Field_Deleter>;

// Geometry + precomputed Thomas coefficients needed by the device solver.
// Coefficient arrays are flattened SoA: index [axis_coord * ns + s], matching
// the input produced by the model compiler.
struct gpu_solver_params
{
    unsigned int nx = 0, ny = 0, nz = 0; // grid dimensions
    unsigned int ns = 0;                 // number of substrates (densities)
    unsigned int nv = 0;                 // nx*ny*nz voxels

    // Per-substrate constant c1 = dt*D/dx^2 (length ns).
    std::vector<double> c1;
    std::vector<double> axis_decay; // dt * decay rate divided by the number of sweeps.

    // Thomas forward-elimination denominators and back-substitution coeffs,
    // flattened [coord*ns + s] for each axis.
    std::vector<double> denom_x, cx;   // length nx*ns
    std::vector<double> denom_y, cy;   // length ny*ns
    std::vector<double> denom_z, cz;   // length nz*ns

    // Indices of substrates that actually diffuse (D>0); the solver only sweeps
    // these. Non-diffusing substrates get a scalar decay factor instead.
    std::vector<unsigned int> diff_subs;
    std::vector<unsigned int> nodiff_subs;
    std::vector<double>       nodiff_decay; // Per-substrate product of the sweep decay factors.
    std::vector<Fixed_Field_Face> fixed_faces;
    std::span<const Boundary_Change> boundary_schedule;
    std::span<const Medium_Change> medium_schedule;
    fluid_program fluid;
    double diffusion_dt{};
    std::vector<double> diffusion_um2_per_min;
    resident_buffer_parameters buffer;
    std::span<const vessel_exchange> vessels;
    std::span<const fiber_direction> fibers;
    spatial_dimension dimension = spatial_dimension::space_xyz;
};

struct gpu_telemetry
{
    unsigned long long uploads = 0;
    unsigned long long downloads = 0;
    unsigned long long field_bytes = 0;
};

[[nodiscard]] Device_Field make_device_field(const gpu_solver_params& params, unsigned int devices = 1);
void advance_boundary_schedule(gpu_field& field, double step);
void advance_medium_schedule(gpu_field& field, double step, std::vector<Medium_Receipt>* receipts);
std::size_t medium_schedule_cursor(const gpu_field& field);
void restore_medium_schedule_cursor(gpu_field& field, std::size_t cursor);
void report_device_work(const gpu_field& field);
const gpu_telemetry& field_telemetry(const gpu_field& field) noexcept;
void upload_field(gpu_field& field, std::span<const real> concentrations);
void fill_field(gpu_field& field, std::span<const real> uniform_values);
void download_snapshot_field(gpu_field& field, std::span<real> concentrations);

} // namespace BioFVM
