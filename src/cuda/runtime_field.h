#pragma once

// Field storage, diffusion solver, and transfer telemetry API.
#include <vector>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace BioFVM {

class Microenvironment;

// Opaque per-microenvironment GPU state. The definition is private to the .cu
// translation unit so that callers never need a CUDA toolkit to include this
// header.
struct gpu_field;

// Geometry + precomputed Thomas coefficients needed by the device solver.
// Coefficient arrays are flattened SoA: index [axis_coord * ns + s], matching
// the layout already built in BioFVM_solvers.cpp.
struct gpu_solver_params
{
    unsigned int nx = 0, ny = 0, nz = 0; // grid dimensions
    unsigned int ns = 0;                 // number of substrates (densities)
    unsigned int nv = 0;                 // nx*ny*nz voxels

    // Per-substrate constant c1 = dt*D/dx^2 (length ns).
    std::vector<double> c1;

    // Thomas forward-elimination denominators and back-substitution coeffs,
    // flattened [coord*ns + s] for each axis.
    std::vector<double> denom_x, cx;   // length nx*ns
    std::vector<double> denom_y, cy;   // length ny*ns
    std::vector<double> denom_z, cz;   // length nz*ns

    // Indices of substrates that actually diffuse (D>0); the solver only sweeps
    // these. Non-diffusing substrates get a scalar decay factor instead.
    std::vector<unsigned int> diff_subs;
    std::vector<unsigned int> nodiff_subs;
    std::vector<double>       nodiff_decay; // per nodiff substrate: 1/(1+c2)^3
};

struct gpu_telemetry
{
    unsigned long long uploads = 0;
    unsigned long long downloads = 0;
    unsigned long long field_bytes = 0;
    unsigned long long secretion_bytes = 0;
    unsigned long long secretion_rebuilds = 0;
    unsigned long long secretion_patches = 0;
    unsigned long long secretion_motion_rebuilds = 0;
    unsigned long long gradient_bytes = 0;
    unsigned long long gradient_snapshot_downloads = 0;
    unsigned long long motility_updates = 0;
    unsigned long long motility_bytes = 0;
    unsigned long long motion_updates = 0;
    unsigned long long motion_bytes = 0;
    unsigned long long shared_motion_updates = 0;
    unsigned long long shared_motion_bytes = 0;
    unsigned long long pair_forces = 0;
    unsigned long long rule_evaluations = 0;
    unsigned long long pair_bytes = 0;
    unsigned long long rule_bytes = 0;
    unsigned long long interaction_bytes = 0;
    unsigned long long spring_bytes = 0;
    unsigned long long phenotype_bytes = 0;
    unsigned long long lifecycle_bytes = 0;

    void reset() { *this = {}; }
};

const gpu_telemetry& gpu_field_telemetry(const gpu_field* g);

// ---- backend lifecycle ------------------------------------------------------

// Allocate device buffers for params.nv * params.ns doubles plus scratch, and
// copy the (small) coefficient arrays to the device once. Returns an opaque
// handle owned by the caller; free with gpu_field_free.
gpu_field* gpu_field_alloc(const gpu_solver_params& params);
void       gpu_field_free( gpu_field* g );

// Host SoA <-> device transfers. `host_soa` is the contiguous SoA buffer
// (soa[s*nv + v]) already maintained by Microenvironment.
void gpu_upload( gpu_field* g, const double* host_soa );
void gpu_fill_field(gpu_field* g, const std::vector<double>& values);
void gpu_download( gpu_field* g, double* host_soa );
// Sequential slices form one logical field readback, counted at its first voxel.
void gpu_download_field_slice(gpu_field* g, unsigned int first, unsigned int count, double* host_soa);


// ---- solve ------------------------------------------------------------------

// Perform one full 3D LOD diffusion-decay step on whatever buffer is currently
// authoritative on the device. Dirichlet nodes are enforced via the boolean
// mask uploaded through gpu_set_dirichlet (host length nv; true = fixed).
void gpu_set_dirichlet( gpu_field* g, const char* host_mask /*len nv, or null*/ );
void gpu_solve_3D_LOD( gpu_field* g );

// True when this build actually targets a CUDA device (vs. the CPU fallback).
bool gpu_backend_is_cuda();

// Lightweight global counters of full-field host<->device transfers, for benchmarking
// the residency optimization (a resident steady state should show zero per step).
// gpu_transfer_bytes accumulates field bytes moved (uploads + downloads).
unsigned long long gpu_field_upload_count(const gpu_field* g);
unsigned long long gpu_field_download_count(const gpu_field* g);
unsigned long long gpu_field_transfer_bytes(const gpu_field* g);
unsigned long long gpu_secretion_transfer_bytes(const gpu_field* g);
unsigned long long gpu_secretion_layout_rebuild_count(const gpu_field* g);
unsigned long long gpu_secretion_layout_patch_count(const gpu_field* g);
unsigned long long gpu_secretion_motion_rebuild_count(const gpu_field* g);
void gpu_finish_pending_work();
void gpu_reset_transfer_counters(gpu_field* g);


} // namespace BioFVM
