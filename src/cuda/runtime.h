/*
###############################################################################
# BioFVM_diffusion_cuda.h
#
# GPU-resident 3D LOD (Locally One-Dimensional) reaction-diffusion solver for
# BioFVM, with a compile-time backend switch:
#
#   - Built with nvcc (-D BioFVM_USE_CUDA, __CUDACC__ defined):
#       fields live in device memory; the LOD Thomas sweeps run as CUDA kernels.
#
#   - Built with a normal C++ compiler (no CUDA toolkit required):
#       the exact same code path compiles, "device memory" is host memory, and
#       the kernels are plain OpenMP loops that reproduce the current CPU solver
#       bit-for-bit. This lets the implementation be developed and validated on
#       a CPU-only machine and run unchanged on a GPU later.
#
# The solver is "GPU-resident" (Scope B): the SoA density buffer is kept on the
# device across timesteps. A dirty flag (gpu_field::host_dirty) records when the
# host SoA was modified (e.g. by cell secretion/uptake on the CPU) so the next
# solve uploads only when necessary; downloads happen lazily before host reads
# (I/O, gradients). This mirrors the AoS/SoA dirty-bit protocol already present
# in Microenvironment.
###############################################################################
*/

#ifndef __BioFVM_diffusion_cuda_h__
#define __BioFVM_diffusion_cuda_h__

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

struct gpu_gradient_spacing
{
    double dx, dy, dz;
};

// Capture the current field for one gradient epoch and gather [voxel][substrate][axis].
void gpu_capture_gradients(gpu_field* g, gpu_gradient_spacing spacing,
                           const std::vector<unsigned int>& voxels, std::vector<double>& values);
void gpu_download_gradient_snapshot(gpu_field* g, double* host_soa);
unsigned long long gpu_gradient_transfer_bytes(const gpu_field* g);
unsigned long long gpu_gradient_snapshot_download_count(const gpu_field* g);

enum class gpu_motility_bias : unsigned char { none, single, weighted, normalized_weighted };

struct gpu_motility_random
{
    std::uint64_t step = 0;
    unsigned int seed = 0;
    double dt = 0.0;
    bool enabled = false;
};

struct gpu_motility_draw
{
    double persistence_time;
    unsigned int cell_id;
    bool restrict_to_2D;
};

struct gpu_motility_input
{
    gpu_motility_bias mode;
    unsigned int voxel;
    unsigned int substrate;
    unsigned int weight_count;
    std::size_t weight_offset;
    double direction, bias, speed;
    union
    {
        double random_direction[3];
        gpu_motility_draw draw;
    };
    double bias_direction[3];
};

struct gpu_motility_output
{
    double bias_direction[3];
    double velocity[3];
    bool redrawn;
};

// Evaluate motility using the captured gradient epoch.
void gpu_compute_motility(gpu_field* g, gpu_gradient_spacing spacing,
                          const std::vector<gpu_motility_input>& inputs,
                          const std::vector<double>& weights,
                          std::vector<gpu_motility_output>& results,
                          gpu_motility_random random = {});
unsigned long long gpu_motility_update_count(const gpu_field* g);
unsigned long long gpu_motility_transfer_bytes(const gpu_field* g);

struct gpu_motion_grid
{
    double minimum[3], maximum[3], spacing[3];
    unsigned int extent[3];
};

struct gpu_motion_row
{
    double position[3], velocity[3], previous_velocity[3];
    int mechanics_voxel, diffusion_voxel;
};

struct gpu_motion_step
{
    gpu_motion_grid mechanics_grid, diffusion_grid;
    double current_scale, previous_scale;
};

// In-place position integration and voxel lookup on packed cell rows.
void gpu_integrate_motion(gpu_field* g, const gpu_motion_step& step, std::vector<gpu_motion_row>& rows);
unsigned long long gpu_motion_update_count(const gpu_field* g);
unsigned long long gpu_motion_transfer_bytes(const gpu_field* g);

// Shared by pair forces, position integration and secretion key generation.
struct gpu_cell_location
{
    double position[3];
    int mechanics_voxel, diffusion_voxel;
};

struct gpu_pair_cell
{
    double velocity[3], displacement[3];
    double radius, reach, repulsion, adhesion;
    int type;
    bool evaluate, domain_wall;
    int id;
};

struct gpu_pair_voxel_center
{
    double center[3];
};

struct gpu_pair_result
{
    double velocity[3], displacement[3], pressure;
    unsigned int contacts;
};

struct gpu_pair_motion_input
{
    double previous_velocity[3], motility[3];
};

struct gpu_pair_topology
{
    std::vector<unsigned int> offsets, voxels;
    std::vector<gpu_pair_voxel_center> centers;
};

struct gpu_pair_membership
{
    std::vector<unsigned int> offsets, cells;
};

struct gpu_pair_batch
{
    gpu_motion_grid domain{};
    std::vector<gpu_pair_cell> cells;
    std::vector<gpu_cell_location> positions;
    std::vector<double> voxel_reach;
    std::shared_ptr<const gpu_pair_membership> membership;
    std::shared_ptr<const gpu_pair_topology> topology;
    // Type rows come first. An optional per-slot index selects overrides.
    std::vector<double> affinities;
    std::vector<unsigned int> affinity_overrides;
    unsigned int types = 0;
    bool append_affinity_override(std::size_t slot, const std::vector<double>& cell_affinities);
    std::vector<gpu_pair_result> results;
    std::vector<gpu_pair_motion_input> motion_inputs;
    std::vector<gpu_cell_location> motion_outputs;
    std::size_t motion_epoch = 0;
    bool velocity_includes_motility = false;
    std::vector<unsigned int> contact_offsets, contact_cells;
};

struct gpu_spring_velocity
{
    double components[3];
};

struct gpu_spring_batch
{
    std::vector<double> elasticity;
    std::vector<unsigned int> offsets, targets;
    std::vector<gpu_spring_velocity> velocities;
};

struct gpu_attachment_rates
{
    double attach, detach;
    bool eligible;
};

struct gpu_attachment_batch
{
    std::vector<gpu_attachment_rates> rates;
    std::vector<unsigned int> offsets, targets;
    std::vector<unsigned char> attach, detach;
};

void gpu_propose_attachments(gpu_field* g, const gpu_pair_batch& pairs, gpu_attachment_batch& springs,
                             double dt, unsigned int seed, std::uint64_t step);

void gpu_apply_pair_springs(gpu_field* g, gpu_pair_batch& pairs, gpu_spring_batch& springs);

void gpu_compute_pair_forces(gpu_field* g, gpu_pair_batch& batch);
// Continue from the cell rows and force results of the immediately preceding batch.
void gpu_integrate_pair_motion(gpu_field* g, const gpu_motion_step& step, gpu_pair_batch& batch);
unsigned long long gpu_shared_motion_update_count(const gpu_field* g);
unsigned long long gpu_shared_motion_transfer_bytes(const gpu_field* g);
unsigned long long gpu_pair_force_count(const gpu_field* g);
unsigned long long gpu_pair_force_transfer_bytes(const gpu_field* g);

enum class gpu_contact_death : unsigned char { live, apoptotic, necrotic, other };

constexpr unsigned int gpu_no_contact = ~0u;

struct gpu_interaction_cell
{
    double volume, apoptotic_phagocytosis, necrotic_phagocytosis, other_phagocytosis;
    double attack_duration;
    unsigned int id, type, attack_target;
    gpu_contact_death death;
    bool eligible;
};

struct gpu_interaction_rates
{
    double phagocytosis, attack, fusion, immunogenicity;
};

struct gpu_interaction_result
{
    unsigned int ingest, fuse, attack;
    bool stop_attack;
};

struct gpu_interaction_batch
{
    unsigned int types = 0;
    std::vector<gpu_interaction_cell> cells;
    std::vector<gpu_interaction_rates> rates;
    std::vector<gpu_interaction_result> results;
};

void gpu_resolve_interactions(gpu_field* g, const gpu_pair_batch& pairs, gpu_interaction_batch& batch,
                              double dt, unsigned int seed, std::uint64_t step);

unsigned long long gpu_interaction_transfer_bytes(const gpu_field* g);
unsigned long long gpu_spring_transfer_bytes(const gpu_field* g);
unsigned long long gpu_phenotype_transfer_bytes(const gpu_field* g);
unsigned long long gpu_lifecycle_transfer_bytes(const gpu_field* g);

struct gpu_phenotype_input
{
    double total, nuclear, fluid, nuclear_solid, cytoplasmic_solid, calcified;
    double target_fluid, target_nuclear, target_ratio;
    double fluid_rate, nuclear_rate, cytoplasmic_rate, calcification_rate;
    double damage, damage_rate, repair_rate;
};

struct gpu_phenotype_output
{
    double total, fluid, fluid_fraction, nuclear, nuclear_fluid, nuclear_solid;
    double cytoplasmic, cytoplasmic_fluid, cytoplasmic_solid, calcified, target_cytoplasmic;
    double radius, nuclear_radius, surface_area, damage;
};

void gpu_update_phenotype(gpu_field* g, double dt, const std::vector<gpu_phenotype_input>& inputs,
                          std::vector<gpu_phenotype_output>& results);

struct gpu_transformation_cell
{
    unsigned int id, first_rate, end_rate;
};

struct gpu_transformation_batch
{
    std::vector<gpu_transformation_cell> cells;
    std::vector<double> rates;
    std::vector<int> targets;
};

void gpu_evaluate_transformations(gpu_field* g, double dt, unsigned int seed, std::uint64_t step,
                                  gpu_transformation_batch& batch);

struct gpu_division_input
{
    double orientation[3], radius, polarity;
    unsigned int id;
};

struct gpu_division_output
{
    double displacement[3];
};

void gpu_compute_division_displacements(gpu_field* g, unsigned int seed, std::uint64_t step,
                                         const std::vector<gpu_division_input>& inputs,
                                         std::vector<gpu_division_output>& results);

struct gpu_cycle_link
{
    double rate;
    int destination;
    bool fixed_duration, waits_for_rupture;
};

struct gpu_cycle_phase
{
    double elapsed;
    unsigned int first_link, end_link;
    bool divide, remove;
};

struct gpu_death_choice
{
    double rate, relative_rupture;
    gpu_cycle_phase initial_phase;
};

struct gpu_lifecycle_cell
{
    double total_volume, rupture_volume;
    gpu_cycle_phase current_phase;
    unsigned int id, first_death, end_death;
};

struct gpu_lifecycle_result
{
    double elapsed;
    int death_model, destination;
    bool divide, remove;
};

struct gpu_lifecycle_batch
{
    std::vector<gpu_lifecycle_cell> cells;
    std::vector<gpu_cycle_link> links;
    std::vector<gpu_death_choice> deaths;
    std::vector<gpu_lifecycle_result> results;
};

void gpu_evaluate_lifecycle(gpu_field* g, double dt, unsigned int seed, std::uint64_t step,
                            gpu_lifecycle_batch& batch);

struct gpu_rule_signal
{
    double scale, half, power;
    unsigned int substrate;
    bool increases, applies_to_dead;
};

struct gpu_rule
{
    double base, minimum, maximum;
    unsigned int first_signal, end_signal;
};

struct gpu_rule_job
{
    unsigned int voxel, rule;
    bool dead;
};

struct gpu_rule_batch
{
    std::vector<gpu_rule_signal> signals;
    std::vector<gpu_rule> rules;
    std::vector<gpu_rule_job> jobs;
    std::vector<double> values;
};

void gpu_evaluate_rules(gpu_field* g, gpu_rule_batch& batch);
unsigned long long gpu_rule_evaluation_count(const gpu_field* g);
unsigned long long gpu_rule_transfer_bytes(const gpu_field* g);

// ---- secretion / uptake (field stays resident) ------------------------------

// Per-cell secretion/uptake data, packed Structure-of-Arrays for the device.
// For cell c and substrate s the update applied at the cell's voxel is:
//     rho = (rho + temp1[c*ns+s]) / temp2[c*ns+s] + temp_export2[c*ns+s]
// which is exactly Basic_Agent::simulate_secretion_and_uptake on the SoA buffer
// (non-internalized-tracking path).
//
// Rows are ordered by voxel, then by the simulation's agent order.
// Sorting these keys groups by voxel and preserves the original order within a voxel.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::uint64_t gpu_secretion_key(unsigned int voxel, unsigned int row)
{
    return (static_cast<std::uint64_t>(voxel) << 32) | row;
}

struct gpu_secretion_batch
{
    std::vector<std::uint64_t> keys; // active rows in simulation order
    std::vector<unsigned int> changed_voxels;
    bool rebuild_layout = false;
    std::vector<double> temp1;        // length n_cells*ns
    std::vector<double> temp2;        // length n_cells*ns
    std::vector<double> temp_export2; // length n_cells*ns
    std::vector<unsigned char> updated_rows;
    bool has_export = false;
};

// Limit accumulated patch work and memory relative to a full rebuild.
inline std::size_t gpu_secretion_patch_limit(std::size_t rows)
{
    const auto fraction = rows / 8;
    return fraction < 4096 ? fraction : 4096;
}

// Reuse device rows across timesteps. A newly allocated device always receives the full batch.
void gpu_apply_secretion(gpu_field* g, const gpu_secretion_batch& batch, bool layout_changed,
                         const gpu_pair_batch* motion = nullptr);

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

}; // namespace BioFVM

#endif
