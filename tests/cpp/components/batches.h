#pragma once

#include "simulation/field/device.h"
#include "gpu/host_device.h"

#include "simulation/cell/types.h"
#include "simulation/field/device.h"

namespace BioFVM
{
struct gpu_motion_row
{
    real position[3], velocity[3], previous_velocity[3];
    int mechanics_voxel, diffusion_voxel;
};

struct gpu_pair_cell
{
    real velocity[3], displacement[3];
    real radius, reach, repulsion, adhesion;
    int type;
    bool evaluate, domain_wall;
    gpu_cell_id id;
};

struct gpu_pair_motion_input
{
    real previous_velocity[3], motility[3];
};

struct gpu_spring_velocity
{
    real components[3];
};

struct gpu_attachment_rates
{
    real attach, detach;
    bool eligible;
};

enum class gpu_contact_death : unsigned char { live, apoptotic, necrotic, other };

struct gpu_interaction_cell
{
    real volume, apoptotic_phagocytosis, necrotic_phagocytosis, other_phagocytosis;
    real attack_duration;
    gpu_cell_id id;
    unsigned int type;
    cell_slot attack_target;
    gpu_contact_death death;
    bool eligible;
};

struct batch_telemetry
{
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
};

struct batch_field;
batch_field* batch_field_alloc(const gpu_solver_params& params);
void batch_field_free(batch_field* field);
void batch_fill_field(batch_field* field, const std::vector<double>& values);
void batch_upload(batch_field* field, const double* host);
const gpu_telemetry& batch_field_telemetry(const batch_field* field);
const batch_telemetry& gpu_batch_telemetry(const batch_field* field);
void batch_download(batch_field* field, double* host_soa);
void batch_solve_3D_LOD(batch_field* field);
bool uses_kokkos();
const char* batch_backend();

struct gpu_pair_topology
{
    std::vector<unsigned int> offsets, voxels;
    std::vector<gpu_pair_voxel_center> centers;
};

struct gpu_pair_batch
{
    gpu_motion_grid domain{};
    std::vector<gpu_pair_cell> cells;
    std::vector<gpu_cell_location> positions;
    std::vector<real> voxel_reach;
    std::shared_ptr<const gpu_pair_membership> membership;
    std::shared_ptr<const gpu_pair_topology> topology;
    // Type rows come first. An optional per-slot index selects overrides.
    std::vector<real> affinities;
    std::vector<unsigned int> affinity_overrides;
    unsigned int types = 0;
    bool append_affinity_override(std::size_t slot, const std::vector<real>& cell_affinities);
    std::vector<gpu_pair_result> results;
    std::vector<gpu_pair_motion_input> motion_inputs;
    std::vector<gpu_cell_location> motion_outputs;
    std::size_t motion_epoch = 0;
    bool velocity_includes_motility = false;
    std::vector<unsigned int> contact_offsets, contact_cells;
};

struct gpu_spring_batch
{
    std::vector<real> elasticity;
    std::vector<unsigned int> offsets, targets;
    std::vector<gpu_spring_velocity> velocities;
};

struct gpu_attachment_batch
{
    std::vector<gpu_attachment_rates> rates;
    std::vector<unsigned int> offsets, targets;
    std::vector<unsigned char> attach, detach;
};

struct gpu_interaction_batch
{
    unsigned int types = 0;
    std::vector<gpu_interaction_cell> cells;
    std::vector<gpu_interaction_rates> rates;
    std::vector<gpu_interaction_result> results;
};

struct gpu_transformation_batch
{
    std::vector<gpu_transformation_cell> cells;
    std::vector<real> rates;
    std::vector<int> targets;
};

struct gpu_lifecycle_batch
{
    std::vector<gpu_lifecycle_cell> cells;
    std::vector<gpu_cycle_link> links;
    std::vector<gpu_death_choice> deaths;
    std::vector<gpu_lifecycle_result> results;
};

struct gpu_rule_batch
{
    std::vector<gpu_rule_signal> signals;
    std::vector<gpu_rule> rules;
    std::vector<gpu_rule_job> jobs;
    std::vector<real> values;
};

// Capture the current field for one gradient epoch and gather [voxel][substrate][axis].
void gpu_capture_gradients(batch_field* g, gpu_gradient_spacing spacing,
                           const std::vector<unsigned int>& voxels, std::vector<real>& values);

void gpu_download_gradient_snapshot(batch_field* g, real* host_soa);

// Evaluate motility using the captured gradient epoch.
void gpu_compute_motility(batch_field* g, gpu_gradient_spacing spacing,
                          const std::vector<gpu_motility_input>& inputs,
                          const std::vector<real>& weights,
                          std::vector<gpu_motility_output>& results,
                          gpu_motility_random random = {});

// In-place position integration and voxel lookup on packed cell rows.
void gpu_integrate_motion(batch_field* g, const gpu_motion_step& step, std::vector<gpu_motion_row>& rows);

void gpu_propose_attachments(batch_field* g, const gpu_pair_batch& pairs, gpu_attachment_batch& springs,
                             real dt, unsigned int seed, std::uint64_t step);

void gpu_apply_pair_springs(batch_field* g, gpu_pair_batch& pairs, gpu_spring_batch& springs);

void gpu_compute_pair_forces(batch_field* g, gpu_pair_batch& batch);

// Continue from the cell rows and force results of the immediately preceding batch.
void gpu_integrate_pair_motion(batch_field* g, const gpu_motion_step& step, gpu_pair_batch& batch);

void gpu_resolve_interactions(batch_field* g, const gpu_pair_batch& pairs, gpu_interaction_batch& batch,
                              real dt, unsigned int seed, std::uint64_t step);

void gpu_update_phenotype(batch_field* g, real dt, const std::vector<gpu_phenotype_input>& inputs,
                          std::vector<gpu_phenotype_output>& results);

void gpu_evaluate_transformations(batch_field* g, real dt, unsigned int seed, std::uint64_t step,
                                  gpu_transformation_batch& batch);

void gpu_compute_division_displacements(batch_field* g, unsigned int seed, std::uint64_t step,
                                         const std::vector<gpu_division_input>& inputs,
                                         std::vector<gpu_division_output>& results);

void gpu_evaluate_lifecycle(batch_field* g, real dt, unsigned int seed, std::uint64_t step,
                            gpu_lifecycle_batch& batch);

void gpu_evaluate_rules(batch_field* g, gpu_rule_batch& batch);

// ---- secretion / uptake (field stays resident) ------------------------------

// Per-cell secretion/uptake data, packed Structure-of-Arrays for the device.
// For cell c and substrate s the update applied at the cell's voxel is:
//     rho = (rho + temp1[c*ns+s]) / temp2[c*ns+s] + temp_export2[c*ns+s]
// which is exactly Basic_Agent::simulate_secretion_and_uptake on the SoA buffer
// (non-internalized-tracking path).
//
// Rows are ordered by voxel, then by the simulation's agent order.
// Sorting these keys groups by voxel and preserves the original order within a voxel.
PC_HOST_DEVICE
constexpr std::uint64_t gpu_secretion_key(unsigned int voxel, unsigned int row)
{
    return (static_cast<std::uint64_t>(voxel) << 32) | row;
}

struct gpu_secretion_batch
{
    std::vector<std::uint64_t> keys; // active rows in simulation order
    std::vector<unsigned int> changed_voxels;
    bool rebuild_layout = false;
    std::vector<real> temp1;        // length n_cells*ns
    std::vector<real> temp2;        // length n_cells*ns
    std::vector<real> temp_export2; // length n_cells*ns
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
void gpu_apply_secretion(batch_field* g, const gpu_secretion_batch& batch, bool layout_changed,
                         const gpu_pair_batch* motion = nullptr);

} // namespace BioFVM
