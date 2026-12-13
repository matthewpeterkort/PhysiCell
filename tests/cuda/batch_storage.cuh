#pragma once

namespace BioFVM
{
// Batch tests retain independent scratch between calls. The application
// stores its population separately and has no use for these arrays.
struct batch_field final : gpu_field
{
    using gpu_field::gpu_field;
    batch_telemetry batches;
    bool secretion_uploaded = false;
    secretion_layout sec_layout;
    device_buffer<std::uint64_t> sec_replacement;
    device_buffer<unsigned int> sec_mask, sec_changed_voxels;
    bool sec_mask_initialized = false;

    device_buffer<std::uint64_t> secretion_keys;
    device_buffer<real> secretion_source, secretion_denominator, secretion_export;
    device_buffer<real> gradient_snapshot, gradient_values, motility_weights;
    device_buffer<unsigned int> gradient_voxels;
    device_buffer<gpu_motility_input> motility_inputs;
    device_buffer<gpu_motility_output> motility_outputs;
    device_buffer<gpu_motion_row> motion_rows;
    device_buffer<gpu_pair_cell> pair_cells;
    device_buffer<gpu_cell_location> cell_locations;
    const gpu_pair_batch* pair_motion_owner = nullptr;
    std::size_t pair_motion_epoch = 0;
    device_buffer<gpu_pair_voxel_center> pair_centers;
    device_buffer<real> pair_voxel_reach;
    device_buffer<cell_slot> pair_voxel_offsets, pair_voxel_cells;
    device_buffer<unsigned int> pair_neighbor_offsets, pair_neighbors;
    std::shared_ptr<const gpu_pair_topology> pair_topology;
    std::shared_ptr<const gpu_pair_membership> pair_membership;
    device_buffer<real> pair_affinities;
    device_buffer<unsigned int> pair_affinity_overrides;
    device_buffer<gpu_pair_result> pair_results;
    device_buffer<gpu_pair_motion_input> pair_motion_inputs;
    device_buffer<real> spring_elasticity;
    device_buffer<unsigned int> spring_offsets, spring_targets;
    device_buffer<gpu_spring_velocity> spring_velocities;
    device_buffer<gpu_attachment_rates> attachment_rates;
    device_buffer<unsigned char> attachment_proposals, detachment_proposals;
    device_buffer<unsigned int> pair_contact_offsets, pair_contacts;
    device_buffer<unsigned char> pair_contact_scan_scratch;
    device_buffer<gpu_rule_signal> rule_signals;
    device_buffer<gpu_rule> rules;
    device_buffer<gpu_rule_job> rule_jobs;
    device_buffer<real> rule_values;
    device_buffer<gpu_phenotype_input> phenotype_inputs;
    device_buffer<gpu_phenotype_output> phenotype_results;
    device_buffer<gpu_lifecycle_cell> lifecycle_cells;
    device_buffer<gpu_cycle_link> lifecycle_links;
    device_buffer<gpu_death_choice> lifecycle_deaths;
    device_buffer<gpu_lifecycle_result> lifecycle_results;
    device_buffer<gpu_transformation_cell> transformation_cells;
    device_buffer<real> transformation_rates;
    device_buffer<int> transformation_targets;
    device_buffer<gpu_division_input> division_inputs;
    device_buffer<gpu_division_output> division_results;
    device_buffer<gpu_interaction_cell> interaction_cells;
    device_buffer<gpu_interaction_rates> interaction_rates;
    device_buffer<gpu_interaction_result> interaction_results;
    device_buffer<unsigned long long> interaction_claims;
};
} // namespace BioFVM
