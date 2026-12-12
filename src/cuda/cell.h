#pragma once

// Cell motion, mechanics, phenotype, rules, and secretion API.
#include "field.h"

namespace BioFVM {

// IDs follow a cell through compaction. Slots and contact targets are row indices.
using gpu_cell_id = std::uint64_t;
constexpr gpu_cell_id gpu_no_cell = ~gpu_cell_id{0};

struct gpu_gradient_spacing
{
    double dx, dy, dz;
};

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
    gpu_cell_id cell_id;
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

struct gpu_motion_grid
{
    double minimum[3], maximum[3], spacing[3];
    unsigned int extent[3];
};

struct gpu_motion_step
{
    gpu_motion_grid mechanics_grid, diffusion_grid;
    double current_scale, previous_scale;
};

// Shared by pair forces, position integration and secretion key generation.
struct gpu_cell_location
{
    double position[3];
    int mechanics_voxel, diffusion_voxel;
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

struct gpu_pair_membership
{
    std::vector<unsigned int> offsets, cells;
};

constexpr unsigned int gpu_no_contact = ~0u;

struct gpu_interaction_rates
{
    double phagocytosis, attack, fusion, immunogenicity;
};

struct gpu_interaction_result
{
    unsigned int ingest, fuse, attack;
    bool stop_attack;
};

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

struct gpu_transformation_cell
{
    gpu_cell_id id;
    unsigned int first_rate, end_rate;
};

struct gpu_division_input
{
    double orientation[3], radius, polarity;
    gpu_cell_id id;
};

struct gpu_division_output
{
    double displacement[3];
};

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
    gpu_cell_id id;
    unsigned int first_death, end_death;
};

struct gpu_lifecycle_result
{
    double elapsed;
    int death_model, destination;
    bool divide, remove;
};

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

} // namespace BioFVM
