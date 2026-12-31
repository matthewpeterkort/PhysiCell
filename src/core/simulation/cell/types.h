#pragma once

#include <vector>
#include <cstdint>
#include "gpu/host_device.h"

// Cell motion, mechanics, phenotype, rules, and secretion API.
#include "simulation/geometry.h"
#include "simulation/field/records/mesh/spacing.h"
#include "simulation/coordinates.h"

#include <cstddef>

namespace BioFVM {

// IDs follow a cell through compaction. Slots and contact targets are row indices.
using gpu_cell_id = std::uint64_t;
// Match the integer types that CUDA supports for device and peer atomics.
#if PHYSICELL_WIDE_SLOTS
using cell_slot = unsigned long long;
#else
using cell_slot = unsigned int;
#endif
constexpr gpu_cell_id gpu_no_cell = ~gpu_cell_id{0};

PC_HOST_DEVICE
inline constexpr std::size_t spring_row_offset(cell_slot slot, unsigned int degree)
{
    return static_cast<std::size_t>(slot) * degree;
}

enum class gpu_motility_bias : unsigned char { none, single, weighted, normalized_weighted };
enum class direction_distribution : unsigned char { uniform_sphere, uniform_polar_angle };

struct gpu_motility_random
{
    std::uint64_t step = 0;
    unsigned int seed = 0;
    real dt = 0.0;
    bool enabled = false;
    direction_distribution distribution = direction_distribution::uniform_sphere;
};

struct gpu_motility_draw
{
    real persistence_time;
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
    real direction, bias, speed;
    union
    {
        real random_direction[3];
        gpu_motility_draw draw;
    };
    real bias_direction[3];
    bool temporal = false;
    real half_saturation = 0.0;
    real adaptation_time = 0.0;
    real tumble_response = 0.0;
    real initial_adaptation = 0.0;
    real turn_concentration = 0.0;
    real twiddle_time = 0.0;
    real level_response = 0.0;
    real inhibition_response = 0.0;
    real inhibition_half_saturation = 0.0;
    real rate_response = 0.0;
    real signal_scale = 0.0;
    bool rectified_response = false;
    real memory = 0.0; // fraction at last redraw (run-start memory)
    real twiddle_remaining = 0.0; // current per-cell twiddle time left; kernel writes next value
    real adaptation = 0.0;   // current per-cell p input; kernel writes next p
    real persistence_time_spread = 0.0; // CV of the per-run lognormal persistence draw; 0 = base persistence
    bool persistence_per_cell = false; // draw the persistence once per cell (at seeding) instead of per run
    real run_persistence = 0.0; // stored per-run persistence for the current run; 0 = unset (use draw.persistence_time)
};

struct gpu_motility_output
{
    real bias_direction[3];
    real velocity[3];
    bool redrawn;
    real memory = 0.0; // next run-start memory (fraction at redraw)
    real adaptation = 0.0;
    real twiddle_remaining = 0.0;
    real persistence = 0.0; // persistence for the run starting at the next heading redraw
};

struct gpu_motion_grid
{
    real minimum[3], maximum[3], spacing[3];
    unsigned int extent[3];
    position_frame frame{};
    std::int32_t first_tick[3]{}, last_tick[3]{};
    unsigned int bin_ticks[3]{};
    real padding{};
    spatial_dimension dimension = spatial_dimension::space_xyz;
};

struct motion_weights
{
    real current, previous;
};

inline constexpr motion_weights adams_bashforth_weights(real dt, real previous_dt)
{
    if (previous_dt == 0 || previous_dt == dt)
        return {real(1.5) * dt, -real(0.5) * dt};
    const real correction = real(0.5) * dt * (dt / previous_dt);
    return {dt + correction, -correction};
}

struct gpu_motion_step
{
    gpu_motion_grid mechanics_grid, diffusion_grid;
    real current_scale, previous_scale;
};

// Shared by pair forces, position integration and secretion key generation.
struct gpu_cell_location
{
    coordinate position[3];
    int mechanics_voxel, diffusion_voxel;
};

static_assert(sizeof(gpu_cell_location) == (sizeof(real) == 4 ? 20 : 32));

struct gpu_pair_voxel_center
{
    real center[3];
};

struct gpu_pair_result
{
    real velocity[3], displacement[3], pressure;
    unsigned int contacts;
};

struct gpu_pair_membership
{
    std::vector<cell_slot> offsets, cells;
};

constexpr cell_slot gpu_no_contact = ~cell_slot{0};

struct gpu_interaction_rates
{
    real phagocytosis, attack, fusion, immunogenicity;
};

struct gpu_interaction_result
{
    cell_slot ingest, fuse, attack;
    bool stop_attack;
};

struct gpu_phenotype_input
{
    real total, nuclear, fluid, nuclear_solid, cytoplasmic_solid, calcified;
    real target_fluid, target_nuclear, target_ratio;
    real fluid_rate, nuclear_rate, cytoplasmic_rate, calcification_rate;
    real damage, damage_rate, repair_rate;
};

struct gpu_phenotype_output
{
    real total, fluid, fluid_fraction, nuclear, nuclear_fluid, nuclear_solid;
    real cytoplasmic, cytoplasmic_fluid, cytoplasmic_solid, calcified, target_cytoplasmic;
    real radius, nuclear_radius, surface_area, damage;
};

struct gpu_transformation_cell
{
    gpu_cell_id id;
    unsigned int first_rate, end_rate;
};

struct gpu_division_input
{
    real orientation[3], radius, polarity;
    gpu_cell_id id;
};

struct gpu_division_output
{
    real displacement[3];
};

struct gpu_cycle_link
{
    real rate;
    int destination;
    bool fixed_duration, waits_for_rupture;
    std::uint8_t erlang_stages{};
};

struct gpu_cycle_phase
{
    real elapsed;
    unsigned int first_link, end_link;
    bool divide, remove;
};

struct gpu_death_choice
{
    real rate, relative_rupture;
    gpu_cycle_phase initial_phase;
};

struct gpu_lifecycle_cell
{
    real total_volume, rupture_volume;
    gpu_cycle_phase current_phase;
    gpu_cell_id id;
    unsigned int first_death, end_death;
};

struct gpu_lifecycle_result
{
    real elapsed;
    int death_model, destination;
    bool divide, remove;
};

enum class gpu_rule_input : unsigned char
{
    substrate, pressure, damage, dead, contact, internalized, gradient, volume, custom_scalar,
    time, attacking, damage_delivered, total_attack_time, apoptotic, necrotic, constant_zero, metabolic_flux,
    hypoxia_memory, intracellular, atp_flux, extracellular_ph, biomass_flux
};

struct gpu_rule_signal
{
    real scale, half, power;
    unsigned int index;
    bool increases, applies_to_dead;
    gpu_rule_input source = gpu_rule_input::substrate;
};

struct gpu_rule
{
    real base, minimum, maximum;
    unsigned int first_signal, end_signal;
};

struct gpu_rule_job
{
    unsigned int voxel, rule;
    bool dead;
};

static_assert(sizeof(gpu_phenotype_input) == 16 * sizeof(real));
static_assert(sizeof(gpu_phenotype_output) == 15 * sizeof(real));
static_assert(sizeof(gpu_interaction_rates) == 4 * sizeof(real));
static_assert(sizeof(gpu_cycle_link) == (sizeof(real) == 4 ? 12 : 16));
static_assert(sizeof(gpu_rule_signal) == (sizeof(real) == 4 ? 20 : 32));
static_assert(sizeof(gpu_rule) == (sizeof(real) == 4 ? 20 : 32));
static_assert(sizeof(gpu_pair_result) == 8 * sizeof(real));

} // namespace BioFVM
