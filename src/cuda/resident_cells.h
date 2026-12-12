#ifndef BIOFVM_RESIDENT_CELLS_H
#define BIOFVM_RESIDENT_CELLS_H

#include "runtime.h"

#include <cmath>
#include <string>

namespace BioFVM {

constexpr unsigned int resident_max_substrates = 8;
constexpr unsigned int resident_death_models = 2;

enum class resident_entry : unsigned char { none, live, apoptosis, necrosis, lysis };
enum class resident_behavior : unsigned char { secretion, migration_speed, death_rate };

struct resident_phase
{
    gpu_cycle_phase cycle;
    resident_entry entry;
};

struct resident_death
{
    unsigned int first_phase;
    double relative_rupture;
    double fluid_rate, lysed_fluid_rate, nuclear_rate, cytoplasmic_rate, calcification_rate;
    unsigned int volume_profile, lysed_volume_profile;
};

struct resident_type
{
    gpu_motility_input motility;
    double polarity, adhesion, repulsion, relative_reach;
    double transform_target_fluid, transform_target_nuclear, transform_target_ratio;
    double damage, damage_rate, repair_rate, default_elapsed;
    double secretion[resident_max_substrates];
    double death_rates[resident_death_models];
    unsigned int first_rule, last_rule;
    unsigned int live_phase;
    resident_death deaths[resident_death_models];
    double dead_phagocytosis[resident_death_models];
    double attach_rate, detach_rate, elasticity, attack_damage, attack_duration;
    unsigned int attachment_limit;
    unsigned int integrity_profile;
    bool motile, wall, asymmetric;
};

struct resident_substrate
{
    double uptake, saturation, export_rate;
};

struct resident_rule
{
    gpu_rule rule;
    resident_behavior target;
    unsigned int index;
};

struct resident_cell_attributes
{
    double previous_velocity[3], motility[3];
    double radius, rupture_volume, elapsed;
    unsigned int id, type, phase, removal;
    int death;
    bool active, movable, outside, divide;
};

struct resident_phenotype_state
{
    double total, nuclear, fluid, nuclear_solid, cytoplasmic_solid, calcified;
    double target_fluid, target_nuclear, target_ratio, damage;
    unsigned int volume_profile, integrity_profile;
};

struct resident_cell_state : resident_cell_attributes
{
    resident_phenotype_state phenotype;
};

struct resident_cell : resident_cell_attributes
{
    gpu_phenotype_input phenotype;
    unsigned int geometry_type, nuclei;
    double cytoplasmic_target, speed;
    double bias_direction[3];
    double orientation[3];
    double pressure;
    double secretion[resident_max_substrates];
    double death_rates[resident_death_models];
};

struct resident_population
{
    gpu_motion_step motion;
    gpu_gradient_spacing spacing;
    double voxel_volume;
    unsigned int seed;
    unsigned int generated_per_type;
    std::vector<resident_cell> seed_types;
    std::vector<resident_cell> cells;
    std::vector<gpu_cell_location> locations;
    std::vector<resident_type> types;
    std::vector<resident_substrate> substrates;
    std::vector<double> chemotaxis, affinities, voxel_reach;
    gpu_pair_membership membership;
    std::vector<resident_rule> rules;
    std::vector<gpu_rule_signal> signals;
    std::vector<resident_phase> phases;
    std::vector<gpu_cycle_link> links;
    std::vector<gpu_interaction_rates> interaction_rates;
    std::vector<double> transformations, asymmetric_probabilities;
    std::vector<double> custom_defaults, custom_values;
    std::vector<unsigned char> conserved_custom;
    std::string mechanics_work = "spatial";
    unsigned int mechanics_bin_width = 10;
    bool report_phase_times = false;
    bool capture_contacts;
    bool capture_pressure = true;
    bool capture_orientation = true;
    bool capture_bias_direction = true;
    bool capture_cytoplasmic_target = true;
    bool capture_cell_metadata = true;
    bool interactions_enabled;
    bool transformations_enabled, asymmetric_enabled;
    bool springs_enabled, attacks_enabled;
    unsigned int spring_degree;
};

inline bool resident_division_possible(const resident_population& population)
{
    for (const auto& phase : population.phases)
    {
        const auto& cycle = phase.cycle;
        if (!cycle.divide) continue;
        for (auto row = cycle.first_link; row < cycle.end_link; ++row)
        {
            const auto& link = population.links[row];
            if (link.fixed_duration ? (link.rate != 0.0 || std::signbit(link.rate)) : link.rate > 0.0)
                return true;
        }
    }
    return false;
}

struct resident_attack_state
{
    double time, delivered;
    unsigned int target;
};

struct resident_snapshot
{
    std::vector<resident_cell> cells;
    std::vector<gpu_cell_location> locations;
    std::vector<unsigned int> contact_ids, contact_offsets, contacts;
    std::vector<unsigned int> spring_offsets, springs;
    std::vector<resident_attack_state> attacks;
    std::vector<double> custom_values;
};

struct gpu_resident_cells;

gpu_resident_cells* gpu_resident_cells_start(gpu_field*, const resident_population&, unsigned int capacity);
void gpu_resident_cells_free(gpu_resident_cells*);
void gpu_resident_cells_step(gpu_resident_cells*, double diffusion_dt, double phenotype_dt,
                             double mechanics_dt);
unsigned int gpu_resident_cells_count(gpu_resident_cells*);
void gpu_resident_cells_snapshot(gpu_resident_cells*, resident_snapshot&);

} // namespace BioFVM

#endif
