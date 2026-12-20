#pragma once

#include <memory>
#include "rule_program.h"
#include "cell/metabolic_parameters.h"
#include "cell/biology.h"
#include "extensions/plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>

namespace BioFVM {

inline constexpr unsigned int resident_threads_per_block = 128;

enum class resident_entry : unsigned char { none, double_volume_targets, apoptosis, necrosis, lysis };
struct resident_phase
{
    gpu_cycle_phase cycle;
    resident_entry entry;
};

struct resident_death
{
    unsigned int first_phase;
    real relative_rupture;
    real fluid_rate, lysed_fluid_rate, nuclear_rate, cytoplasmic_rate, calcification_rate;
    unsigned int volume_profile, lysed_volume_profile;
};

struct resident_type
{
    int id;
    gpu_motility_input motility;
    real polarity, adhesion, repulsion, relative_reach;
    real transform_target_fluid, transform_target_nuclear, transform_target_ratio;
    real damage, damage_rate, repair_rate, default_elapsed;
    real secretion[resident_max_substrates];
    real death_rates[resident_death_models];
    unsigned int first_rule, last_rule;
    unsigned int live_phase;
    resident_death deaths[resident_death_models];
    real dead_phagocytosis[resident_death_models];
    real attach_rate, detach_rate, elasticity, attack_damage, attack_duration;
    unsigned int attachment_limit;
    unsigned int phenotype_profile;
    growth_control growth;
    hypoxia_response hypoxia;
    real matrix_guidance;
    bool motile, wall, asymmetric;
    bool deferred_motility : 1;
    bool observes_contacts : 1;
    bool apoptosis_first : 1;
    bool share_voxel_response : 1;
    bool support_footprint : 1;

    PC_HOST_DEVICE bool is_apoptotic(int death) const
    {
        return death == (apoptosis_first ? 0 : 1);
    }
};

struct resident_substrate
{
    real uptake, saturation, export_rate;
};

using resident_type_index = std::uint16_t;

struct scheduled_cell
{
    coordinate position[3];
    resident_type_index type;
};

struct resident_cell_attributes
{
    gpu_cell_id id;
    unsigned int phase;
    resident_type_index type; // Dense index into the model, independent of the configured type ID.
    std::int8_t death;
    // The cell's owner updates these flags together. No concurrent bit writes.
    bool active : 1;
    bool movable : 1;
    bool outside : 1;
    bool divide : 1;
    bool remove : 1;
    bool motility_suppressed : 1;
    bool exchange_pending : 1;
    bool attack_stop_pending : 1;
};

struct resident_cell : resident_cell_attributes
{
    real radius;
    gpu_phenotype_input phenotype;
    real previous_velocity[3], motility[3], elapsed, rupture_volume;
    unsigned int geometry_type, nuclei;
    real cytoplasmic_target, speed;
    real bias_direction[3];
    real orientation[3];
    real pressure;
    real secretion[resident_max_substrates];
    real death_rates[resident_death_models];
    unsigned int substrate_profile, affinity_profile;
    unsigned int attachment_limit;
};

struct resident_direction
{
    real axes[3];
};

// Positions already carry the diffusion voxel, including the outside sentinel.
struct resident_imports
{
    std::vector<resident_type_index> types;
    std::vector<resident_direction> orientations;

    bool empty() const noexcept { return types.empty(); }
    std::size_t size() const noexcept { return types.size(); }
};

enum class metabolic_direction : unsigned char { uptake, consumption, release };

static constexpr unsigned int no_metabolic_column = ~0u;

struct metabolic_column
{
    unsigned int substrate;
    real concentration_per_fmol;
    metabolic_direction direction;
    unsigned int paired_column = no_metabolic_column;

    std::string name(const std::string& field) const
    {
        const auto prefix = direction == metabolic_direction::uptake ? "metabolic_uptake_" :
            direction == metabolic_direction::consumption ? "metabolic_consumption_" : "metabolic_release_";
        return prefix + field;
    }
};

struct metabolic_program
{
    // Uptake columns precede consumption and release columns. Kinetics has one
    // row per column and type, including membrane consumption columns.
    std::vector<metabolic_column> columns;
    std::vector<michaelis_menten> kinetics;
    std::vector<product_release> yields;
    std::vector<resident_membrane> membrane;
    std::vector<resident_atp> atp;
    std::vector<resident_biosynthesis_type> biosynthesis_types;
    std::vector<resident_biosynthesis_term> biosynthesis_terms;
    std::vector<resident_oxidation_type> oxidation;
    std::vector<resident_carbon_entry_type> carbon_entry_types;
    std::vector<resident_carbon_entry_reaction> carbon_entry_reactions;
    std::vector<resident_carbon_entry_term> carbon_entry_terms;
    bool hybrid_metabolism = false;
    bool support_footprint = false;

    unsigned int column_index(metabolic_direction direction, unsigned int substrate) const;
};

struct Population_Setup
{
    gpu_motion_step motion;
    gpu_gradient_spacing spacing;
    real voxel_volume;
    unsigned int seed;
    cell_slot generated_per_type;
    cell_slot host_volume_slots = 0;
    bool host_columns = false;
    std::vector<resident_cell> seed_types;
    std::vector<resident_cell> insertion_types;
    resident_imports imports;
    std::vector<resident_cell> cells;
    std::vector<gpu_cell_location> locations;
    std::vector<resident_type> types;
    std::vector<resident_substrate> substrates;
    metabolic_program metabolism;
    std::vector<real> chemotaxis, affinities, voxel_reach;
    gpu_pair_membership membership;
    resident_rule_program rule_program;
    std::vector<real> initial_rates;
    std::vector<resident_phase> phases;
    std::vector<gpu_cycle_link> links;
    std::vector<gpu_interaction_rates> interaction_rates;
    std::vector<real> transformations, asymmetric_probabilities;
    std::vector<real> custom_defaults, custom_values;
    std::vector<unsigned char> conserved_custom;
    extensions::Plan extensions;
    unsigned int mechanics_voxels = 0;
    unsigned int stencil_size = 0;
    struct Observation
    {
        bool snapshots = false;
        bool compact = false;
        bool phase_times = false;
        bool shared_counters = false;
    } observation;
    bool death_requires_rupture[resident_death_models]{};
    bool track_lineage = false;
    bool track_internalized_substrates = false;
    bool tracks_buffer = false;
    real buffer_initial_ph = 0;
    bool interactions_enabled;
    bool transformations_enabled, asymmetric_enabled;
    bool springs_enabled, attacks_enabled;
    unsigned int spring_degree;

    // Contact events and spring limits observe the original bucket order.
    bool linked_mechanics() const
    {
        return extensions.needs.spring_degree || interactions_enabled || (springs_enabled && spring_degree);
    }

    bool polarized() const
    {
        return std::any_of(types.begin(), types.end(), [](const auto& type) { return type.polarity != 0.0; });
    }

    bool needs_orientation(bool can_divide) const
    {
        return observation.snapshots || (can_divide && polarized());
    }
};

inline bool resident_division_possible(const Population_Setup& population)
{
    for (const auto& rule : population.rule_program.rules)
        if (rule.target.behavior == resident_behavior::cycle_entry &&
            (rule.rule.maximum > 0 || rule.rule.base > 0 || rule.rule.minimum > 0))
            return true;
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
    real time, delivered;
    cell_slot target;
};

struct resident_snapshot_row
{
    gpu_cell_id id;
    real position[3], type, orientation[3], pressure;
    real death_rates[resident_death_models], radius, motility[3];
};

struct resident_snapshot_volume
{
    real total, nuclear, fluid;
};

struct resident_snapshot
{
    position_frame frame{};
    // Projected snapshots store one full record per distinct shared profile.
    // profile_indices maps every dense row to a record in cells.
    std::vector<resident_cell> cells;
    std::vector<resident_snapshot_row> projected;
    std::vector<resident_snapshot_volume> volumes;
    std::vector<gpu_cell_id> streamed_ids;
    bool dense_volume = false;
    std::vector<std::uint32_t> profile_indices;
    resident_imports imports;
    std::vector<resident_cell> seed_types;
    std::vector<gpu_cell_location> locations;
    std::vector<gpu_cell_id> contact_ids;
    std::vector<unsigned int> contact_offsets, contacts;
    std::vector<unsigned int> spring_offsets, springs;
    std::vector<resident_attack_state> attacks;
    std::vector<real> custom_values;
    std::vector<real> internalized_substrates;
    std::vector<metabolic_column> metabolic_columns;
    std::vector<real> metabolic_rates;
    std::vector<real> intracellular_substrates;
    std::vector<real> membrane_release;
    std::vector<real> membrane_transfer;
    bool tracks_atp = false;
    std::vector<real> atp_rates;
    bool tracks_buffer = false;
    std::vector<real> buffer_ph;
    bool tracks_biosynthesis = false;
    std::vector<real> biosynthesis_rates;
    bool tracks_hypoxia = false, tracks_lineage = false;
    std::vector<real> hypoxia_memory;
    std::vector<lineage_entry> ancestry;
    std::shared_ptr<const std::vector<resident_substrate>> substrate_profiles;
    std::shared_ptr<const std::vector<real>> affinity_profiles;
    snapshot_rule_rates rule_rates;

    bool imports_share_type_defaults() const
    {
        return !imports.empty() && custom_values.empty() && rule_rates.values.empty();
    }
    std::size_t size() const
    {
        if (!streamed_ids.empty())
            return streamed_ids.size();
        if (!projected.empty())
            return projected.size();
        return imports.empty() ? cells.size() : imports.size();
    }
    gpu_cell_id id(std::size_t slot) const
    {
        if (!streamed_ids.empty())
            return streamed_ids[slot];
        if (!projected.empty())
            return projected[slot].id;
        return imports.empty() ? cells[slot].id : slot;
    }
    const resident_cell& cell(std::size_t record) const
    {
        return imports.empty() ? cells[record] : seed_types[imports.types[record]];
    }
    const real* orientation(std::size_t record) const
    {
        return imports.empty() ? cells[record].orientation : imports.orientations[record].axes;
    }
};


static_assert(sizeof(resident_type) == (sizeof(real) == 4 ? 360 : 600));
static_assert(sizeof(resident_cell) == (sizeof(real) == 4 ? 216 : 392));
static_assert(sizeof(resident_death) == (sizeof(real) == 4 ? 36 : 64));
static_assert(sizeof(resident_phase) == (sizeof(real) == 4 ? 20 : 32));
static_assert(sizeof(resident_substrate) == 3 * sizeof(real));
static_assert(sizeof(resident_attack_state) == 2 * sizeof(real) + std::max(sizeof(real), sizeof(cell_slot)));

struct gpu_field;
struct gpu_resident_cells;

struct resident_cells_deleter
{
    void operator()(gpu_resident_cells* cells) const noexcept;
};

using resident_cells_handle = std::unique_ptr<gpu_resident_cells, resident_cells_deleter>;

[[nodiscard]] resident_cells_handle make_resident_cells(gpu_field& field, const Population_Setup& initial,
                                                        cell_slot capacity);
void advance_resident_cells(gpu_resident_cells&, double diffusion_dt, double phenotype_dt, double mechanics_dt, double time);
std::vector<lineage_event> drain_lineage_events(gpu_resident_cells&);
void insert_resident_cells(gpu_resident_cells&, std::span<const scheduled_cell>);
cell_slot resident_cell_count(const gpu_resident_cells&);
void report_resident_state(const gpu_resident_cells&);

} // namespace BioFVM
