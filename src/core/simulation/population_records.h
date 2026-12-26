#pragma once

#include "simulation/cell/types.h"
#include "simulation/cell/fate/cycle/growth.h"
#include "simulation/limits.h"

#include <algorithm>
#include <type_traits>
#include <vector>

namespace BioFVM
{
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
    bool : 1;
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
    real uptake, saturation, export_rate, secretion;
};

using resident_type_index = std::uint16_t;

struct scheduled_cell
{
    coordinate position[3];
    resident_type_index type;
    real total_volume{};
};

enum class packed_role { attributes, live, seed, capture };

// These transfers intentionally retain data-bearing inheritance. Optional
// parameter records still require the stricter standard-layout contract.
template<class T, packed_role Role, std::size_t Bytes>
concept PackedRow = std::is_trivially_copyable_v<T> && T::role == Role &&
    sizeof(T) == Bytes && alignof(T) == alignof(gpu_cell_id);

struct resident_cell_attributes
{
    static constexpr auto role = packed_role::attributes;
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
    // Keep the checkpoint bit position of attack_stop_pending.
    bool : 1;
    bool : 1;
    bool attack_stop_pending : 1;
};

struct adhesion_parameters
{
    unsigned int affinity_profile, attachment_limit;
    PC_HOST_DEVICE unsigned int limit() const { return attachment_limit; }
};

struct volume_capture
{
    real radius, rupture_volume, cytoplasmic_target;
    unsigned int geometry_type, nuclei;
};

struct kinematics_capture
{
    real previous_velocity[3], motility[3], speed, bias_direction[3], orientation[3], pressure;
};

struct resident_cell : resident_cell_attributes
{
    static constexpr auto role = packed_role::capture;
    volume_capture volume;
    gpu_phenotype_input phenotype;
    kinematics_capture kinematics;
    real elapsed;
    real death_rates[resident_death_models];
    unsigned int substrate_profile;
    adhesion_parameters adhesion;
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

struct resident_attack_state
{
    real time, delivered;
    cell_slot target;
};

static_assert(sizeof(resident_type) == (sizeof(real) == 4 ? 328 : 536));
static_assert(PackedRow<resident_cell_attributes, packed_role::attributes, 16>);
static_assert(PackedRow<resident_cell, packed_role::capture, sizeof(real) == 4 ? 184 : 328>);
static_assert(sizeof(resident_death) == (sizeof(real) == 4 ? 36 : 64));
static_assert(sizeof(resident_phase) == (sizeof(real) == 4 ? 20 : 32));
static_assert(sizeof(resident_substrate) == 4 * sizeof(real));
static_assert(sizeof(resident_attack_state) == 2 * sizeof(real) + std::max(sizeof(real), sizeof(cell_slot)));
} // namespace BioFVM
