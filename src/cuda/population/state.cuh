#pragma once

#include "../population.h"
#include "../cell/forces.cuh"
#include "../field/storage.cuh"
#include "column_storage.cuh"
#include "control.h"
#include "slab_layout.h"
#include "volume_storage.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
static constexpr unsigned int division_event = 1u;
static constexpr unsigned int removal_event = 2u;

static constexpr unsigned int resident_rate_count = resident_max_substrates + resident_death_models;

struct resident_rates
{
    double* values = nullptr;
    int columns[resident_rate_count]{};
    unsigned int width = 0;
};

struct resident_volume_profile
{
    double fluid, nuclear, cytoplasmic, calcification;
};

struct resident_phenotype_profile
{
    double damage, repair, target_fluid, target_ratio;
};

struct resident_target_transitions
{
    unsigned int apoptosis, necrosis, lysis;
};

struct resident_cell_state : resident_cell_attributes
{
    // Type, death, radius and total volume share the leading 32 bytes.
    double total_volume;
    double previous_velocity[3], elapsed;
};

struct resident_direction
{
    double axes[3];
};

struct resident_profile_ids
{
    unsigned int volume, phenotype;
};

struct resident_seed
{
    resident_profile_ids profiles;
    resident_cell_state state;
    volume_components volume;
    double pressure, nuclear_target, cytoplasmic_target, speed, damage, calcified, rupture_volume;
    resident_direction orientation, bias_direction, motility;
    unsigned int geometry_type, nuclei;
    double secretion[resident_max_substrates];
    double death_rates[resident_death_models];
};

static_assert(resident_death_models <= std::numeric_limits<std::int8_t>::max());
static_assert(sizeof(resident_cell_attributes) == 24);
static_assert(sizeof(resident_cell_state) == 64);

static constexpr auto no_motility_row = std::numeric_limits<unsigned int>::max();

struct resident_view
{
    resident_cell_state* cells;
    volume_column volumes;
    __device__ const volume_components& volume(unsigned int slot) const
    {
        return volumes.read(slot, cells[slot].type);
    }
    gpu_cell_location* locations;
    unsigned int* heads;
    unsigned int* tails;
    mechanics_membership_link* members;
    resident_control* control;
    unsigned int* spring_counts;
    unsigned int* spring_targets;
    resident_attack_state* attacks;
    unsigned int spring_degree;
    double* custom_values;
    const double* custom_defaults;
    const unsigned char* conserved_custom;
    unsigned int custom_width;
    const resident_type* types;
    const resident_substrate* substrates;
    const gpu_interaction_rates* interaction_rates;
    unsigned int types_count;
    const double* chemotaxis;
    const double* transformations;
    const double* asymmetric_probabilities;
    const resident_rule* rules;
    const gpu_rule_signal* signals;
    const resident_phase* phases;
    const gpu_cycle_link* links;
    const resident_volume_profile* volume_profiles;
    const resident_phenotype_profile* phenotype_profiles;
    const resident_target_transitions* target_transitions;
    const resident_profile_ids* phase_profiles;
    resident_profile_ids* slot_profiles;
    double* pressure;
    resident_direction* orientation;
    resident_direction* bias_direction;
    resident_direction* motility_values;
    const unsigned int* motility_skips;

    __device__ resident_direction* motility_at(unsigned int slot) const
    {
        if (!motility_values)
            return nullptr;
        if (!motility_skips)
            return motility_values + slot;
        const auto skipped = motility_skips[cells[slot].type];
        return skipped == no_motility_row ? nullptr : motility_values + (slot - skipped);
    }

    __device__ resident_direction motility_or_zero(unsigned int slot) const
    {
        const auto* value = motility_at(slot);
        return value ? *value : resident_direction{};
    }

    double* damage;
    double* calcified;
    double* rupture_volume;
    double* nuclear_target;
    double* cytoplasmic_target;
    double* migration_speed;
    unsigned int* geometry_type;
    unsigned int* nuclei;
    unsigned int substrates_count, capacity, seed;
    resident_rates rates;
    bool distributed;
};

// A word may receive proposals from several devices in the same phase.
// Device-scope atomics suffice when all proposals run on one GPU.
static __device__ void resident_set_bits(unsigned int* word, unsigned int bits, bool distributed)
{
    if (distributed)
        atomicOr_system(word, bits);
    else
        atomicOr(word, bits);
}

struct resident_pair_cell
{
    double radius;
    int type;
    bool evaluate, domain_wall;
};

static __device__ resident_pair_cell resident_force_input(const resident_view& view, unsigned int slot)
{
    const auto& cell = view.cells[slot];
    return {cell.radius, static_cast<int>(cell.type),
            cell.movable && !cell.outside, view.types[cell.type].wall};
}

static_assert(sizeof(resident_pair_cell) == 16);
using resident_pair_view = pair_geometry<resident_pair_cell>;
template<class Position>
using fine_pair_view = pair_geometry<resident_pair_cell, Position, float>;

struct resident_velocity
{
    double axes[3];
};

enum class bin_layout { offsets, occupied, sorted_keys };

struct resident_bin_index
{
    bin_layout layout = bin_layout::offsets;
    device_buffer<unsigned int> offsets;
    device_buffer<unsigned int> masks, prefixes;
    const unsigned int* ranges = nullptr;
    std::array<unsigned int*, 2> slots{};
    const unsigned int* sorted_slots = nullptr;
    bool staged = false;
    std::size_t sort_bytes = 0, scan_bytes = 0;
    int key_bits = 0;

    occupied_bins occupied() const { return {masks.data(), prefixes.data()}; }
};

struct partition_workspace
{
    device_buffer<unsigned char> radix;
    std::size_t scan_bytes = 0;
    std::size_t stride = 0;
    std::vector<unsigned int> boundaries;

    // A partitioned sort needs two scatters, a scan, and a host read of
    // the partition boundaries before CUB can start its local sorts.
    static constexpr unsigned int minimum_rows_per_device = 1u << 20;
    unsigned int minimum_rows = 0;
    bool active(unsigned int rows) const { return minimum_rows && rows >= minimum_rows; }
};

struct gpu_resident_cells
{
    explicit gpu_resident_cells(gpu_field& source) : field(source), columns(source.devices) {}

    gpu_field& field;
    resident_view view{};
    gpu_motion_step motion{};
    gpu_gradient_spacing spacing{};
    double voxel_volume = 0.0;
    std::uint64_t diffusion_epoch = 0, phenotype_epoch = 0, mechanics_epoch = 0;

    column_storage columns;
    device_buffer<volume_components> shared_volumes;
    device_buffer<double> rate_table;
    host_volumes volume_staging;
    device_buffer<resident_control> control;
    device_buffer<resident_type> types;
    device_buffer<unsigned int> motility_skips;
    device_buffer<resident_volume_profile> volume_profiles;
    device_buffer<resident_phenotype_profile> phenotype_profiles;
    device_buffer<resident_target_transitions> target_transitions;
    device_buffer<resident_profile_ids> profiles;
    device_buffer<type_pair_strength> type_pair_strengths;
    device_buffer<resident_substrate> substrates;
    device_buffer<gpu_interaction_rates> interaction_rates;
    device_buffer<gpu_interaction_result> interaction_events;
    device_buffer<unsigned long long> interaction_claims;
    device_buffer<std::uint64_t> interaction_keys, ordered_interaction_keys;
    std::size_t interaction_sort_bytes = 0, interaction_select_bytes = 0;
    device_buffer<double> affinities, chemotaxis, voxel_reach, transformations, asymmetric_probabilities;
    device_buffer<double> maximum_extent;
    device_buffer<float> block_reach, compact_maximum_extent;
    std::size_t maximum_extent_bytes = 0;
    device_buffer<resident_rule> rules;
    device_buffer<gpu_rule_signal> signals;
    device_buffer<resident_phase> phases;
    device_buffer<gpu_cycle_link> links;
    device_buffer<gpu_pair_voxel_center> centers;
    device_buffer<resident_pair_cell> pairs;
    single_type_radius* radii = nullptr;
    device_buffer<unsigned char> spatial_scratch;
    spatial_xyz* sorted_positions = nullptr;
    unsigned int slab_capacity = 0;
    device_buffer<unsigned int> slab_boundaries;
    std::vector<unsigned int> host_slab_boundaries;
    std::vector<resident_slab_rows> slab_plan;
    device_buffer<resident_velocity> velocities;
    unsigned int* contact_counts = nullptr;
    gpu_cell_id* contact_ids = nullptr;
    device_buffer<unsigned int> neighbor_offsets, neighbors, heads, tails, moved_count;
    device_buffer<mechanics_membership_link> members;
    std::array<device_buffer<unsigned int>, 2> key_storage;
    unsigned int* moved_slots = nullptr;
    unsigned int* bin_keys = nullptr;
    std::array<device_buffer<unsigned int>, 2> bin_rows, snapshot_bin_rows;
    resident_bin_index mechanics_index, diffusion_index;
    partition_workspace partitions;
    bool diffusion_index_dirty = true;
    device_buffer<unsigned char> select_scratch;
    std::size_t select_bytes = 0, population_select_bytes = 0;
    unsigned int mechanics_voxels = 0, types_count = 0;
    unsigned int fixed_cells_per_type = 0;
    bool capture_contacts = false, automated_springs = false;
    bool compact_snapshots = false;
    bool independent_events = false, can_divide = false;
    // The allocation stride never changes. Only a dense prefix is scheduled.
    unsigned int work_rows = 0;
    unsigned int contact_rows = 0;
    device_scope cell_scope = device_scope::all;
    unsigned int projected_count = 0;
    bool refresh_work_rows = false;
    bool report_phase_times = false;
    bool implicit_mechanics_bins = false;
    bool spatial_work = false;
    device_buffer<unsigned int> spring_counts, spring_targets, detachments;
    device_buffer<resident_attack_state> attacks;
    device_buffer<double> custom_defaults;
    device_buffer<unsigned char> conserved_custom;
    device_buffer<gpu_cell_location> contact_locations;
    device_buffer<mechanics_membership_link> contact_members;
    device_buffer<unsigned int> contact_heads, contact_population;
};

static constexpr unsigned int resident_block = 128;

static unsigned int resident_blocks(std::size_t work)
{
    return static_cast<unsigned int>((work + resident_block - 1) / resident_block);
}

static void schedule_population(gpu_resident_cells& p, unsigned int count, unsigned int capacity)
{
    const auto blocks = static_cast<std::size_t>(resident_blocks(std::max(1u, count)));
    const auto rows = std::min<std::size_t>(capacity, blocks * resident_block);
    if (count > rows || rows > p.columns.row_limit())
        throw std::logic_error("Scheduled population exceeds backed cell rows");
    p.work_rows = static_cast<unsigned int>(rows);
    // Compaction fills the lowest rows. Once a small active prefix fits
    // on the first device, a peer launch would read those rows remotely.
    const auto& group = p.field.devices;
    const bool local = group.multiple() && rows <= capacity / group.size() &&
                       rows < partition_workspace::minimum_rows_per_device;
    p.cell_scope = local ? device_scope::primary : device_scope::all;
}
} // namespace BioFVM
