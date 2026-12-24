#pragma once

#include "simulation/cell/metabolism/parameters.h"
#include "simulation/metabolic_columns.h"
#include "simulation/production_target.h"
#include "gpu/voxel_sort_workspace.h"

#include "simulation/population/lifecycle/lineage/events.h"
#include "simulation/mechanics/population/attacks/graph.h"
#include "simulation/mechanics/population/contacts/interaction_mode.h"
#include "simulation/population/phenotype/metabolism/atp.h"
#include "simulation/population/phenotype/metabolism/biosynthesis.h"
#include "simulation/population/phenotype/metabolism/buffer.h"
#include "simulation/population/phenotype/metabolism/carbon_entry.h"
#include "transport/diagnostics.h"
#include "simulation/population/phenotype/metabolism/hypoxia.h"
#include "simulation/population/phenotype/metabolism/fluxes.h"
#include "simulation/population/phenotype/metabolism/oxidation.h"
#include "simulation/population/phenotype/cycle/profile_transition.h"
#include "simulation/population/phenotype/interactions/rule_state.h"
#include "simulation/population/api.h"
#include "simulation/mechanics/contact/forces.h"
#include "simulation/field/device/storage.h"
#include "storage/column_storage.h"
#include "storage/control.h"
#include "simulation/intracellular/state/membrane.h"
#include "simulation/population/storage/profiles/rate_writer.h"
#include "simulation/intracellular/state/resident.h"
#include "simulation/mechanics/plate/extrusion.h"
#include "simulation/mechanics/contact/axial_extent.h"
#include "simulation/mechanics/plate/footprint.h"
#include "simulation/mechanics/voronoi/parameters.h"
#include "simulation/mechanics/voronoi/dissipation.h"
#include "simulation/population/storage/volume.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace BioFVM
{

static constexpr unsigned int division_event = 1u;
static constexpr unsigned int removal_event = 2u;
static constexpr unsigned int stop_attack_event = 4u;

struct resident_cell_state : resident_cell_attributes
{
    real radius, total_volume;
    real previous_velocity[3], elapsed;
};

struct resident_seed
{
    resident_profile_ids profiles;
    resident_cell_state state;
    volume_components volume;
    real pressure, nuclear_target, cytoplasmic_target, speed, damage, calcified, rupture_volume;
    resident_direction orientation, bias_direction, motility;
    unsigned int geometry_type, nuclei;
    real death_rates[resident_death_models];
    unsigned int substrate_profile, affinity_profile, attachment_limit;
};

static_assert(resident_death_models <= std::numeric_limits<std::int8_t>::max());
static_assert(sizeof(resident_cell_attributes) == 16);
static_assert(sizeof(resident_volume_profile) == 4 * sizeof(real));
static_assert(sizeof(resident_phenotype_profile) == 4 * sizeof(real));
static_assert(sizeof(spatial_xyz) == 3 * sizeof(coordinate));
static_assert(sizeof(resident_cell_state) == (sizeof(real) == 4 ? 40 : 64));

struct resident_view
{
    resident_cell_state* cells;
    volume_column volumes;
    KOKKOS_FUNCTION const volume_components& volume(cell_slot slot) const
    {
        return volumes[slot];
    }
    gpu_cell_location* locations;
    position_frame frame;
    cell_slot* heads;
    cell_slot* tails;
    mechanics_membership_link* members;
    resident_control* control;
    unsigned int* spring_counts;
    cell_slot* spring_targets;
    unsigned char* spring_owners;
    resident_attack_graph attacks;
    unsigned int spring_degree;
    real* custom_values;
    const real* custom_defaults;
    const unsigned char* conserved_custom;
    unsigned int custom_width;
    const resident_type* types;
    const resident_substrate* substrates;
    unsigned int* substrate_profiles;
    unsigned int* affinity_profiles;
    unsigned int* attachment_limits;
    real* internalized_substrates;
    intracellular_pools intracellular;
    resident_chemistry chemistry;
    metabolic_fluxes metabolism;
    atp_fluxes atp_rates;
    resident_buffer_readout buffer;
    resident_biosynthesis_view biosynthesis;
    resident_oxidation_view oxidation;
    resident_carbon_entry_view carbon_entry;
    hypoxia_memory hypoxia;
    well_boundary well{};
    real axial_depth{};
    plate_attachment* plate{};
    live_extrusion* extrusion{};
    cell_footprint* footprints{};
    const plate_parameters* plate_types{};
    resident_lineage lineage;
    const fiber_direction* fibers;
    KOKKOS_FUNCTION real* internalized_at(cell_slot slot) const
    {
        return internalized_substrates + static_cast<std::size_t>(slot) * substrates_count;
    }
    const gpu_interaction_rates* interaction_rates;
    unsigned int types_count;
    const real* chemotaxis;
    const real* transformations;
    const real* asymmetric_probabilities;
    resident_rule_program_view rule_program;
    resident_rule_state rule_state;
    const resident_phase* phases;
    const gpu_cycle_link* links;
    const resident_volume_profile* volume_profiles;
    const resident_phenotype_profile* phenotype_profiles;
    const resident_target_transitions* target_transitions;
    const resident_profile_ids* phase_profiles;
    resident_profile_ids* slot_profiles;
    real* pressure;
    resident_direction* orientation;
    resident_direction* bias_direction;
    resident_direction* motility_values;

    KOKKOS_FUNCTION resident_direction* motility_at(cell_slot slot) const
    {
        return motility_values ? motility_values + slot : nullptr;
    }

    KOKKOS_FUNCTION resident_direction motility_or_zero(cell_slot slot) const
    {
        const auto* value = motility_at(slot);
        return value ? *value : resident_direction{};
    }

    real* damage;
    real* calcified;
    real* rupture_volume;
    real* nuclear_target;
    real* cytoplasmic_target;
    real* migration_speed;
    unsigned int* geometry_type;
    unsigned int* nuclei;
    unsigned int substrates_count;
    cell_slot capacity;
    unsigned int seed;
    resident_rates rates{};
    bool distributed;

    KOKKOS_FUNCTION axial_extent axial(cell_slot slot) const
    {
        const auto& cell = cells[slot];
        return axial_extent::from_plate(plate[slot].gap_um, cell.total_volume, cell.radius,
                                        footprints ? footprints[slot].area : real(0));
    }

    KOKKOS_FUNCTION real mechanical_radius(cell_slot slot) const
    {
        return footprints ? footprints[slot].radius() : cells[slot].radius;
    }

    KOKKOS_FUNCTION void adjust_footprint(cell_slot slot) const
    {
        if (footprints)
        {
            const auto& cell = cells[slot];
            footprints[slot].adjust(plate_types[cell.type].spreading, cell.total_volume, cell.radius,
                                    plate[slot].attached && cell.death < 0);
        }
    }

    KOKKOS_FUNCTION real rule_value(cell_slot slot, resident_behavior behavior, unsigned int index, real base) const
    {
        const auto& cache = rule_program.rates;
        return cache.offsets ? cache.resolve(cells[slot].type, {behavior, index}, rule_state.rates_at(slot), base) : base;
    }

    KOKKOS_FUNCTION unsigned int attachment_limit(cell_slot slot) const
    {
        const auto base = attachment_limits ? attachment_limits[slot] : types[cells[slot].type].attachment_limit;
        const auto& cache = rule_program.rates;
        return cache.offsets ? cache.resolve(cells[slot].type, {resident_behavior::max_attachments, 0},
                                             rule_state.rates_at(slot), base) : base;
    }
};

// A word may receive proposals from several devices in the same phase.
// Device-scope atomics suffice when all proposals run on one GPU.
static KOKKOS_FUNCTION void resident_set_bits(unsigned int* word, unsigned int bits, bool distributed)
{
    set_bits(word, bits, distributed);
}

struct resident_pair_cell
{
    real radius;
    resident_type_index type;
    bool evaluate, domain_wall;
};

static KOKKOS_FUNCTION resident_pair_cell resident_force_input(const resident_view& view, cell_slot slot)
{
    const auto& cell = view.cells[slot];
    return {view.mechanical_radius(slot), cell.type,
            cell.movable && !cell.outside, view.types[cell.type].wall};
}

static_assert(sizeof(resident_pair_cell) == (sizeof(real) == 4 ? 8 : 16));
using resident_pair_view = pair_geometry<resident_pair_cell>;

struct resident_velocity
{
    real axes[3];
};

static_assert(sizeof(resident_velocity) == 3 * sizeof(real));
static_assert(sizeof(resident_direction) == 3 * sizeof(real));

enum class bin_layout { offsets, occupied, sorted_keys };

struct resident_bin_index
{
    bin_layout layout = bin_layout::offsets;
    int key_bits = 0;
    device_buffer<cell_slot> offsets;
    device_buffer<unsigned int> masks, prefixes;
    const cell_slot* ranges = nullptr;
    std::array<cell_slot*, 2> slots{};
    const cell_slot* sorted_slots = nullptr;
    bool staged = false;

    occupied_bins occupied() const { return {masks.data(), prefixes.data()}; }
};

struct partition_workspace
{
    std::vector<cell_slot> boundaries;

    // A partitioned sort needs two scatters, a scan, and a host read of
    // the partition boundaries before the local sorts.
    cell_slot minimum_rows = 0;
    bool active(cell_slot rows) const { return minimum_rows && rows >= minimum_rows; }
};

struct gpu_resident_cells
{
    explicit gpu_resident_cells(gpu_field& source);
    ~gpu_resident_cells();

    gpu_field& field;
    resident_view view{};
    gpu_motion_step motion{};
    gpu_gradient_spacing spacing{};
    real voxel_volume = 0.0;
    std::uint64_t diffusion_epoch = 0, phenotype_epoch = 0, mechanics_epoch = 0;

    column_storage columns;
    host_volumes volume_staging;
    device_buffer<resident_control> control;
    device_buffer<resident_type> types;
    device_buffer<plate_parameters> plate_types;
    coating_disk coating{};
    device_buffer<resident_volume_profile> volume_profiles;
    device_buffer<resident_phenotype_profile> phenotype_profiles;
    device_buffer<resident_target_transitions> target_transitions;
    device_buffer<resident_profile_ids> profiles;
    device_buffer<resident_seed> insertion_seeds;
    device_buffer<type_pair_strength> type_pair_strengths;
    device_buffer<resident_substrate> substrates;
    std::vector<rate_column> secretion_columns;
    device_buffer<rate_column> secretion_table;
    std::vector<metabolic_column> metabolic_columns;
    device_buffer<michaelis_menten> metabolic_kinetics;
    device_buffer<product_release> metabolic_yields;
    device_buffer<resident_membrane> membrane_parameters;
    device_buffer<primitives::membrane_carrier> membrane_carriers;
    device_buffer<chemical_profile> chemical_profiles;
    std::vector<chemical_profile> fork_profiles;
    device_buffer<chemical_species> chemical_species_records;
    device_buffer<chemical_reaction> chemical_reactions;
    device_buffer<chemical_regulator> chemical_regulators;
    device_buffer<chemical_term> chemical_terms;
    device_buffer<lesion_parameters> lesion_classes;
    device_buffer<repair_parameters> repairs;
    std::vector<std::string> lesion_columns;
    device_buffer<chromatin_parameters> loci;
    std::vector<std::string> locus_names;
    device_buffer<real> chemical_partition_shares;
    device_buffer<double> removed_chemistry;
    device_buffer<real> chemical_scratch;
    std::size_t chemical_stride{};
    std::vector<std::string> chemical_pool_names, chemical_flux_names;
    std::vector<production_target> production_variation_targets;
    device_buffer<resident_atp> atp_parameters;
    device_buffer<resident_biosynthesis_type> biosynthesis_types;
    device_buffer<resident_biosynthesis_term> biosynthesis_terms;
    device_buffer<resident_oxidation_type> oxidation_parameters;
    device_buffer<resident_carbon_entry_type> carbon_entry_types;
    device_buffer<resident_carbon_entry_reaction> carbon_entry_reactions;
    device_buffer<resident_carbon_entry_term> carbon_entry_terms;
    device_buffer<resident_buffer_component> buffer_components;
    device_buffer<cell_slot> hybrid_group_rows;
    device_buffer<real> hybrid_group_x, hybrid_group_slope;
    device_buffer<real> support_demand;
    bool support_footprint = false;
    device_buffer<hybrid_metabolism_diagnostics> hybrid_metabolism_stats;
    device_buffer<buffer_shared_diagnostics> buffer_shared_stats;
    std::vector<resident_membrane> membrane_layout;
    bool membrane_lysis_release = false;
    lineage_storage lineage;
    std::shared_ptr<const std::vector<resident_substrate>> snapshot_substrate_profiles;
    std::shared_ptr<const std::vector<real>> snapshot_affinity_profiles;
    device_buffer<gpu_interaction_rates> interaction_rates;
    device_buffer<gpu_interaction_result> interaction_events;
    device_buffer<unsigned long long> interaction_claims;
    device_buffer<std::uint64_t> interaction_keys, ordered_interaction_keys;
    interaction_mode interactions = interaction_mode::ordered;
    device_buffer<real> affinities, chemotaxis, voxel_reach, transformations, asymmetric_probabilities;
    device_buffer<real> maximum_extent;
    device_buffer<float> block_reach, compact_maximum_extent;
    device_buffer<resident_rule> rules;
    device_buffer<gpu_rule_signal> signals;
    device_buffer<unsigned int> contact_by_type, rule_rate_offsets;
    device_buffer<rule_rate_binding> rule_rate_bindings;
    std::shared_ptr<const rule_rate_layout> snapshot_rule_layout;
    bool rule_driven_attacks = false;
    device_buffer<resident_phase> phases;
    device_buffer<gpu_cycle_link> links;
    device_buffer<gpu_pair_voxel_center> centers;
    device_buffer<resident_pair_cell> pairs;
    single_type_radius* radii = nullptr;
    device_buffer<unsigned char> spatial_scratch;
    spatial_xyz* sorted_positions = nullptr;
    device_buffer<resident_velocity> velocities;
    voronoi::parameters sheet{};
    device_buffer<voronoi::shape> sheet_shapes;
    voronoi::dissipation_system sheet_dissipation;
    unsigned int* contact_counts = nullptr;
    gpu_cell_id* contact_ids = nullptr;
    real* contact_reach = nullptr;
    axial_extent* contact_axial = nullptr;
    device_buffer<unsigned int> neighbor_offsets, neighbors;
    device_buffer<cell_slot> heads, tails, moved_count;
    device_buffer<mechanics_membership_link> members;
    std::array<device_buffer<cell_slot>, 2> key_storage;
    gpu::voxel_sort_workspace voxel_sort;
    cell_slot* moved_slots = nullptr;
    cell_slot* bin_keys = nullptr;
    std::array<device_buffer<cell_slot>, 2> bin_rows, snapshot_bin_rows;
    resident_bin_index mechanics_index, diffusion_index;
    partition_workspace partitions;
    bool diffusion_index_dirty = true;
    bool sample_clearance = false;
    unsigned int mechanics_voxels = 0, types_count = 0;
    real previous_mechanics_dt = 0;
    bool capture_contacts = false, generic_spring_forces = false;
    bool compact_snapshots = false;
    bool independent_events = false, can_divide = false;
    // The allocation stride never changes. Only a dense prefix is scheduled.
    cell_slot work_rows = 0;
    cell_slot contact_rows = 0;
    device_scope cell_scope = device_scope::all;
    cell_slot projected_count = 0;
    bool refresh_work_rows = false;
    bool report_phase_times = false;
    bool report_shared_counters = false;
    bool implicit_mechanics_bins = false;
    device_buffer<unsigned int> spring_counts;
    device_buffer<cell_slot> spring_targets, detachments;
    device_buffer<unsigned char> spring_owners;
    device_buffer<resident_attack_state> attacks;
    device_buffer<attack_links> attack_index;
    device_buffer<real> custom_defaults;
    device_buffer<unsigned char> conserved_custom;
    device_buffer<gpu_cell_location> contact_locations;
    device_buffer<mechanics_membership_link> contact_members;
    device_buffer<cell_slot> contact_heads, contact_population;
};

static constexpr unsigned int resident_block = resident_threads_per_block;

static unsigned int resident_blocks(std::size_t work)
{
    const auto blocks = work / resident_block + (work % resident_block != 0);
    if (blocks > std::numeric_limits<int>::max())
        throw std::length_error("Population exceeds the CUDA grid x dimension");
    return static_cast<unsigned int>(blocks);
}

static void schedule_population(gpu_resident_cells& p, cell_slot count, cell_slot capacity)
{
    const auto blocks = static_cast<std::size_t>(resident_blocks(std::max(cell_slot{1}, count)));
    const auto rows = std::min<std::size_t>(capacity, blocks * resident_block);
    if (count > rows || rows > p.columns.row_limit())
        throw std::logic_error("Scheduled population exceeds backed cell rows");
    p.work_rows = static_cast<cell_slot>(rows);
    // Compaction fills the lowest rows. Once a small active prefix fits
    // on the first device, a peer launch would read those rows remotely.
    const auto& group = p.field.devices;
    const bool local = group.multiple() && rows <= capacity / group.size() &&
                       rows < minimum_rows_per_device;
    p.cell_scope = local ? device_scope::primary : device_scope::all;
}
} // namespace BioFVM
