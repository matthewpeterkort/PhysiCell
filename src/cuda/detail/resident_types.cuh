struct resident_control
{
    unsigned int count, next_id, population_events, interaction_removals;
    bool exhausted;
};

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

struct resident_integrity_profile
{
    double damage, repair;
};

struct resident_direction
{
    double axes[3];
};

struct resident_seed
{
    resident_cell_state state;
    double pressure, cytoplasmic_target, speed;
    resident_direction orientation, bias_direction;
    unsigned int geometry_type, nuclei;
    double secretion[resident_max_substrates];
    double death_rates[resident_death_models];
};

static_assert(sizeof(resident_cell_state) == 184);

struct resident_view
{
    resident_cell_state* cells;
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
    const resident_integrity_profile* integrity_profiles;
    double* pressure;
    resident_direction* orientation;
    resident_direction* bias_direction;
    double* cytoplasmic_target;
    double* migration_speed;
    unsigned int* geometry_type;
    unsigned int* nuclei;
    unsigned int substrates_count, capacity, seed;
    resident_rates rates;
};

struct resident_pair_cell
{
    double radius;
    int type;
    bool evaluate, domain_wall;
};

static_assert(sizeof(resident_pair_cell) == 16);
using resident_pair_view = pair_geometry<resident_pair_cell>;
template<class Position>
using fine_pair_view = pair_geometry<resident_pair_cell, Position, float>;

struct resident_velocity
{
    double axes[3];
};

struct resident_bin_index
{
    device_buffer<unsigned int> offsets;
    std::array<unsigned int*, 2> slots{};
    const unsigned int* sorted_slots = nullptr;
    std::size_t sort_bytes = 0, scan_bytes = 0;
    int key_bits = 0;
};

struct resident_slab_rows
{
    unsigned int first, center, center_end, end;
};

struct gpu_resident_cells
{
    gpu_field* field = nullptr;
    resident_view view{};
    gpu_motion_step motion{};
    gpu_gradient_spacing spacing{};
    double voxel_volume = 0.0;
    std::uint64_t phenotype_epoch = 0, mechanics_epoch = 0;

    device_buffer<resident_cell_state> cells;
    device_buffer<double> rate_values, pressure, cytoplasmic_target, migration_speed;
    device_buffer<resident_direction> orientation, bias_direction;
    device_buffer<gpu_cell_location> locations;
    device_buffer<unsigned int> geometry_type, nuclei;
    device_buffer<resident_control> control;
    device_buffer<resident_type> types;
    device_buffer<resident_volume_profile> volume_profiles;
    device_buffer<resident_integrity_profile> integrity_profiles;
    device_buffer<type_pair_strength> type_pair_strengths;
    device_buffer<resident_substrate> substrates;
    device_buffer<gpu_interaction_rates> interaction_rates;
    device_buffer<gpu_interaction_result> interaction_events;
    device_buffer<unsigned long long> interaction_claims;
    device_buffer<std::uint64_t> interaction_keys, ordered_interaction_keys;
    std::size_t interaction_sort_bytes = 0, interaction_select_bytes = 0;
    device_buffer<double> affinities, chemotaxis, voxel_reach, transformations, asymmetric_probabilities;
    device_buffer<double> maximum_extent;
    device_buffer<float> compact_voxel_reach, compact_maximum_extent;
    unsigned int reach_tiles = 0;
    std::size_t maximum_extent_bytes = 0;
    device_buffer<resident_rule> rules;
    device_buffer<gpu_rule_signal> signals;
    device_buffer<resident_phase> phases;
    device_buffer<gpu_cycle_link> links;
    device_buffer<gpu_pair_voxel_center> centers;
    device_buffer<resident_pair_cell> pairs;
    device_buffer<unsigned char> spatial_scratch;
    spatial_xyz* sorted_positions = nullptr;
    unsigned int slab_capacity = 0;
    device_buffer<unsigned int> slab_boundaries;
    std::vector<unsigned int> host_slab_boundaries;
    std::vector<resident_slab_rows> slab_plan;
    device_buffer<resident_velocity> velocities;
    device_buffer<unsigned int> contact_counts;
    device_buffer<unsigned int> neighbor_offsets, neighbors, heads, tails, moved_count;
    device_buffer<mechanics_membership_link> members;
    std::array<device_buffer<unsigned int>, 2> key_storage;
    unsigned int* moved_slots = nullptr;
    unsigned int* bin_keys = nullptr;
    std::array<device_buffer<unsigned int>, 2> bin_rows, snapshot_bin_rows;
    resident_bin_index mechanics_index, diffusion_index;
    bool diffusion_index_dirty = true;
    device_buffer<unsigned char> select_scratch;
    std::size_t select_bytes = 0;
    unsigned int mechanics_voxels = 0, types_count = 0;
    bool capture_contacts = false, automated_springs = false;
    bool report_phase_times = false;
    bool implicit_mechanics_bins = false;
    bool spatial_work = false;
    device_buffer<unsigned int> spring_counts, spring_targets, detachments;
    device_buffer<resident_attack_state> attacks;
    device_buffer<double> custom_values, custom_defaults;
    device_buffer<unsigned char> conserved_custom;
    device_buffer<gpu_cell_location> contact_locations;
    device_buffer<mechanics_membership_link> contact_members;
    device_buffer<unsigned int> contact_heads, contact_ids, contact_population;
};

static constexpr unsigned int resident_block = 128;

static unsigned int resident_blocks(std::size_t work)
{
    return static_cast<unsigned int>((work + resident_block - 1) / resident_block);
}
