/*
###############################################################################
# BioFVM_diffusion_cuda.cu
#
# Dual-backend implementation of the GPU-resident 3D LOD diffusion solver.
# See BioFVM_diffusion_cuda.h for the design rationale.
#
# Compile either way:
#   nvcc -x cu -D BioFVM_USE_CUDA -c BioFVM_diffusion_cuda.cu     (GPU build)
#   g++  -x c++ -fopenmp        -c BioFVM_diffusion_cuda.cu       (CPU fallback)
#
# The two paths implement the *same* numerical algorithm:
#   - per-substrate scalar decay for non-diffusing densities (D==0)
#   - three sequential 1D implicit Thomas sweeps (x, then y, then z) for the
#     diffusing densities, using precomputed forward/back coefficients.
# The CPU fallback strides through SoA memory exactly like the current solver in
# BioFVM_solvers.cpp, so results are identical and can be validated without a
# GPU. The CUDA path transposes the grid between sweeps so that every Thomas
# solve reads a contiguous run (coalesced access) on the device.
###############################################################################
*/

#include "runtime.h"
#include "resident_cells.h"

#include <vector>
#include <cstddef>
#include <cstring>
#include <unordered_map>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <array>
#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <limits>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>

// CUDA runtime must be included at global scope, before entering BioFVM.
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/reverse_iterator.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sort.h>
#endif

namespace BioFVM {

struct secretion_layout
{
    std::size_t base_rows = 0;
    std::vector<unsigned int> overridden_voxels;
    std::vector<unsigned int> changed_voxels;
    std::vector<std::uint64_t> replacement_keys;
};

enum class secretion_layout_update { reuse, rebuild, patch };

static secretion_layout_update prepare_secretion_layout(secretion_layout& layout,
    const gpu_secretion_batch& batch, bool layout_changed, bool force_rebuild,
    gpu_telemetry& telemetry)
{
    if (!layout_changed && !force_rebuild)
        return secretion_layout_update::reuse;

    const auto rebuild = [&] {
        layout.base_rows = batch.keys.size();
        layout.overridden_voxels.clear();
        layout.changed_voxels.clear();
        layout.replacement_keys.clear();
        ++telemetry.secretion_rebuilds;
        return secretion_layout_update::rebuild;
    };
    if (force_rebuild || batch.rebuild_layout || batch.changed_voxels.empty())
        return rebuild();

    const auto limit = gpu_secretion_patch_limit(batch.keys.size());
    auto& changed = layout.changed_voxels;
    changed = batch.changed_voxels;
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    const auto& previous = layout.overridden_voxels;
    std::vector<unsigned int> overridden;
    overridden.reserve(changed.size() + previous.size());
    std::set_union(changed.begin(), changed.end(), previous.begin(), previous.end(),
                   std::back_inserter(overridden));
    if (overridden.size() > limit)
        return rebuild();

    auto& replacement = layout.replacement_keys;
    replacement.clear();
    for (const auto key : batch.keys)
    {
        const auto voxel = static_cast<unsigned int>(key >> 32);
        if (!std::binary_search(overridden.begin(), overridden.end(), voxel))
            continue;
        if (replacement.size() == limit)
            return rebuild();
        replacement.push_back(key);
    }
    std::sort(replacement.begin(), replacement.end());
    layout.overridden_voxels.swap(overridden);
    ++telemetry.secretion_patches;
    return secretion_layout_update::patch;
}

static bool motion_keys_match(const gpu_pair_batch* owner, std::size_t epoch,
                              const gpu_pair_batch* motion, const std::vector<std::uint64_t>& keys)
{
    if (!motion || motion != owner || motion->motion_epoch != epoch || motion->motion_outputs.size() < keys.size())
        return false;
    // A dense secretion row can reuse the device voxel only when it matches the
    // host's final placement and eligibility order after events and compaction.
    for (std::size_t row = 0; row < keys.size(); ++row)
    {
        const auto voxel = motion->motion_outputs[row].diffusion_voxel;
        if (voxel < 0 || keys[row] != gpu_secretion_key(static_cast<unsigned int>(voxel), static_cast<unsigned int>(row)))
            return false;
    }
    return true;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double axis_gradient(const double* center, unsigned int coordinate, unsigned int extent,
                             std::ptrdiff_t stride, double spacing)
{
    const bool low = coordinate == 0;
    const bool high = coordinate == extent - 1;
    const double scale = 1.0 / ((low || high) ? spacing : (2.0 * spacing));
    return (center[high ? 0 : stride] - center[low ? 0 : -stride]) * scale;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void sample_gradient(const double* field, unsigned int nx, unsigned int ny, unsigned int nz,
                            unsigned int nv, unsigned int voxel, unsigned int substrate,
                            gpu_gradient_spacing spacing, double* values)
{
    const auto plane = static_cast<std::size_t>(nx) * ny;
    const auto* center = field + static_cast<std::size_t>(substrate) * nv + voxel;
    values[0] = axis_gradient(center, voxel % nx, nx, 1, spacing.dx);
    values[1] = axis_gradient(center, (voxel / nx) % ny, ny, nx, spacing.dy);
    values[2] = axis_gradient(center, voxel / plane, nz, plane, spacing.dz);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void normalize_motility(double (&vector)[3])
{
    double squared = 1e-32;
    for (const double v : vector)
        squared += v * v;
    const double magnitude = sqrt(squared);
    for (double& v : vector)
        v = magnitude <= 1e-16 ? 0.0 : v / magnitude;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static std::uint64_t mix_random_bits(std::uint64_t value)
{
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double cell_random(unsigned int seed, std::uint64_t step, unsigned int cell,
                          unsigned int purpose, unsigned int draw)
{
    const auto seed_cell = (static_cast<std::uint64_t>(seed) << 32) | cell;
    const auto purpose_draw = (static_cast<std::uint64_t>(purpose) << 32) | draw;
    const auto stream = mix_random_bits(seed_cell + 0x9e3779b97f4a7c15ULL);
    const auto phase = mix_random_bits(step + 0x632be59bd9b4e019ULL);
    return static_cast<double>(mix_random_bits(stream ^ phase ^ purpose_draw) >> 11) *
           (1.0 / 9007199254740992.0);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void random_unit_direction(double z_draw, double angle_draw, bool flat, double (&direction)[3])
{
    constexpr double two_pi = 6.283185307179586476925286766559;
    const auto z = flat ? 0.0 : 2.0 * z_draw - 1.0;
    const auto theta = two_pi * angle_draw;
    const auto radius = sqrt(1.0 - z * z);
    direction[0] = radius * cos(theta);
    direction[1] = radius * sin(theta);
    direction[2] = z;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_division_output compute_division_displacement(const gpu_division_input& input,
                                                          unsigned int seed, std::uint64_t step)
{
    gpu_division_output result{};
    random_unit_direction(cell_random(seed, step, input.id, 11, 0),
                           cell_random(seed, step, input.id, 11, 1), false, result.displacement);
    const auto& orientation = input.orientation;
    const auto& draw = result.displacement;
    const auto projection = input.polarity * (draw[0] * orientation[0] + draw[1] * orientation[1] +
                                               draw[2] * orientation[2]);
    for (int axis = 0; axis < 3; ++axis)
        result.displacement[axis] = (draw[axis] - projection * orientation[axis]) * input.radius;
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void compute_motility(const double* field, unsigned int nx, unsigned int ny, unsigned int nz,
                             unsigned int nv, gpu_gradient_spacing spacing,
                             const gpu_motility_input& input, const double* weights,
                             gpu_motility_output& output, gpu_motility_random random)
{
    double generated[3];
    const double* random_direction;
    if (random.enabled)
    {
        constexpr unsigned int motility_purpose = 1;
        const auto& draw = input.draw;
        const auto uniform = [&](unsigned int index) {
            return cell_random(random.seed, random.step, draw.cell_id, motility_purpose, index);
        };
        if (!(uniform(0) < random.dt / draw.persistence_time || draw.persistence_time < random.dt))
        {
            output = {};
            return;
        }
        random_unit_direction(uniform(1), uniform(2), draw.restrict_to_2D, generated);
        random_direction = generated;
    }
    else
        random_direction = input.random_direction;
    output.redrawn = true;
    auto& direction = output.bias_direction;
    if (input.mode == gpu_motility_bias::none)
    {
        for (int axis = 0; axis < 3; ++axis)
            direction[axis] = input.bias_direction[axis];
    }
    else if (input.mode == gpu_motility_bias::single)
    {
        sample_gradient(field, nx, ny, nz, nv, input.voxel, input.substrate, spacing, direction);
        for (double& v : direction)
            v *= input.direction;
        normalize_motility(direction);
    }
    else
    {
        for (double& v : direction)
            v = 0.0;
        for (unsigned int s = 0; s < input.weight_count; ++s)
        {
            double gradient[3];
            sample_gradient(field, nx, ny, nz, nv, input.voxel, s, spacing, gradient);
            if (input.mode == gpu_motility_bias::normalized_weighted)
                normalize_motility(gradient);
            for (int axis = 0; axis < 3; ++axis)
                direction[axis] += weights[input.weight_offset + s] * gradient[axis];
        }
        normalize_motility(direction);
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        output.velocity[axis] = input.bias * direction[axis];
        output.velocity[axis] += (1.0 - input.bias) * random_direction[axis];
    }
    normalize_motility(output.velocity);
    for (double& v : output.velocity)
        v *= input.speed;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static int motion_voxel(const gpu_motion_grid& grid, const double (&position)[3])
{
    unsigned int coordinates[3];
    for (int axis = 0; axis < 3; ++axis)
    {
        if (!(position[axis] >= grid.minimum[axis] && position[axis] <= grid.maximum[axis]))
            return -1;
        const auto coordinate = floor((position[axis] - grid.minimum[axis]) / grid.spacing[axis]);
        coordinates[axis] = coordinate >= grid.extent[axis]
            ? grid.extent[axis] - 1 : static_cast<unsigned int>(coordinate);
    }
    return static_cast<int>((coordinates[2] * grid.extent[1] + coordinates[1]) *
                            grid.extent[0] + coordinates[0]);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void integrate_motion(const gpu_motion_step& step, gpu_motion_row& row)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        row.position[axis] += step.current_scale * row.velocity[axis];
        row.position[axis] += step.previous_scale * row.previous_velocity[axis];
    }
    row.mechanics_voxel = motion_voxel(step.mechanics_grid, row.position);
    row.diffusion_voxel = motion_voxel(step.diffusion_grid, row.position);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_cell_location integrate_pair_motion(const gpu_motion_step& step, const gpu_pair_cell& cell,
                                                    const gpu_cell_location& position, const gpu_pair_result& pair,
                                                    const gpu_pair_motion_input& input, bool velocity_includes_motility)
{
    gpu_motion_row row{};
    for (int axis = 0; axis < 3; ++axis)
    {
        row.position[axis] = position.position[axis];
        row.velocity[axis] = velocity_includes_motility ? pair.velocity[axis]
            : cell.evaluate ? pair.velocity[axis] + input.motility[axis] : cell.velocity[axis];
        row.previous_velocity[axis] = input.previous_velocity[axis];
    }
    integrate_motion(step, row);
    return {{row.position[0], row.position[1], row.position[2]}, row.mechanics_voxel, row.diffusion_voxel};
}

bool gpu_pair_batch::append_affinity_override(std::size_t slot, const std::vector<double>& cell_affinities)
{
    if (types == 0 || cell_affinities.size() < types || cells[slot].type < 0 ||
        static_cast<unsigned int>(cells[slot].type) >= types)
        return false;

    const auto offset = static_cast<std::size_t>(cells[slot].type) * types;
    if (std::memcmp(affinities.data() + offset, cell_affinities.data(), types * sizeof(double)) == 0)
        return true;
    const auto row = affinities.size() / types;
    if (row >= std::numeric_limits<unsigned int>::max())
        return false;
    if (affinity_overrides.empty())
        affinity_overrides.resize(cells.size(), 0);
    affinity_overrides[slot] = static_cast<unsigned int>(row) + 1;
    affinities.insert(affinities.end(), cell_affinities.begin(), cell_affinities.begin() + types);
    return true;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_phenotype_output update_phenotype_values(const gpu_phenotype_input& input, double dt)
{
    gpu_phenotype_output result{};
    result.fluid = input.fluid + dt * input.fluid_rate * (input.target_fluid * input.total - input.fluid);
    if (result.fluid < 0.0)
        result.fluid = 0.0;
    result.nuclear_fluid = (input.nuclear / (input.total + 1e-16)) * result.fluid;
    result.cytoplasmic_fluid = result.fluid - result.nuclear_fluid;
    result.nuclear_solid = input.nuclear_solid + dt * input.nuclear_rate * (input.target_nuclear - input.nuclear_solid);
    if (result.nuclear_solid < 0.0)
        result.nuclear_solid = 0.0;
    result.target_cytoplasmic = input.target_ratio * input.target_nuclear;
    result.cytoplasmic_solid = input.cytoplasmic_solid +
        dt * input.cytoplasmic_rate * (result.target_cytoplasmic - input.cytoplasmic_solid);
    if (result.cytoplasmic_solid < 0.0)
        result.cytoplasmic_solid = 0.0;
    result.nuclear = result.nuclear_solid + result.nuclear_fluid;
    result.cytoplasmic = result.cytoplasmic_solid + result.cytoplasmic_fluid;
    result.calcified = input.calcified + dt * input.calcification_rate * (1.0 - input.calcified);
    result.total = result.cytoplasmic + result.nuclear;
    result.fluid_fraction = result.fluid / (1e-16 + result.total);
    constexpr double four_thirds_pi = 4.188790204786391;
    constexpr double one_third = 0.333333333333333333333333333333333333333;
    result.radius = pow(result.total / four_thirds_pi, one_third);
    result.nuclear_radius = pow(result.nuclear / four_thirds_pi, one_third);
    result.surface_area = (result.total / result.radius) * 3.0;
    result.damage = input.damage;
    if (input.damage_rate > 1e-8 || input.repair_rate > 1e-8)
        result.damage = (result.damage + dt * input.damage_rate) / (1.0 + dt * input.repair_rate);
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static int select_transformation(const gpu_transformation_cell& cell, const double* rates,
                                 double dt, unsigned int seed, std::uint64_t step)
{
    for (auto rate = cell.first_rate; rate < cell.end_rate; ++rate)
    {
        const auto type = rate - cell.first_rate;
        if (cell_random(seed, step, cell.id, 8, type) <= rates[rate] * dt)
            return static_cast<int>(type);
    }
    return -1;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_lifecycle_result evaluate_lifecycle(const gpu_lifecycle_cell& cell, const gpu_cycle_link* links,
                                               const gpu_death_choice* deaths, double dt, unsigned int seed,
                                               std::uint64_t step)
{
    auto phase = cell.current_phase;
    auto rupture = cell.rupture_volume;
    gpu_lifecycle_result result{0.0, -1, -1, false, false};
    for (auto i = cell.first_death; i < cell.end_death; ++i)
    {
        const auto model = i - cell.first_death;
        if (cell_random(seed, step, cell.id, 2, model) < deaths[i].rate * dt)
        {
            result.death_model = static_cast<int>(model);
            phase = deaths[i].initial_phase;
            rupture = cell.total_volume * deaths[i].relative_rupture;
            break;
        }
    }
    result.elapsed = phase.elapsed + dt;
    for (auto i = phase.first_link; i < phase.end_link; ++i)
    {
        const auto& link = links[i];
        if (link.waits_for_rupture && cell.total_volume < rupture)
            continue;
        const auto transition = link.fixed_duration
            ? result.elapsed > (1.0 / link.rate) - 0.5 * dt
            : cell_random(seed, step, cell.id, 3, i - phase.first_link) < link.rate * dt;
        if (!transition)
            continue;
        result.divide = phase.divide;
        result.remove = phase.remove;
        if (!result.remove)
        {
            result.destination = link.destination;
            result.elapsed = 0.0;
        }
        break;
    }
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_interaction_result propose_interactions(unsigned int slot, const gpu_interaction_cell* cells,
                                                   const gpu_interaction_rates* rates, unsigned int types,
                                                   const unsigned int* offsets, const unsigned int* contacts,
                                                   double dt, unsigned int seed, std::uint64_t step)
{
    const auto& actor = cells[slot];
    gpu_interaction_result result{gpu_no_contact, gpu_no_contact, gpu_no_contact, false};
    if (!actor.eligible || actor.death != gpu_contact_death::live)
        return result;
    result.attack = actor.attack_target;
    const auto first = offsets ? offsets[slot] : 0;
    const auto end = offsets ? offsets[slot + 1] : 0;
    for (auto edge = first; edge < end; ++edge)
    {
        const auto target_slot = contacts[edge];
        const auto& target = cells[target_slot];
        if (target.volume < 1e-15)
            break;
        const auto draw = edge - first;
        const auto& rate = rates[static_cast<std::size_t>(slot) * types + target.type];
        auto phagocytosis = rate.phagocytosis;
        if (target.death == gpu_contact_death::apoptotic)
            phagocytosis = actor.apoptotic_phagocytosis;
        else if (target.death == gpu_contact_death::necrotic)
            phagocytosis = actor.necrotic_phagocytosis;
        else if (target.death == gpu_contact_death::other)
            phagocytosis = actor.other_phagocytosis;
        if (result.ingest == gpu_no_contact && cell_random(seed, step, actor.id, 4, draw) < phagocytosis * dt)
            result.ingest = target_slot;
        if (target.death != gpu_contact_death::live)
            continue;

        const auto immunogenicity = rates[static_cast<std::size_t>(target_slot) * types + actor.type].immunogenicity;
        if (result.attack == gpu_no_contact &&
            cell_random(seed, step, actor.id, 5, draw) < rate.attack * immunogenicity * dt)
            result.attack = target_slot;
        if (result.fuse == gpu_no_contact && cell_random(seed, step, actor.id, 6, draw) < rate.fusion * dt)
            result.fuse = target_slot;
    }
    if (result.attack != gpu_no_contact)
        result.stop_attack = cells[result.attack].death != gpu_contact_death::live ||
            cell_random(seed, step, actor.id, 7, 0) < dt / (1e-15 + actor.attack_duration);
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static unsigned long long claim_key(unsigned int id, bool fusion)
{
    return 2ULL * id + static_cast<unsigned int>(fusion);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void filter_interaction_claims(gpu_interaction_result& result, unsigned int id,
                                       const unsigned long long* claimed)
{
    if (result.ingest != gpu_no_contact && claimed[result.ingest] != claim_key(id, false))
        result.ingest = gpu_no_contact;
    if (result.fuse != gpu_no_contact && claimed[result.fuse] != claim_key(id, true))
        result.fuse = gpu_no_contact;
}

struct mechanics_membership_link
{
    unsigned int next, previous;
    int voxel;
};

struct spatial_xyz
{
    double position[3];
};

struct type_pair_strength
{
    double repulsion, adhesion;
};

template<class Cell, class Position = gpu_cell_location, class Reach = double>
struct pair_geometry
{
    gpu_motion_grid domain;
    const Cell* cells;
    const Position* positions;
    const gpu_pair_voxel_center* centers;
    const Reach* voxel_reach;
    const unsigned int *voxel_offsets, *voxel_cells, *neighbor_offsets, *neighboring_voxels;
    const double* affinities;
    const unsigned int* affinity_overrides;
    unsigned int types;
    const unsigned int* voxel_heads;
    const mechanics_membership_link* linked_members;
    const Reach* maximum_extent = nullptr;
    const resident_type* mechanical_types = nullptr;
    const type_pair_strength* type_pair_strengths = nullptr;
    unsigned int geometry_base = 0; // First sorted row stored in both geometry arrays.
};

using pair_view = pair_geometry<gpu_pair_cell>;

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static bool pair_neighbor_voxel(const gpu_cell_location& position, double reach,
                                const gpu_pair_voxel_center& home, const gpu_pair_voxel_center& other,
                                double other_reach)
{
    double squared = 0.0;
    double delta = 0.0;
    int dimensions = 0;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (home.center[axis] == other.center[axis])
            continue;
        delta = position.position[axis] - 0.5 * (home.center[axis] + other.center[axis]);
        squared += delta * delta;
        ++dimensions;
    }
    const double limit = reach + other_reach;
    return dimensions == 1 ? !(fabs(delta) > limit) : !(squared > limit * limit);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void apply_domain_wall(const gpu_motion_grid& domain, const double* position,
                              double radius, gpu_pair_result& result)
{
    double distance = 9e99;
    int face = -1;
    for (int axis = 0; axis < 3; ++axis)
    {
        const double lower = position[axis] - domain.minimum[axis];
        const double upper = domain.maximum[axis] - position[axis];
        if (lower < distance)
        {
            distance = lower;
            face = 2 * axis;
        }
        if (upper < distance)
        {
            distance = upper;
            face = 2 * axis + 1;
        }
    }

    const double x = position[0], y = position[1], z = position[2];
    constexpr double tolerance = 1e-7;
    constexpr double one_over_sqrt_3 = 0.57735026919;
    if (fabs(x - y) < tolerance && fabs(y - z) < tolerance && fabs(x - z) < tolerance)
    {
        // Preserve the 3D diagonal direction used by distance_to_domain_edge.
        if (x != 0 && y != 0)
        {
            result.displacement[0] = x > 0 ? -one_over_sqrt_3 : one_over_sqrt_3;
            result.displacement[1] = y > 0 ? -one_over_sqrt_3 : one_over_sqrt_3;
            result.displacement[2] = result.displacement[0];
        }
    }
    else
    {
        for (double& value : result.displacement)
            value = 0.0;
        if (face >= 0)
            result.displacement[face / 2] = face % 2 == 0 ? 1.0 : -1.0;
    }
    if (distance < radius)
    {
        double force = 1.0 - distance / radius;
        force *= force;
        force *= 100.0;
        if (!(fabs(force) < 1e-16))
            for (int axis = 0; axis < 3; ++axis)
                result.velocity[axis] += force * result.displacement[axis];
    }
}

template<class Cell, class Position, class Reach>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double pair_affinity(const pair_geometry<Cell, Position, Reach>& view, unsigned int slot, int target_type)
{
    const auto override_row = view.affinity_overrides ? view.affinity_overrides[slot] : 0;
    const auto row = override_row ? override_row - 1 :
        static_cast<unsigned int>(view.cells[slot - view.geometry_base].type);
    return view.affinities[static_cast<std::size_t>(row) * view.types + target_type];
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void propose_attachments(const pair_view& view, unsigned int slot, const gpu_attachment_rates* rates,
                                const unsigned int* offsets, const unsigned int* contact_offsets,
                                const unsigned int* contacts, unsigned char* attach, unsigned char* detach,
                                double dt, unsigned int seed, std::uint64_t step)
{
    const auto& rate = rates[slot];
    const auto id = static_cast<unsigned int>(view.cells[slot].id);
    for (auto edge = offsets[slot]; edge < offsets[slot + 1]; ++edge)
        detach[edge] = rate.eligible && cell_random(seed, step, id, 9, edge - offsets[slot]) <= rate.detach * dt;
    const auto first = contact_offsets ? contact_offsets[slot] : 0;
    const auto end = contact_offsets ? contact_offsets[slot + 1] : 0;
    for (auto edge = first; edge < end; ++edge)
    {
        const auto affinity = pair_affinity(view, slot, view.cells[contacts[edge]].type);
        attach[edge] = rate.eligible && cell_random(seed, step, id, 10, edge - first) <= rate.attach * dt * affinity;
    }
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_spring_velocity apply_pair_springs(const pair_view& view, unsigned int slot, gpu_pair_result& pair,
                                               const gpu_pair_motion_input& motion, const double* elasticity,
                                               const unsigned int* offsets, const unsigned int* targets)
{
    const auto& cell = view.cells[slot];
    auto& velocity = pair.velocity;
    if (cell.evaluate)
        for (int axis = 0; axis < 3; ++axis)
            velocity[axis] += motion.motility[axis];

    for (auto edge = offsets[slot]; edge < offsets[slot + 1]; ++edge)
    {
        const auto other = targets[edge];
        const auto own = elasticity[slot] * pair_affinity(view, slot, view.cells[other].type);
        const auto their = elasticity[other] * pair_affinity(view, other, cell.type);
        const auto strength = sqrt(own * their);
        for (int axis = 0; axis < 3; ++axis)
        {
            const auto displacement = view.positions[other].position[axis] - view.positions[slot].position[axis];
            velocity[axis] += strength * displacement;
        }
    }
    return {{velocity[0], velocity[1], velocity[2]}};
}

struct ignore_pair_contact
{
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
    __host__ __device__
#endif
    void operator()(unsigned int, unsigned int) const {}
};

template<class Cell>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double pair_cell_reach(const Cell& cell, const resident_type* types)
{
    if constexpr (std::is_same_v<Cell, gpu_pair_cell>)
        return cell.reach;
    else
    {
#if defined(__CUDA_ARCH__)
        return __dmul_rn(cell.radius, types[cell.type].relative_reach);
#else
        return cell.radius * types[cell.type].relative_reach;
#endif
    }
}

template<bool write_contacts, bool compact_ranges = false, class Cell, class Position, class Reach, class Contact>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void visit_pair_bin(const pair_geometry<Cell, Position, Reach>& view, unsigned int i, unsigned int voxel,
                           gpu_pair_result& result, unsigned int* contacts, Contact& contact, unsigned int& count)
{
    const auto& cell = view.cells[i - view.geometry_base];
    const auto& position = view.positions[i - view.geometry_base];
    const bool linked = !compact_ranges && view.linked_members;
    const auto first = linked ? view.voxel_heads[voxel] : view.voxel_offsets[voxel];
    const auto end = linked ? gpu_no_contact : view.voxel_offsets[voxel + 1];
    for (auto j = first; j != end; j = linked ? view.linked_members[j].next : j + 1)
    {
        constexpr bool sorted_geometry = std::is_same_v<Position, spatial_xyz>;
        const auto other_index = sorted_geometry || linked ? j : view.voxel_cells[j];
        if (i == other_index)
            continue;
        const auto& other = view.cells[other_index - view.geometry_base];
        double displacement[3];
        double distance_squared = 0.0;
        for (int axis = 0; axis < 3; ++axis)
        {
            displacement[axis] = position.position[axis] - view.positions[other_index - view.geometry_base].position[axis];
            distance_squared += displacement[axis] * displacement[axis];
            if (!write_contacts)
                result.displacement[axis] = displacement[axis];
        }
        const double reach = pair_cell_reach(cell, view.mechanical_types) + pair_cell_reach(other, view.mechanical_types);
        const double radius = cell.radius + other.radius;
        const auto& own_strength = [&]() -> const auto& {
            if constexpr (std::is_same_v<Cell, gpu_pair_cell>) return cell;
            else return view.mechanical_types[cell.type];
        }();
        const auto& other_strength = [&]() -> const auto& {
            if constexpr (std::is_same_v<Cell, gpu_pair_cell>) return other;
            else return view.mechanical_types[other.type];
        }();
        const auto* type_pairs = view.type_pair_strengths;
        const double repulsion = type_pairs ? 0.0 : own_strength.repulsion * other_strength.repulsion;
        const double limit = radius > reach ? radius : reach;
        if (distance_squared > limit * limit * (1.0 + 1e-12) &&
            repulsion >= 0.0 && repulsion <= 1.7976931348623157e308)
            continue;

        double distance = sqrt(distance_squared);
        if (distance < 0.00001)
            distance = 0.00001;
        const bool adjacent = distance < reach;
        if (write_contacts)
        {
            if (adjacent)
            {
                if (contacts)
                    contacts[count] = sorted_geometry ? view.voxel_cells[other_index] : other_index;
                contact(other_index, count++);
            }
            continue;
        }
        double force = 0.0;
        if (!(distance > radius))
        {
            force = -distance / radius + 1.0;
            force *= force;
            result.pressure += force / 0.027288820670331;
        }
        const auto* strengths = type_pairs ?
            type_pairs + static_cast<std::size_t>(cell.type) * view.types + other.type : nullptr;
        force *= strengths ? strengths->repulsion : sqrt(repulsion);
        if (adjacent)
        {
            double adhesion = -distance / reach + 1.0;
            adhesion *= adhesion;
            if (strengths)
                adhesion *= strengths->adhesion;
            else
            {
                const auto my_affinity = pair_affinity(view, i, other.type);
                const auto their_affinity = pair_affinity(view, other_index, cell.type);
                adhesion *= sqrt((own_strength.adhesion * my_affinity) * (other_strength.adhesion * their_affinity));
            }
            force -= adhesion;
            contact(other_index, count++);
        }
        if (fabs(force) < 1e-16)
            continue;
        force /= distance;
        for (int axis = 0; axis < 3; ++axis)
            result.velocity[axis] += displacement[axis] * force;
    }
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static unsigned int clamped_bin(double coordinate, unsigned int extent)
{
    return static_cast<unsigned int>(fmin(fmax(floor(coordinate), 0.0), extent - 1.0));
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double bin_axis_distance_squared(double origin, double spacing, unsigned int bin)
{
    const auto lower = bin * spacing;
    const auto delta = fmax(0.0, fmax(lower - origin, origin - (lower + spacing)));
    return delta * delta;
}

template<bool write_contacts, class Cell, class Position, class Reach, class Contact>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static unsigned int visit_implicit_bins(const pair_geometry<Cell, Position, Reach>& view, unsigned int i,
    gpu_pair_result& result, unsigned int* contacts, Contact& contact)
{
    const auto& cell = view.cells[i - view.geometry_base];
    const auto& grid = view.domain;
    const auto extent = fmax(cell.radius, pair_cell_reach(cell, view.mechanical_types));
    const auto reach = extent + *view.maximum_extent;
    double origin[3];
    unsigned int lower[3], upper[3];
    for (int axis = 0; axis < 3; ++axis)
    {
        origin[axis] = view.positions[i - view.geometry_base].position[axis] - grid.minimum[axis];
        lower[axis] = clamped_bin((origin[axis] - reach) / grid.spacing[axis], grid.extent[axis]);
        upper[axis] = clamped_bin((origin[axis] + reach) / grid.spacing[axis], grid.extent[axis]);
    }
    const auto tiles_x = (grid.extent[0] + 1) / 2;
    const auto tiles_y = (grid.extent[1] + 1) / 2;
    unsigned int count = 0;
    for (auto z = lower[2]; z <= upper[2]; ++z)
    {
        const auto dz2 = bin_axis_distance_squared(origin[2], grid.spacing[2], z);
        for (auto y = lower[1]; y <= upper[1]; ++y)
        {
            const auto dyz2 = dz2 + bin_axis_distance_squared(origin[1], grid.spacing[1], y);
            const auto offset = (z * grid.extent[1] + y) * grid.extent[0];
            const auto tile_offset = ((z / 2) * tiles_y + y / 2) * tiles_x;
            for (auto x = lower[0]; x <= upper[0]; ++x)
            {
                const auto voxel = offset + x;
                if (view.voxel_offsets[voxel] == view.voxel_offsets[voxel + 1])
                    continue;
                auto extent_row = voxel;
                // The compact path stores one conservative extent per 2×2×2 bins.
                if constexpr (std::is_same_v<Reach, float>)
                    extent_row = tile_offset + x / 2;
                const auto limit = extent + view.voxel_reach[extent_row];
                const auto distance2 = dyz2 + bin_axis_distance_squared(origin[0], grid.spacing[0], x);
                if (distance2 <= limit * limit * (1.0 + 1e-12))
                    visit_pair_bin<write_contacts, true>(view, i, voxel, result, contacts, contact, count);
            }
        }
    }
    return count;
}

template<bool write_contacts, bool implicit_bins = false, class Cell, class Position, class Reach, class Contact = ignore_pair_contact>
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void visit_pairs(const pair_geometry<Cell, Position, Reach>& view, unsigned int i, gpu_pair_result& result, unsigned int* contacts,
                        Contact contact = {})
{
    const auto& cell = view.cells[i - view.geometry_base];
    if constexpr (!write_contacts)
    {
        result = {};
        if constexpr (std::is_same_v<Cell, gpu_pair_cell>)
            for (int axis = 0; axis < 3; ++axis)
            {
                result.velocity[axis] = cell.velocity[axis];
                result.displacement[axis] = cell.displacement[axis];
            }
    }
    if (!cell.evaluate)
        return;
    const auto& position = view.positions[i - view.geometry_base];
    if (!write_contacts && cell.domain_wall)
        apply_domain_wall(view.domain, position.position, cell.radius, result);

    if constexpr (implicit_bins)
    {
        const auto count = visit_implicit_bins<write_contacts>(view, i, result, contacts, contact);
        if (!write_contacts)
            result.contacts = count;
    }
    else
    {
        unsigned int count = 0;
        const auto home = static_cast<unsigned int>(position.mechanics_voxel);
        const auto local_extent = view.maximum_extent ? fmax(cell.radius, pair_cell_reach(cell, view.mechanical_types)) : pair_cell_reach(cell, view.mechanical_types);
        for (auto bin = view.neighbor_offsets[home]; bin < view.neighbor_offsets[home + 1]; ++bin)
        {
            const auto voxel = view.neighboring_voxels[bin];
            const bool empty = view.linked_members ? view.voxel_heads[voxel] == gpu_no_contact :
                view.voxel_offsets[voxel] == view.voxel_offsets[voxel + 1];
            if (empty)
                continue;
            if (voxel == home || pair_neighbor_voxel(position, local_extent, view.centers[home], view.centers[voxel],
                                                      view.voxel_reach[voxel]))
                visit_pair_bin<write_contacts>(view, i, voxel, result, contacts, contact, count);
        }
        if (view.maximum_extent)
        {
            const auto search = local_extent + *view.maximum_extent;
            const auto& grid = view.domain;
            if (search > fmin(grid.spacing[0], fmin(grid.spacing[1], grid.spacing[2])))
            {
                const unsigned int home_coordinate[]{
                    home % grid.extent[0],
                    home / grid.extent[0] % grid.extent[1],
                    home / grid.extent[0] / grid.extent[1]};
                unsigned int lower[3], upper[3];
                for (int axis = 0; axis < 3; ++axis)
                {
                    const auto origin = position.position[axis] - grid.minimum[axis];
                    lower[axis] = clamped_bin((origin - search) / grid.spacing[axis], grid.extent[axis]);
                    upper[axis] = clamped_bin((origin + search) / grid.spacing[axis], grid.extent[axis]);
                }
                for (unsigned int x = lower[0]; x <= upper[0]; ++x)
                    for (unsigned int y = lower[1]; y <= upper[1]; ++y)
                        for (unsigned int z = lower[2]; z <= upper[2]; ++z)
                        {
                            if (x + 1 >= home_coordinate[0] && x <= home_coordinate[0] + 1 &&
                                y + 1 >= home_coordinate[1] && y <= home_coordinate[1] + 1 &&
                                z + 1 >= home_coordinate[2] && z <= home_coordinate[2] + 1)
                                continue;
                            const auto voxel = (z * grid.extent[1] + y) * grid.extent[0] + x;
                            const auto bound = local_extent + view.voxel_reach[voxel];
                            double squared = 0.0;
                            for (int axis = 0; axis < 3; ++axis)
                            {
                                const auto delta = fmax(0.0, fabs(position.position[axis] -
                                    view.centers[voxel].center[axis]) - 0.5 * grid.spacing[axis]);
                                squared += delta * delta;
                            }
                            if (squared <= bound * bound * (1.0 + 1e-12))
                                visit_pair_bin<write_contacts>(view, i, voxel, result, contacts, contact, count);
                        }
            }
        }
        if (!write_contacts)
            result.contacts = count;
    }
}

static void prepare_contact_offsets(gpu_pair_batch& batch)
{
    batch.contact_offsets.resize(batch.cells.size() + 1);
    batch.contact_offsets[0] = 0;
    for (std::size_t i = 0; i < batch.results.size(); ++i)
    {
        const auto total = static_cast<unsigned long long>(batch.contact_offsets[i]) + batch.results[i].contacts;
        if (total > 0xffffffffULL)
            throw std::length_error("Too many mechanics contacts for one CUDA batch");
        batch.contact_offsets[i + 1] = static_cast<unsigned int>(total);
    }
    batch.contact_cells.resize(batch.contact_offsets.back());
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double evaluate_density_rule(const double* density, unsigned int voxels,
                                    const gpu_rule_signal* signals, const gpu_rule& rule,
                                    const gpu_rule_job& job)
{
    double up = 0.0, down = 0.0;
    bool applies = false;
    for (auto i = rule.first_signal; i < rule.end_signal; ++i)
    {
        const auto& input = signals[i];
        const bool use_signal = !job.dead || input.applies_to_dead;
        const auto offset = static_cast<std::size_t>(input.substrate) * voxels + job.voxel;
        const double signal = use_signal ? density[offset] / input.scale : 0.0;
        const double term = pow(signal / input.half, input.power);
        if (input.increases)
            up += term;
        else
            down += term;
        applies |= use_signal;
    }
    if (!applies)
        return -9e99;
    const double raised = rule.base + (rule.maximum - rule.base) * (up / (1.0 + up));
    return raised + (rule.minimum - raised) * (down / (1.0 + down));
}

// =============================================================================
//  CUDA BACKEND
// =============================================================================
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)

static void check_cuda(cudaError_t status, const char* operation, const char* file, int line)
{
    if (status == cudaSuccess)
        return;
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("[BioFVM-CUDA] ") + operation + " failed at " + file + ":" +
                             std::to_string(line) + ": " + cudaGetErrorString(status));
}

#define CUDA_CHECK(call)                                                       \
    check_cuda((call), #call, __FILE__, __LINE__)

template<class T>
static void free_device_allocation(T*& pointer) noexcept
{
    if (pointer)
        cudaFree(pointer);
    pointer = nullptr;
}

template<class T>
static void release_device_allocation(T*& pointer)
{
    if (pointer)
        CUDA_CHECK(cudaFree(pointer));
    pointer = nullptr;
}

template<class T>
static void replace_device_allocation(T*& pointer, std::size_t count)
{
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
        throw std::length_error("CUDA allocation size overflows size_t");
    release_device_allocation(pointer);
    CUDA_CHECK(cudaMalloc(&pointer, count * sizeof(T)));
}

void gpu_finish_pending_work()
{
    CUDA_CHECK(cudaDeviceSynchronize());
}

template<class T>
struct device_buffer
{
    T* data = nullptr;
    std::size_t capacity = 0;

    device_buffer() = default;
    device_buffer(const device_buffer&) = delete;
    device_buffer& operator=(const device_buffer&) = delete;

    device_buffer(device_buffer&& other) noexcept
        : data(std::exchange(other.data, nullptr)), capacity(std::exchange(other.capacity, 0))
    {}

    device_buffer& operator=(device_buffer&& other) noexcept
    {
        if (this != &other)
        {
            free_device_allocation(data);
            data = std::exchange(other.data, nullptr);
            capacity = std::exchange(other.capacity, 0);
        }
        return *this;
    }

    ~device_buffer() { free_device_allocation(data); }

    void reserve(std::size_t count, bool grow = true)
    {
        if (count > capacity)
        {
            const auto new_capacity = count + (grow ? count / 2 : 0);
            if (new_capacity < count || new_capacity > std::numeric_limits<std::size_t>::max() / sizeof(T))
                throw std::length_error("CUDA buffer capacity overflows size_t");
            capacity = 0;
            replace_device_allocation(data, new_capacity);
            capacity = new_capacity;
        }
    }

    const T* upload(const std::vector<T>& values)
    {
        reserve(values.size());
        if (!values.empty())
            CUDA_CHECK(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
        return data;
    }

    void download(std::vector<T>& values) const
    {
        if (!values.empty())
            CUDA_CHECK(cudaMemcpy(values.data(), data, values.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

struct gpu_field
{
    gpu_field() = default;
    gpu_field(const gpu_field&) = delete;
    gpu_field& operator=(const gpu_field&) = delete;

    ~gpu_field() noexcept
    {
        free_device_allocation(d_soa);
        free_device_allocation(d_tmp);
        free_device_allocation(d_c1);
        free_device_allocation(d_denom_x);
        free_device_allocation(d_cx);
        free_device_allocation(d_denom_y);
        free_device_allocation(d_cy);
        free_device_allocation(d_denom_z);
        free_device_allocation(d_cz);
        free_device_allocation(d_diff_subs);
        free_device_allocation(d_nodiff_subs);
        free_device_allocation(d_nodiff_decay);
        free_device_allocation(d_dirichlet);
        free_device_allocation(d_sec_keys);
        free_device_allocation(d_sec_t1);
        free_device_allocation(d_sec_t2);
        free_device_allocation(d_sec_ex);
        free_device_allocation(d_gradient_snapshot);
        free_device_allocation(d_gradient_voxels);
        free_device_allocation(d_gradient_values);
        free_device_allocation(d_motility_inputs);
        free_device_allocation(d_motility_outputs);
        free_device_allocation(d_motility_weights);
        free_device_allocation(d_motion_rows);
    }

    gpu_telemetry telemetry;
    struct { unsigned int nx, ny, nz, ns, nv; } p{};

    // Authoritative density buffer on device, SoA: d_soa[s*nv + v].
    double* d_soa = nullptr;
    // Scratch buffer of equal size, used as the destination of transposes.
    double* d_tmp = nullptr;

    // Coefficient arrays on device (flattened [coord*ns + s]).
    double* d_c1 = nullptr;
    double* d_denom_x = nullptr; double* d_cx = nullptr;
    double* d_denom_y = nullptr; double* d_cy = nullptr;
    double* d_denom_z = nullptr; double* d_cz = nullptr;

    unsigned int* d_diff_subs = nullptr;   unsigned int nd = 0;
    unsigned int* d_nodiff_subs = nullptr; unsigned int nn = 0;
    double*       d_nodiff_decay = nullptr;

    char* d_dirichlet = nullptr; // length nv, or null if none

    // Secretion batch scratch (grown on demand; capacity in cells).
    std::uint64_t* d_sec_keys = nullptr;
    double* d_sec_t1 = nullptr;
    double* d_sec_t2 = nullptr;
    double* d_sec_ex = nullptr;
    unsigned int sec_capacity = 0;
    bool secretion_uploaded = false;
    secretion_layout sec_layout;
    device_buffer<std::uint64_t> sec_replacement;
    device_buffer<unsigned int> sec_mask, sec_changed_voxels;
    bool sec_mask_initialized = false;

    double* d_gradient_snapshot = nullptr;
    unsigned int* d_gradient_voxels = nullptr;
    double* d_gradient_values = nullptr;
    std::size_t gradient_capacity = 0;
    gpu_motility_input* d_motility_inputs = nullptr;
    gpu_motility_output* d_motility_outputs = nullptr;
    double* d_motility_weights = nullptr;
    std::size_t motility_capacity = 0;
    std::size_t motility_weight_capacity = 0;
    gpu_motion_row* d_motion_rows = nullptr;
    std::size_t motion_capacity = 0;
    device_buffer<gpu_pair_cell> pair_cells;
    device_buffer<gpu_cell_location> cell_locations;
    const gpu_pair_batch* pair_motion_owner = nullptr;
    std::size_t pair_motion_epoch = 0;
    device_buffer<gpu_pair_voxel_center> pair_centers;
    device_buffer<double> pair_voxel_reach;
    device_buffer<unsigned int> pair_voxel_offsets, pair_voxel_cells, pair_neighbor_offsets, pair_neighbors;
    std::shared_ptr<const gpu_pair_topology> pair_topology;
    std::shared_ptr<const gpu_pair_membership> pair_membership;
    device_buffer<double> pair_affinities;
    device_buffer<unsigned int> pair_affinity_overrides;
    device_buffer<gpu_pair_result> pair_results;
    device_buffer<gpu_pair_motion_input> pair_motion_inputs;
    device_buffer<double> spring_elasticity;
    device_buffer<unsigned int> spring_offsets, spring_targets;
    device_buffer<gpu_spring_velocity> spring_velocities;
    device_buffer<gpu_attachment_rates> attachment_rates;
    device_buffer<unsigned char> attachment_proposals, detachment_proposals;
    device_buffer<unsigned int> pair_contact_offsets, pair_contacts;
    device_buffer<unsigned char> pair_contact_scan_scratch;
    device_buffer<gpu_rule_signal> rule_signals;
    device_buffer<gpu_rule> rules;
    device_buffer<gpu_rule_job> rule_jobs;
    device_buffer<double> rule_values;
    device_buffer<gpu_phenotype_input> phenotype_inputs;
    device_buffer<gpu_phenotype_output> phenotype_results;
    device_buffer<gpu_lifecycle_cell> lifecycle_cells;
    device_buffer<gpu_cycle_link> lifecycle_links;
    device_buffer<gpu_death_choice> lifecycle_deaths;
    device_buffer<gpu_lifecycle_result> lifecycle_results;
    device_buffer<gpu_transformation_cell> transformation_cells;
    device_buffer<double> transformation_rates;
    device_buffer<int> transformation_targets;
    device_buffer<gpu_division_input> division_inputs;
    device_buffer<gpu_division_output> division_results;
    device_buffer<gpu_interaction_cell> interaction_cells;
    device_buffer<gpu_interaction_rates> interaction_rates;
    device_buffer<gpu_interaction_result> interaction_results;
    device_buffer<unsigned long long> interaction_claims;
};

static double* dev_alloc_copy( const std::vector<double>& v )
{
    if( v.empty() ) return nullptr;
    double* d = nullptr;
    replace_device_allocation(d, v.size());
    try
    {
        CUDA_CHECK( cudaMemcpy( d, v.data(), v.size()*sizeof(double), cudaMemcpyHostToDevice ) );
    }
    catch (...)
    {
        cudaFree(d);
        throw;
    }
    return d;
}
static unsigned int* dev_alloc_copy_u( const std::vector<unsigned int>& v )
{
    if( v.empty() ) return nullptr;
    unsigned int* d = nullptr;
    replace_device_allocation(d, v.size());
    try
    {
        CUDA_CHECK( cudaMemcpy( d, v.data(), v.size()*sizeof(unsigned int), cudaMemcpyHostToDevice ) );
    }
    catch (...)
    {
        cudaFree(d);
        throw;
    }
    return d;
}

gpu_field* gpu_field_alloc( const gpu_solver_params& params )
{
    auto g = std::make_unique<gpu_field>();
    g->p = {params.nx, params.ny, params.nz, params.ns, params.nv};
    if (params.ns && static_cast<std::size_t>(params.nv) > std::numeric_limits<std::size_t>::max() / params.ns)
        throw std::length_error("CUDA field dimensions overflow size_t");
    const auto elements = static_cast<std::size_t>(params.nv) * params.ns;
    if (elements > std::numeric_limits<std::size_t>::max() / sizeof(double))
        throw std::length_error("CUDA field byte size overflows size_t");
    replace_device_allocation(g->d_soa, elements);
    if (!params.diff_subs.empty())
        replace_device_allocation(g->d_tmp, elements);

    g->d_c1      = dev_alloc_copy( params.c1 );
    g->d_denom_x = dev_alloc_copy( params.denom_x ); g->d_cx = dev_alloc_copy( params.cx );
    g->d_denom_y = dev_alloc_copy( params.denom_y ); g->d_cy = dev_alloc_copy( params.cy );
    g->d_denom_z = dev_alloc_copy( params.denom_z ); g->d_cz = dev_alloc_copy( params.cz );

    g->d_diff_subs   = dev_alloc_copy_u( params.diff_subs );   g->nd = params.diff_subs.size();
    g->d_nodiff_subs = dev_alloc_copy_u( params.nodiff_subs ); g->nn = params.nodiff_subs.size();
    g->d_nodiff_decay = dev_alloc_copy( params.nodiff_decay );
    return g.release();
}

void gpu_field_free( gpu_field* g )
{
    delete g;
}

static __global__ void fill_field_plane(double* plane, unsigned int voxels, double value)
{
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < voxels)
        plane[index] = value;
}

void gpu_fill_field(gpu_field* g, const std::vector<double>& values)
{
    if (values.size() != g->p.ns)
        throw std::invalid_argument("Initial field needs one value per substrate");
    constexpr unsigned int threads = 256;
    const auto blocks = static_cast<unsigned int>((static_cast<std::size_t>(g->p.nv) + threads - 1) / threads);
    for (unsigned int substrate = 0; substrate < g->p.ns; ++substrate)
        fill_field_plane<<<blocks, threads>>>(g->d_soa + static_cast<std::size_t>(substrate) * g->p.nv,
            g->p.nv, values[substrate]);
    CUDA_CHECK(cudaGetLastError());
}

void gpu_upload( gpu_field* g, const double* host_soa )
{
    const size_t bytes = (size_t)g->p.nv * g->p.ns * sizeof(double);
    CUDA_CHECK( cudaMemcpy( g->d_soa, host_soa, bytes, cudaMemcpyHostToDevice ) );
    g->telemetry.uploads++; g->telemetry.field_bytes += bytes;
}
void gpu_download( gpu_field* g, double* host_soa )
{
    const size_t bytes = (size_t)g->p.nv * g->p.ns * sizeof(double);
    CUDA_CHECK( cudaMemcpy( host_soa, g->d_soa, bytes, cudaMemcpyDeviceToHost ) );
    g->telemetry.downloads++; g->telemetry.field_bytes += bytes;
}

void gpu_download_field_slice(gpu_field* g, unsigned int first, unsigned int count, double* host_soa)
{
    const auto width = static_cast<std::size_t>(count) * sizeof(double);
    for (unsigned int substrate = 0; substrate < g->p.ns; ++substrate)
    {
        const auto* src = g->d_soa + static_cast<std::size_t>(substrate) * g->p.nv + first;
        CUDA_CHECK(cudaMemcpy(host_soa + static_cast<std::size_t>(substrate) * count, src,
                              width, cudaMemcpyDeviceToHost));
    }
    g->telemetry.downloads += first == 0;
    g->telemetry.field_bytes += width * g->p.ns;
}

static __global__ void gather_gradients(const double* field, unsigned int nx, unsigned int ny,
                                        unsigned int nz, unsigned int nv, unsigned int ns,
                                        const unsigned int* voxels, std::size_t count,
                                        gpu_gradient_spacing spacing, double* values)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    sample_gradient(field, nx, ny, nz, nv, voxels[i / ns], i % ns, spacing, values + 3 * i);
}

static __global__ void update_phenotype_rows(const gpu_phenotype_input* inputs, gpu_phenotype_output* results,
                                              std::size_t count, double dt)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        results[i] = update_phenotype_values(inputs[i], dt);
}

void gpu_update_phenotype(gpu_field* g, double dt, const std::vector<gpu_phenotype_input>& inputs,
                          std::vector<gpu_phenotype_output>& results)
{
    const auto count = inputs.size();
    results.resize(count);
    if (count == 0)
        return;
    const auto* rows = g->phenotype_inputs.upload(inputs);
    g->phenotype_results.reserve(count);
    constexpr unsigned int threads = 128;
    update_phenotype_rows<<<(count + threads - 1) / threads, threads>>>(rows, g->phenotype_results.data, count, dt);
    CUDA_CHECK(cudaGetLastError());
    g->phenotype_results.download(results);
    g->telemetry.phenotype_bytes += count * (sizeof(gpu_phenotype_input) + sizeof(gpu_phenotype_output));
}

static __global__ void compute_division_rows(const gpu_division_input* inputs, gpu_division_output* results,
                                              std::size_t count, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        results[i] = compute_division_displacement(inputs[i], seed, step);
}

void gpu_compute_division_displacements(gpu_field* g, unsigned int seed, std::uint64_t step,
                                         const std::vector<gpu_division_input>& inputs,
                                         std::vector<gpu_division_output>& results)
{
    const auto count = inputs.size();
    results.resize(count);
    if (count == 0)
        return;
    const auto* rows = g->division_inputs.upload(inputs);
    g->division_results.reserve(count);
    constexpr unsigned int threads = 128;
    compute_division_rows<<<(count + threads - 1) / threads, threads>>>(
        rows, g->division_results.data, count, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->division_results.download(results);
    g->telemetry.lifecycle_bytes += count * (sizeof(gpu_division_input) + sizeof(gpu_division_output));
}

static __global__ void select_transformation_rows(const gpu_transformation_cell* cells, const double* rates,
                                                   int* targets, std::size_t count, double dt,
                                                   unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        targets[i] = select_transformation(cells[i], rates, dt, seed, step);
}

void gpu_evaluate_transformations(gpu_field* g, double dt, unsigned int seed, std::uint64_t step,
                                  gpu_transformation_batch& batch)
{
    const auto count = batch.cells.size();
    batch.targets.resize(count);
    if (count == 0)
        return;
    const auto* cells = g->transformation_cells.upload(batch.cells);
    const auto* rates = g->transformation_rates.upload(batch.rates);
    g->transformation_targets.reserve(count);
    constexpr unsigned int threads = 128;
    select_transformation_rows<<<(count + threads - 1) / threads, threads>>>(
        cells, rates, g->transformation_targets.data, count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->transformation_targets.download(batch.targets);
    g->telemetry.lifecycle_bytes += count * (sizeof(gpu_transformation_cell) + sizeof(int)) + batch.rates.size() * sizeof(double);
}

static __global__ void evaluate_lifecycle_rows(const gpu_lifecycle_cell* cells, const gpu_cycle_link* links,
                                                const gpu_death_choice* deaths, gpu_lifecycle_result* results,
                                                std::size_t count, double dt, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        results[i] = evaluate_lifecycle(cells[i], links, deaths, dt, seed, step);
}

void gpu_evaluate_lifecycle(gpu_field* g, double dt, unsigned int seed, std::uint64_t step,
                            gpu_lifecycle_batch& batch)
{
    const auto count = batch.cells.size();
    batch.results.resize(count);
    if (count == 0)
        return;
    const auto* cells = g->lifecycle_cells.upload(batch.cells);
    const auto* links = g->lifecycle_links.upload(batch.links);
    const auto* deaths = g->lifecycle_deaths.upload(batch.deaths);
    g->lifecycle_results.reserve(count);
    constexpr unsigned int threads = 128;
    evaluate_lifecycle_rows<<<(count + threads - 1) / threads, threads>>>(
        cells, links, deaths, g->lifecycle_results.data, count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->lifecycle_results.download(batch.results);
    g->telemetry.lifecycle_bytes += count * (sizeof(gpu_lifecycle_cell) + sizeof(gpu_lifecycle_result)) +
        batch.links.size() * sizeof(gpu_cycle_link) + batch.deaths.size() * sizeof(gpu_death_choice);
}

static __global__ void evaluate_rule_jobs(const double* density, unsigned int voxels,
                                           const gpu_rule_signal* signals, const gpu_rule* rules,
                                           const gpu_rule_job* jobs, double* values, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] = evaluate_density_rule(density, voxels, signals, rules[jobs[i].rule], jobs[i]);
}

void gpu_evaluate_rules(gpu_field* g, gpu_rule_batch& batch)
{
    const auto count = batch.jobs.size();
    batch.values.resize(count);
    if (count == 0)
        return;
    const auto* signals = g->rule_signals.upload(batch.signals);
    const auto* rules = g->rules.upload(batch.rules);
    const auto* jobs = g->rule_jobs.upload(batch.jobs);
    g->rule_values.reserve(count);
    constexpr unsigned int threads = 128;
    evaluate_rule_jobs<<<(count + threads - 1) / threads, threads>>>(
        g->d_soa, g->p.nv, signals, rules, jobs, g->rule_values.data, count);
    CUDA_CHECK(cudaGetLastError());
    g->rule_values.download(batch.values);
    g->telemetry.rule_evaluations += count;
    g->telemetry.rule_bytes += batch.signals.size() * sizeof(gpu_rule_signal) + batch.rules.size() * sizeof(gpu_rule) +
                    count * (sizeof(gpu_rule_job) + sizeof(double));
}

static __global__ void evaluate_pair_forces(pair_view view, gpu_pair_result* results, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        visit_pairs<false>(view, i, results[i], nullptr);
}

template<bool implicit_bins = false, class Cell, class Position, class Reach>
static __global__ void write_pair_contacts(pair_geometry<Cell, Position, Reach> view, std::size_t count,
                                           const unsigned int* offsets, unsigned int* contacts)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto row = std::is_same_v<Position, spatial_xyz> ? view.voxel_cells[i] : i;
    if (offsets[row] != offsets[row + 1])
    {
        gpu_pair_result result{};
        visit_pairs<true, implicit_bins>(view, i, result, contacts + offsets[row]);
    }
}

struct pair_contact_count
{
    __host__ __device__ unsigned int operator()(const gpu_pair_result& row) const { return row.contacts; }
};

static const unsigned int* build_device_contact_offsets(gpu_field* g, std::size_t count)
{
    g->pair_contact_offsets.reserve(count + 1);
    auto* offsets = g->pair_contact_offsets.data;
    const auto counts = thrust::make_transform_iterator(g->pair_results.data, pair_contact_count{});
    std::size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, bytes, counts, offsets + 1, count));
    g->pair_contact_scan_scratch.reserve(bytes);
    CUDA_CHECK(cudaMemsetAsync(offsets, 0, sizeof(*offsets)));
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(g->pair_contact_scan_scratch.data, bytes, counts, offsets + 1, count));
    return offsets;
}

static const gpu_cell_location* sync_cell_locations(gpu_field* g, const gpu_pair_batch& batch)
{
    const auto count = batch.positions.size();
    const bool can_reuse = g->pair_motion_owner == &batch && g->pair_motion_epoch == batch.motion_epoch &&
                           g->cell_locations.capacity >= count;
    g->pair_motion_owner = nullptr;
    if (can_reuse)
    {
        // Only rows actually applied by the host are guaranteed to match the
        // previous device prediction. Births, deaths, and interactions may edit them.
        const auto matches = [&](std::size_t row) {
            if (row >= batch.motion_outputs.size())
                return false;
            const auto& previous = batch.motion_outputs[row];
            const auto& current = batch.positions[row];
            return previous.mechanics_voxel == current.mechanics_voxel &&
                previous.diffusion_voxel == current.diffusion_voxel &&
                std::memcmp(previous.position, current.position, sizeof(current.position)) == 0;
        };
        std::array<std::pair<std::size_t, std::size_t>, 16> ranges{};
        std::size_t range_count = 0;
        std::size_t slot = 0;
        while (slot < count)
        {
            if (matches(slot))
            {
                ++slot;
                continue;
            }
            if (range_count == ranges.size())
                break;
            const auto first = slot++;
            while (slot < count && !matches(slot))
                ++slot;
            ranges[range_count++] = {first, slot};
        }
        if (slot == count)
        {
            for (std::size_t i = 0; i < range_count; ++i)
            {
                const auto first = ranges[i].first;
                const auto bytes = (ranges[i].second - first) * sizeof(gpu_cell_location);
                CUDA_CHECK(cudaMemcpy(g->cell_locations.data + first, batch.positions.data() + first,
                                      bytes, cudaMemcpyHostToDevice));
                g->telemetry.pair_bytes += bytes;
            }
            return g->cell_locations.data;
        }
    }
    g->telemetry.pair_bytes += count * sizeof(gpu_cell_location);
    return g->cell_locations.upload(batch.positions);
}

void gpu_compute_pair_forces(gpu_field* g, gpu_pair_batch& batch)
{
    batch.velocity_includes_motility = false;
    const auto count = batch.cells.size();
    batch.results.resize(count);
    if (count == 0)
    {
        g->pair_motion_owner = nullptr;
        prepare_contact_offsets(batch);
        return;
    }
    if (g->pair_topology != batch.topology)
    {
        g->pair_neighbor_offsets.upload(batch.topology->offsets);
        g->pair_neighbors.upload(batch.topology->voxels);
        g->pair_centers.upload(batch.topology->centers);
        g->telemetry.pair_bytes += (batch.topology->offsets.size() + batch.topology->voxels.size()) * sizeof(unsigned int) +
                        batch.topology->centers.size() * sizeof(gpu_pair_voxel_center);
        g->pair_topology = batch.topology;
    }
    if (g->pair_membership != batch.membership)
    {
        g->pair_voxel_offsets.upload(batch.membership->offsets);
        g->pair_voxel_cells.upload(batch.membership->cells);
        g->telemetry.pair_bytes += (batch.membership->offsets.size() + batch.membership->cells.size()) * sizeof(unsigned int);
        g->pair_membership = batch.membership;
    }
    const pair_view view{
        batch.domain, g->pair_cells.upload(batch.cells), sync_cell_locations(g, batch), g->pair_centers.data,
        g->pair_voxel_reach.upload(batch.voxel_reach),
        g->pair_voxel_offsets.data, g->pair_voxel_cells.data,
        g->pair_neighbor_offsets.data, g->pair_neighbors.data,
        g->pair_affinities.upload(batch.affinities),
        batch.affinity_overrides.empty() ? nullptr : g->pair_affinity_overrides.upload(batch.affinity_overrides),
        batch.types
    };
    g->pair_results.reserve(count);
    constexpr unsigned int threads = 128;
    const auto blocks = (count + threads - 1) / threads;
    evaluate_pair_forces<<<blocks, threads>>>(view, g->pair_results.data, count);
    CUDA_CHECK(cudaGetLastError());
    g->pair_results.download(batch.results);
    prepare_contact_offsets(batch);
    if (!batch.contact_cells.empty())
    {
        const auto* offsets = build_device_contact_offsets(g, count);
        g->pair_contacts.reserve(batch.contact_cells.size());
        write_pair_contacts<<<blocks, threads>>>(view, count, offsets, g->pair_contacts.data);
        CUDA_CHECK(cudaGetLastError());
        g->pair_contacts.download(batch.contact_cells);
    }
    g->telemetry.pair_forces += count;
    g->telemetry.pair_bytes += count * (sizeof(gpu_pair_cell) + sizeof(gpu_pair_result)) +
                    (batch.voxel_reach.size() + batch.affinities.size()) * sizeof(double) +
                    batch.affinity_overrides.size() * sizeof(unsigned int);
    g->telemetry.pair_bytes += batch.contact_cells.size() * sizeof(unsigned int);
}

static __global__ void propose_interaction_rows(const gpu_interaction_cell* cells, const gpu_interaction_rates* rates,
                                                 unsigned int types, const unsigned int* offsets, const unsigned int* contacts,
                                                 gpu_interaction_result* results, unsigned long long* claims, std::size_t count,
                                                 double dt, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto result = propose_interactions(i, cells, rates, types, offsets, contacts, dt, seed, step);
    results[i] = result;
    if (result.ingest != gpu_no_contact)
        atomicMin(claims + result.ingest, claim_key(cells[i].id, false));
    if (result.fuse != gpu_no_contact)
        atomicMin(claims + result.fuse, claim_key(cells[i].id, true));
}

static __global__ void resolve_interaction_rows(const gpu_interaction_cell* cells, const unsigned long long* claims,
                                                 gpu_interaction_result* results, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        filter_interaction_claims(results[i], cells[i].id, claims);
}

void gpu_resolve_interactions(gpu_field* g, const gpu_pair_batch& pairs, gpu_interaction_batch& batch,
                              double dt, unsigned int seed, std::uint64_t step)
{
    const auto count = batch.cells.size();
    batch.results.resize(count);
    if (count == 0)
        return;
    const auto* cells = g->interaction_cells.upload(batch.cells);
    const auto* rates = g->interaction_rates.upload(batch.rates);
    // Continuing attacks can still run when the contact graph is empty.
    const auto* offsets = pairs.contact_cells.empty() ? nullptr : g->pair_contact_offsets.data;
    g->interaction_results.reserve(count);
    g->interaction_claims.reserve(count);
    CUDA_CHECK(cudaMemsetAsync(g->interaction_claims.data, 0xff, count * sizeof(unsigned long long)));
    constexpr unsigned int threads = 128;
    const auto blocks = (count + threads - 1) / threads;
    propose_interaction_rows<<<blocks, threads>>>(cells, rates, batch.types, offsets, g->pair_contacts.data,
        g->interaction_results.data, g->interaction_claims.data, count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    resolve_interaction_rows<<<blocks, threads>>>(cells, g->interaction_claims.data, g->interaction_results.data, count);
    CUDA_CHECK(cudaGetLastError());
    g->interaction_results.download(batch.results);
    g->telemetry.interaction_bytes += count * (sizeof(gpu_interaction_cell) + sizeof(gpu_interaction_result)) +
        batch.rates.size() * sizeof(gpu_interaction_rates);
}

static __global__ void evaluate_attachment_rows(pair_view view, const gpu_attachment_rates* rates,
                                                 const unsigned int* offsets, const unsigned int* contact_offsets,
                                                 const unsigned int* contacts, unsigned char* attach, unsigned char* detach,
                                                 std::size_t count, double dt, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        propose_attachments(view, i, rates, offsets, contact_offsets, contacts, attach, detach, dt, seed, step);
}

void gpu_propose_attachments(gpu_field* g, const gpu_pair_batch& pairs, gpu_attachment_batch& springs,
                             double dt, unsigned int seed, std::uint64_t step)
{
    const auto count = pairs.cells.size();
    springs.attach.resize(pairs.contact_cells.size());
    springs.detach.resize(springs.targets.size());
    if (count == 0 || (springs.attach.empty() && springs.detach.empty()))
        return;
    pair_view view{};
    view.cells = g->pair_cells.data;
    view.affinities = g->pair_affinities.data;
    view.affinity_overrides = pairs.affinity_overrides.empty() ? nullptr : g->pair_affinity_overrides.data;
    view.types = pairs.types;
    const auto* rates = g->attachment_rates.upload(springs.rates);
    const auto* offsets = g->spring_offsets.upload(springs.offsets);
    const auto* contact_offsets = pairs.contact_cells.empty() ? nullptr : g->pair_contact_offsets.data;
    g->attachment_proposals.reserve(springs.attach.size());
    g->detachment_proposals.reserve(springs.detach.size());
    constexpr unsigned int threads = 128;
    evaluate_attachment_rows<<<(count + threads - 1) / threads, threads>>>(
        view, rates, offsets, contact_offsets, g->pair_contacts.data, g->attachment_proposals.data,
        g->detachment_proposals.data, count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->attachment_proposals.download(springs.attach);
    g->detachment_proposals.download(springs.detach);
    g->telemetry.spring_bytes += springs.rates.size() * sizeof(gpu_attachment_rates) +
                    springs.offsets.size() * sizeof(unsigned int) + springs.attach.size() + springs.detach.size();
}

static __global__ void update_pair_springs(pair_view view, gpu_pair_result* pairs, const gpu_pair_motion_input* motion,
                                            const double* elasticity, const unsigned int* offsets,
                                            const unsigned int* targets, gpu_spring_velocity* velocities, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        velocities[i] = apply_pair_springs(view, i, pairs[i], motion[i], elasticity, offsets, targets);
}

void gpu_apply_pair_springs(gpu_field* g, gpu_pair_batch& pairs, gpu_spring_batch& springs)
{
    const auto count = pairs.cells.size();
    if (count == 0 || springs.targets.empty())
        return;
    pair_view view{};
    view.cells = g->pair_cells.data;
    view.positions = g->cell_locations.data;
    view.affinities = g->pair_affinities.data;
    view.affinity_overrides = pairs.affinity_overrides.empty() ? nullptr : g->pair_affinity_overrides.data;
    view.types = pairs.types;
    const auto* motion = g->pair_motion_inputs.upload(pairs.motion_inputs);
    const auto* elasticity = g->spring_elasticity.upload(springs.elasticity);
    const auto* offsets = g->spring_offsets.upload(springs.offsets);
    const auto* targets = g->spring_targets.upload(springs.targets);
    springs.velocities.resize(count);
    g->spring_velocities.reserve(count);
    constexpr unsigned int threads = 128;
    update_pair_springs<<<(count + threads - 1) / threads, threads>>>(
        view, g->pair_results.data, motion, elasticity, offsets, targets, g->spring_velocities.data, count);
    CUDA_CHECK(cudaGetLastError());
    g->spring_velocities.download(springs.velocities);
    for (std::size_t i = 0; i < count; ++i)
        std::copy_n(springs.velocities[i].components, 3, pairs.results[i].velocity);
    pairs.velocity_includes_motility = true;
    g->telemetry.spring_bytes += count * (sizeof(gpu_pair_motion_input) + sizeof(gpu_spring_velocity) + sizeof(double)) +
                    (springs.offsets.size() + springs.targets.size()) * sizeof(unsigned int);
}

static __global__ void integrate_pair_motion_rows(gpu_motion_step step, const gpu_pair_cell* cells,
                                                   gpu_cell_location* locations, const gpu_pair_result* pairs,
                                                   const gpu_pair_motion_input* inputs, std::size_t count,
                                                   bool velocity_includes_motility)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        locations[i] = integrate_pair_motion(step, cells[i], locations[i], pairs[i], inputs[i], velocity_includes_motility);
}

void gpu_integrate_pair_motion(gpu_field* g, const gpu_motion_step& step, gpu_pair_batch& batch)
{
    const auto count = batch.motion_inputs.size();
    batch.motion_outputs.resize(count);
    if (count == 0)
        return;
    const auto* inputs = batch.velocity_includes_motility ? g->pair_motion_inputs.data
        : g->pair_motion_inputs.upload(batch.motion_inputs);
    constexpr unsigned int threads = 128;
    integrate_pair_motion_rows<<<(count + threads - 1) / threads, threads>>>(
        step, g->pair_cells.data, g->cell_locations.data, g->pair_results.data, inputs, count, batch.velocity_includes_motility);
    CUDA_CHECK(cudaGetLastError());
    g->cell_locations.download(batch.motion_outputs);
    g->pair_motion_owner = &batch;
    batch.motion_epoch = ++g->pair_motion_epoch;
    const auto bytes = count * (sizeof(gpu_cell_location) +
        (batch.velocity_includes_motility ? 0 : sizeof(gpu_pair_motion_input)));
    g->telemetry.shared_motion_updates += count;
    g->telemetry.shared_motion_bytes += bytes;
    g->telemetry.motion_updates += count;
    g->telemetry.motion_bytes += bytes;
}

static __global__ void integrate_cell_motion(gpu_motion_step step, gpu_motion_row* rows, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        integrate_motion(step, rows[i]);
}

void gpu_integrate_motion(gpu_field* g, const gpu_motion_step& step, std::vector<gpu_motion_row>& rows)
{
    if (rows.empty())
        return;
    if (rows.size() > g->motion_capacity)
    {
        const auto capacity = rows.size() + rows.size() / 2;
        g->motion_capacity = 0;
        replace_device_allocation(g->d_motion_rows, capacity);
        g->motion_capacity = capacity;
    }
    const auto bytes = rows.size() * sizeof(gpu_motion_row);
    CUDA_CHECK(cudaMemcpy(g->d_motion_rows, rows.data(), bytes, cudaMemcpyHostToDevice));
    constexpr unsigned int threads = 128;
    integrate_cell_motion<<<(rows.size() + threads - 1) / threads, threads>>>(step, g->d_motion_rows, rows.size());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(rows.data(), g->d_motion_rows, bytes, cudaMemcpyDeviceToHost));
    g->telemetry.motion_updates += rows.size();
    g->telemetry.motion_bytes += 2 * bytes;
}

static __global__ void update_motility(const double* field, unsigned int nx, unsigned int ny,
                                       unsigned int nz, unsigned int nv, gpu_gradient_spacing spacing,
                                       const gpu_motility_input* inputs, const double* weights,
                                       gpu_motility_output* outputs, std::size_t count, gpu_motility_random random)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        compute_motility(field, nx, ny, nz, nv, spacing, inputs[i], weights, outputs[i], random);
}

void gpu_compute_motility(gpu_field* g, gpu_gradient_spacing spacing,
                          const std::vector<gpu_motility_input>& inputs,
                          const std::vector<double>& weights,
                          std::vector<gpu_motility_output>& results, gpu_motility_random random)
{
    results.resize(inputs.size());
    if (inputs.empty())
        return;
    if (inputs.size() > g->motility_capacity)
    {
        const auto capacity = inputs.size() + inputs.size() / 2;
        g->motility_capacity = 0;
        release_device_allocation(g->d_motility_inputs);
        release_device_allocation(g->d_motility_outputs);
        replace_device_allocation(g->d_motility_inputs, capacity);
        replace_device_allocation(g->d_motility_outputs, capacity);
        g->motility_capacity = capacity;
    }
    if (weights.size() > g->motility_weight_capacity)
    {
        const auto capacity = weights.size() + weights.size() / 2;
        g->motility_weight_capacity = 0;
        replace_device_allocation(g->d_motility_weights, capacity);
        g->motility_weight_capacity = capacity;
    }
    const auto input_bytes = inputs.size() * sizeof(gpu_motility_input);
    const auto weight_bytes = weights.size() * sizeof(double);
    const auto output_bytes = results.size() * sizeof(gpu_motility_output);
    CUDA_CHECK(cudaMemcpy(g->d_motility_inputs, inputs.data(), input_bytes, cudaMemcpyHostToDevice));
    if (weight_bytes)
        CUDA_CHECK(cudaMemcpy(g->d_motility_weights, weights.data(), weight_bytes, cudaMemcpyHostToDevice));
    constexpr unsigned int threads = 128;
    update_motility<<<(inputs.size() + threads - 1) / threads, threads>>>(
        g->d_gradient_snapshot, g->p.nx, g->p.ny, g->p.nz, g->p.nv, spacing,
        g->d_motility_inputs, g->d_motility_weights, g->d_motility_outputs, inputs.size(), random);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(results.data(), g->d_motility_outputs, output_bytes, cudaMemcpyDeviceToHost));
    g->telemetry.motility_updates += inputs.size();
    g->telemetry.motility_bytes += input_bytes + weight_bytes + output_bytes;
}

void gpu_capture_gradients(gpu_field* g, gpu_gradient_spacing spacing,
                           const std::vector<unsigned int>& voxels, std::vector<double>& values)
{
    const auto field_bytes = static_cast<std::size_t>(g->p.nv) * g->p.ns * sizeof(double);
    if (!g->d_gradient_snapshot)
        replace_device_allocation(g->d_gradient_snapshot, field_bytes / sizeof(double));
    const auto count = voxels.size() * g->p.ns;
    values.resize(3 * count);
    if (voxels.size() > g->gradient_capacity)
    {
        g->gradient_capacity = 0;
        release_device_allocation(g->d_gradient_voxels);
        release_device_allocation(g->d_gradient_values);
        replace_device_allocation(g->d_gradient_voxels, voxels.size());
        replace_device_allocation(g->d_gradient_values, values.size());
        g->gradient_capacity = voxels.size();
    }
    CUDA_CHECK(cudaMemcpyAsync(g->d_gradient_snapshot, g->d_soa, field_bytes, cudaMemcpyDeviceToDevice));
    if (!count)
        return;
    const auto request_bytes = voxels.size() * sizeof(unsigned int);
    CUDA_CHECK(cudaMemcpy(g->d_gradient_voxels, voxels.data(), request_bytes, cudaMemcpyHostToDevice));
    constexpr unsigned int threads = 128;
    gather_gradients<<<(count + threads - 1) / threads, threads>>>(
        g->d_gradient_snapshot, g->p.nx, g->p.ny, g->p.nz, g->p.nv, g->p.ns,
        g->d_gradient_voxels, count, spacing, g->d_gradient_values);
    CUDA_CHECK(cudaGetLastError());
    const auto result_bytes = values.size() * sizeof(double);
    CUDA_CHECK(cudaMemcpy(values.data(), g->d_gradient_values, result_bytes, cudaMemcpyDeviceToHost));
    g->telemetry.gradient_bytes += request_bytes + result_bytes;
}

void gpu_download_gradient_snapshot(gpu_field* g, double* host_soa)
{
    const auto bytes = static_cast<std::size_t>(g->p.nv) * g->p.ns * sizeof(double);
    CUDA_CHECK(cudaMemcpy(host_soa, g->d_gradient_snapshot, bytes, cudaMemcpyDeviceToHost));
    g->telemetry.gradient_bytes += bytes;
    ++g->telemetry.gradient_snapshot_downloads;
}
void gpu_set_dirichlet( gpu_field* g, const char* host_mask )
{
    if( !host_mask ) { release_device_allocation(g->d_dirichlet); return; }
    if( !g->d_dirichlet ) replace_device_allocation(g->d_dirichlet, g->p.nv);
    CUDA_CHECK( cudaMemcpy( g->d_dirichlet, host_mask, g->p.nv, cudaMemcpyHostToDevice ) );
}

// --- secretion / uptake -----------------------------------------------------

static __global__ void build_motion_secretion_keys(const gpu_cell_location* locations,
                                                    std::uint64_t* keys, std::size_t count)
{
    const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < count)
        keys[row] = gpu_secretion_key(static_cast<unsigned int>(locations[row].diffusion_voxel),
                                      static_cast<unsigned int>(row));
}

// The sorted base stays immutable. Disable its affected voxel groups by marking their heads.
__global__ void k_mask_secretion_voxels(const std::uint64_t* base, std::size_t rows,
                                       const unsigned int* voxels, std::size_t count,
                                       unsigned int* mask)
{
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (thread >= count)
        return;
    const auto voxel = voxels[thread];
    std::size_t lo = 0;
    std::size_t hi = rows;
    while (lo < hi)
    {
        const auto mid = lo + (hi - lo) / 2;
        if ((base[mid] >> 32) < voxel)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < rows && (base[lo] >> 32) == voxel)
        atomicOr(mask + lo / 32, 1u << (lo % 32));
}

// One thread per occupied voxel and substrate. Apply each voxel's cells in
// the same order as the CPU path, including when uptake makes updates noncommutative.
__global__ void k_secretion(double* soa, unsigned int nv, unsigned int ns,
                           const std::uint64_t* base, std::size_t base_rows,
                           const std::uint64_t* replacement, std::size_t replacement_rows,
                           const unsigned int* mask, const double* t1, const double* t2, const double* ex)
{
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto slot = thread / ns;
    if (slot >= base_rows + replacement_rows)
        return;
    const bool from_base = slot < base_rows;
    const auto first = from_base ? slot : slot - base_rows;
    const auto* keys = from_base ? base : replacement;
    const auto rows = from_base ? base_rows : replacement_rows;
    const auto voxel = static_cast<unsigned int>(keys[first] >> 32);
    if (first != 0 && (keys[first - 1] >> 32) == voxel)
        return;
    if (from_base && mask && (mask[first / 32] & (1u << (first % 32))))
        return;
    const auto substrate = thread % ns;
    auto& density = soa[static_cast<std::size_t>(substrate) * nv + voxel];
    double value = density;
    for (auto cell = first; cell < rows && (keys[cell] >> 32) == voxel; ++cell)
    {
        const auto row = static_cast<unsigned int>(keys[cell]);
        const auto index = static_cast<std::size_t>(row) * ns + substrate;
        value = (value + t1[index]) / t2[index] + (ex ? ex[index] : 0.0);
    }
    density = value;
}

static void ensure_sec_capacity( gpu_field* g, unsigned int n, unsigned int ns )
{
    if( n <= g->sec_capacity ) return;
    g->sec_capacity = 0;
    g->secretion_uploaded = false;
    release_device_allocation(g->d_sec_keys);
    release_device_allocation(g->d_sec_t1);
    release_device_allocation(g->d_sec_t2);
    release_device_allocation(g->d_sec_ex);
    replace_device_allocation(g->d_sec_keys, n);
    const auto elements = static_cast<std::size_t>(n) * ns;
    replace_device_allocation(g->d_sec_t1, elements);
    replace_device_allocation(g->d_sec_t2, elements);
    g->sec_capacity = n;
}

static void upload_secretion_rows(gpu_field* g, const gpu_secretion_batch& batch,
                                  std::size_t first, std::size_t last, bool copy_export)
{
    const auto offset = first * g->p.ns;
    const auto bytes = (last - first) * g->p.ns * sizeof(double);
    CUDA_CHECK(cudaMemcpy(g->d_sec_t1 + offset, batch.temp1.data() + offset, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->d_sec_t2 + offset, batch.temp2.data() + offset, bytes, cudaMemcpyHostToDevice));
    g->telemetry.secretion_bytes += 2 * bytes;
    if (copy_export)
    {
        CUDA_CHECK(cudaMemcpy(g->d_sec_ex + offset, batch.temp_export2.data() + offset, bytes, cudaMemcpyHostToDevice));
        g->telemetry.secretion_bytes += bytes;
    }
}

void gpu_apply_secretion(gpu_field* g, const gpu_secretion_batch& batch, bool layout_changed,
                         const gpu_pair_batch* motion)
{
    if (!batch.has_export && g->d_sec_ex)
    {
        release_device_allocation(g->d_sec_ex);
    }
    if (batch.keys.empty())
    {
        g->secretion_uploaded = false;
        return;
    }
    const auto ns = g->p.ns;
    const auto rows = static_cast<unsigned int>(batch.keys.size());
    ensure_sec_capacity(g, rows, ns);
    const bool new_export_column = batch.has_export && !g->d_sec_ex;
    if (new_export_column)
    {
        replace_device_allocation(g->d_sec_ex, static_cast<std::size_t>(g->sec_capacity) * ns);
        const auto bytes = batch.temp_export2.size() * sizeof(double);
        CUDA_CHECK(cudaMemcpy(g->d_sec_ex, batch.temp_export2.data(), bytes, cudaMemcpyHostToDevice));
        g->telemetry.secretion_bytes += bytes;
    }
    const bool copy_export_rows = batch.has_export && !new_export_column;
    auto& layout = g->sec_layout;
    const auto update = prepare_secretion_layout(layout, batch, layout_changed, !g->secretion_uploaded, g->telemetry);
    constexpr unsigned int block = 128;
    if (update == secretion_layout_update::rebuild)
    {
        if (motion_keys_match(g->pair_motion_owner, g->pair_motion_epoch, motion, batch.keys))
        {
            build_motion_secretion_keys<<<(batch.keys.size() + block - 1) / block, block>>>(
                g->cell_locations.data, g->d_sec_keys, batch.keys.size());
            CUDA_CHECK(cudaGetLastError());
            ++g->telemetry.secretion_motion_rebuilds;
        }
        else
        {
            const auto key_bytes = batch.keys.size() * sizeof(std::uint64_t);
            CUDA_CHECK(cudaMemcpy(g->d_sec_keys, batch.keys.data(), key_bytes, cudaMemcpyHostToDevice));
            g->telemetry.secretion_bytes += key_bytes;
        }
        const auto begin = thrust::device_pointer_cast(g->d_sec_keys);
        thrust::sort(begin, begin + rows);
        g->sec_mask_initialized = false;
    }
    else if (update == secretion_layout_update::patch)
    {
        if (!g->sec_mask_initialized)
        {
            const auto words = (layout.base_rows + 31) / 32;
            g->sec_mask.reserve(words);
            CUDA_CHECK(cudaMemsetAsync(g->sec_mask.data, 0, words * sizeof(unsigned int)));
            g->sec_mask_initialized = true;
        }
        const auto count = layout.changed_voxels.size();
        const auto* changed = g->sec_changed_voxels.upload(layout.changed_voxels);
        g->sec_replacement.upload(layout.replacement_keys);
        k_mask_secretion_voxels<<<(count + block - 1) / block, block>>>(g->d_sec_keys,
            layout.base_rows, changed, count, g->sec_mask.data);
        CUDA_CHECK(cudaGetLastError());
        g->telemetry.secretion_bytes += count * sizeof(unsigned int) +
                             layout.replacement_keys.size() * sizeof(std::uint64_t);
    }

    // Cap synchronous copy calls when changed rows are heavily fragmented.
    std::array<std::pair<std::size_t, std::size_t>, 16> ranges{};
    std::size_t range_count = 0;
    bool full_upload = !g->secretion_uploaded;
    if (!full_upload)
    {
        auto pos = batch.updated_rows.begin();
        const auto end = batch.updated_rows.end();
        while ((pos = std::find(pos, end, 1)) != end)
        {
            if (range_count == ranges.size())
            {
                full_upload = true;
                break;
            }
            const auto first = pos;
            pos = std::find(pos, end, 0);
            ranges[range_count++] = {
                static_cast<std::size_t>(first - batch.updated_rows.begin()),
                static_cast<std::size_t>(pos - batch.updated_rows.begin())
            };
        }
    }
    if (full_upload)
        upload_secretion_rows(g, batch, 0, rows, copy_export_rows);
    else
        for (std::size_t i = 0; i < range_count; ++i)
            upload_secretion_rows(g, batch, ranges[i].first, ranges[i].second, copy_export_rows);
    g->secretion_uploaded = true;
    const auto replacement_rows = layout.replacement_keys.size();
    const auto work = (layout.base_rows + replacement_rows) * ns;
    k_secretion<<<(work + block - 1) / block, block>>>(g->d_soa, g->p.nv, ns,
        g->d_sec_keys, layout.base_rows, g->sec_replacement.data, replacement_rows,
        g->sec_mask_initialized ? g->sec_mask.data : nullptr, g->d_sec_t1, g->d_sec_t2, g->d_sec_ex);
    CUDA_CHECK(cudaGetLastError());
}

// --- kernels ----------------------------------------------------------------

// Scalar decay for non-diffusing substrates: one thread per (voxel).
__global__ void k_decay( double* soa, unsigned int nv,
                         const unsigned int* nodiff, unsigned int nn,
                         const double* decay )
{
    unsigned int v = blockIdx.x*blockDim.x + threadIdx.x;
    if( v >= nv ) return;
    for( unsigned int si=0; si<nn; ++si )
        soa[ nodiff[si]*nv + v ] *= decay[si];
}

// Generic 1D Thomas sweep along the fastest (contiguous) axis of a layout where
// each "line" of length `n` is contiguous. One thread handles one (line,substrate)
// pair. `lines` = number of independent solves per substrate. Buffer layout is
// soa[s*nv + line*n + t], so a thread walks t=0..n-1 with stride 1.
// denom/c are flattened [t*ns + s].
__global__ void k_thomas_axis( double* soa, unsigned int nv, unsigned int ns,
                               unsigned int n, unsigned int lines,
                               const double* denom, const double* c,
                               const double* c1,
                               const unsigned int* diff, unsigned int nd )
{
    unsigned int tid = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned int total = lines * nd;
    if( tid >= total ) return;
    unsigned int line = tid / nd;
    unsigned int s    = diff[ tid % nd ];
    double* col = soa + (size_t)s*nv + (size_t)line*n;
    const double cs = c1[s];

    // forward elimination
    col[0] /= denom[ 0*ns + s ];
    for( unsigned int t=1; t<n; ++t )
        col[t] = ( col[t] + cs*col[t-1] ) / denom[ t*ns + s ];
    // back substitution
    for( int t=(int)n-2; t>=0; --t )
        col[t] -= c[ t*ns + s ] * col[(size_t)t+1];
}

// General axis-permuting transpose. The source buffer is stored so that the
// three logical axes (x,y,z) appear in slot order (slot0 = contiguous/fastest,
// then slot1, then slot2). `e0,e1,e2` are the EXTENTS of slots 0,1,2 and
// `ax0,ax1,ax2` say which logical axis (0=x,1=y,2=z) each slot is. The
// destination is always written in a layout chosen by the *destination* slot
// order given via the same (ax/e) describing dst — but to keep call sites
// unambiguous we always write CANONICAL output here: dst is laid out with
// dst-slot0..2 extents (de0,de1,de2) for logical axes (dax0,dax1,dax2).
// One thread per source voxel; gathers all substrates.
__global__ void k_permute( const double* src, double* dst,
                           unsigned int nv, unsigned int ns,
                           unsigned int e0, unsigned int e1, unsigned int e2,
                           int ax0, int ax1, int ax2,
                           unsigned int de0, unsigned int de1, unsigned int de2,
                           int dax0, int dax1, int dax2 )
{
    unsigned int v = blockIdx.x*blockDim.x + threadIdx.x;
    if( v >= nv ) return;
    // decode source slot indices
    unsigned int i0 = v % e0;
    unsigned int i1 = (v / e0) % e1;
    unsigned int i2 = v / ((size_t)e0*e1);
    // map to logical (x,y,z)
    unsigned int lx=0, ly=0, lz=0;
    unsigned int si[3] = { i0, i1, i2 };
    int          sa[3] = { ax0, ax1, ax2 };
    for( int k=0;k<3;++k ){ if(sa[k]==0) lx=si[k]; else if(sa[k]==1) ly=si[k]; else lz=si[k]; }
    // encode into destination slot order
    unsigned int dl[3]; // logical index per dst slot
    int          da[3] = { dax0, dax1, dax2 };
    for( int k=0;k<3;++k ){ dl[k] = (da[k]==0)?lx : (da[k]==1)?ly : lz; }
    unsigned int out = dl[0] + de0*( dl[1] + (size_t)de1*dl[2] );
    (void)de2;
    for( unsigned int s=0; s<ns; ++s )
        dst[ (size_t)s*nv + out ] = src[ (size_t)s*nv + v ];
}

__global__ void k_apply_dirichlet( double* /*soa*/, const char* /*mask*/, unsigned int /*nv*/ )
{
    // Dirichlet values are re-imposed on host between solves in this PoC; the
    // device hook is present for the GPU-resident extension. Intentionally a
    // no-op placeholder so the call site is stable.
}

static inline unsigned int grid_for( unsigned int total, unsigned int block )
{ return (total + block - 1) / block; }

static void enqueue_3D_LOD(gpu_field* g)
{
    const unsigned int nx=g->p.nx, ny=g->p.ny, nz=g->p.nz, ns=g->p.ns, nv=g->p.nv;
    const unsigned int B = 128;

    // 1) scalar decay for non-diffusing substrates
    if( g->nn > 0 )
        k_decay<<< grid_for(nv,B), B >>>( g->d_soa, nv, g->d_nodiff_subs, g->nn, g->d_nodiff_decay );

    if( g->nd > 0 )
    {
        // Layout notation: slots are (contiguous, mid, slow); each tagged with its
        // logical axis 0=x,1=y,2=z. Natural L0 = slots(x,y,z) extents(nx,ny,nz).

        // --- x-sweep in L0: x contiguous. lines = ny*nz, length nx ---
        k_thomas_axis<<< grid_for(ny*nz*g->nd, B), B >>>(
            g->d_soa, nv, ns, nx, ny*nz, g->d_denom_x, g->d_cx, g->d_c1, g->d_diff_subs, g->nd );

        // L0 (x,y,z) -> Ly (y,x,z): make y contiguous
        k_permute<<< grid_for(nv,B), B >>>( g->d_soa, g->d_tmp, nv, ns,
            nx,ny,nz, 0,1,2,   ny,nx,nz, 1,0,2 );
        // --- y-sweep on d_tmp: y contiguous. lines = nx*nz, length ny ---
        k_thomas_axis<<< grid_for(nx*nz*g->nd, B), B >>>(
            g->d_tmp, nv, ns, ny, nx*nz, g->d_denom_y, g->d_cy, g->d_c1, g->d_diff_subs, g->nd );
        // Ly (y,x,z) -> L0 (x,y,z)
        k_permute<<< grid_for(nv,B), B >>>( g->d_tmp, g->d_soa, nv, ns,
            ny,nx,nz, 1,0,2,   nx,ny,nz, 0,1,2 );

        // L0 (x,y,z) -> Lz (z,x,y): make z contiguous
        k_permute<<< grid_for(nv,B), B >>>( g->d_soa, g->d_tmp, nv, ns,
            nx,ny,nz, 0,1,2,   nz,nx,ny, 2,0,1 );
        // --- z-sweep on d_tmp: z contiguous. lines = nx*ny, length nz ---
        k_thomas_axis<<< grid_for(nx*ny*g->nd, B), B >>>(
            g->d_tmp, nv, ns, nz, nx*ny, g->d_denom_z, g->d_cz, g->d_c1, g->d_diff_subs, g->nd );
        // Lz (z,x,y) -> L0 (x,y,z)
        k_permute<<< grid_for(nv,B), B >>>( g->d_tmp, g->d_soa, nv, ns,
            nz,nx,ny, 2,0,1,   nx,ny,nz, 0,1,2 );
    }
    CUDA_CHECK( cudaGetLastError() );
}

void gpu_solve_3D_LOD(gpu_field* g)
{
    enqueue_3D_LOD(g);
    CUDA_CHECK( cudaDeviceSynchronize() );
}

bool gpu_backend_is_cuda() { return true; }

// =============================================================================
//  CPU FALLBACK  (no CUDA toolkit required)
// =============================================================================
#else

#ifdef _OPENMP
#include <omp.h>
#endif

// On the CPU there is no separate device memory: the "device" buffer is host
// memory, and the solve strides through SoA exactly like the production solver
// in BioFVM_solvers.cpp so that results are bit-for-bit identical. No transpose
// is performed (CPU caches make strided access acceptable); the transpose is a
// pure GPU-coalescing optimization and does not change the math.
void gpu_finish_pending_work() {}

struct gpu_field
{
    gpu_telemetry telemetry;
    gpu_solver_params p;
    std::vector<double> soa;   // length nv*ns, SoA [s*nv+v]
    std::vector<char>   dirichlet; // length nv (or empty)
    std::vector<double> gradient_snapshot;
    std::vector<std::uint64_t> secretion_keys;
    secretion_layout sec_layout;
    const gpu_pair_batch* pair_motion_owner = nullptr;
    std::size_t pair_motion_epoch = 0;
};

gpu_field* gpu_field_alloc( const gpu_solver_params& params )
{
    gpu_field* g = new gpu_field();
    g->p = params;
    g->soa.assign( (size_t)params.nv * params.ns, 0.0 );
    return g;
}
void gpu_field_free( gpu_field* g ) { delete g; }

void gpu_fill_field(gpu_field* g, const std::vector<double>& values)
{
    if (values.size() != g->p.ns)
        throw std::invalid_argument("Initial field needs one value per substrate");
    for (unsigned int substrate = 0; substrate < g->p.ns; ++substrate)
        std::fill_n(g->soa.data() + static_cast<std::size_t>(substrate) * g->p.nv, g->p.nv, values[substrate]);
}

void gpu_upload( gpu_field* g, const double* host_soa )
{
    const size_t bytes = g->soa.size()*sizeof(double);
    std::memcpy( g->soa.data(), host_soa, bytes );
    g->telemetry.uploads++; g->telemetry.field_bytes += bytes;
}
void gpu_download( gpu_field* g, double* host_soa )
{
    const size_t bytes = g->soa.size()*sizeof(double);
    std::memcpy( host_soa, g->soa.data(), bytes );
    g->telemetry.downloads++; g->telemetry.field_bytes += bytes;
}
void gpu_download_field_slice(gpu_field* g, unsigned int first, unsigned int count, double* host_soa)
{
    for (unsigned int substrate = 0; substrate < g->p.ns; ++substrate)
        std::copy_n(g->soa.data() + static_cast<std::size_t>(substrate) * g->p.nv + first, count,
                    host_soa + static_cast<std::size_t>(substrate) * count);
    g->telemetry.downloads += first == 0;
    g->telemetry.field_bytes += static_cast<std::size_t>(count) * sizeof(double) * g->p.ns;
}

void gpu_set_dirichlet( gpu_field* g, const char* host_mask )
{
    if( !host_mask ) { g->dirichlet.clear(); return; }
    g->dirichlet.assign( host_mask, host_mask + g->p.nv );
}

void gpu_capture_gradients(gpu_field* g, gpu_gradient_spacing spacing,
                           const std::vector<unsigned int>& voxels, std::vector<double>& values)
{
    g->gradient_snapshot = g->soa;
    const auto ns = g->p.ns;
    values.resize(3 * voxels.size() * ns);
    for (std::size_t i = 0; i < voxels.size(); ++i)
        for (unsigned int s = 0; s < ns; ++s)
            sample_gradient(g->gradient_snapshot.data(), g->p.nx, g->p.ny, g->p.nz,
                            g->p.nv, voxels[i], s, spacing, values.data() + 3 * (i * ns + s));
}

void gpu_download_gradient_snapshot(gpu_field* g, double* host_soa)
{
    std::memcpy(host_soa, g->gradient_snapshot.data(), g->gradient_snapshot.size() * sizeof(double));
}

void gpu_update_phenotype(gpu_field*, double dt, const std::vector<gpu_phenotype_input>& inputs,
                          std::vector<gpu_phenotype_output>& results)
{
    results.resize(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
        results[i] = update_phenotype_values(inputs[i], dt);
}

void gpu_compute_division_displacements(gpu_field*, unsigned int seed, std::uint64_t step,
                                         const std::vector<gpu_division_input>& inputs,
                                         std::vector<gpu_division_output>& results)
{
    results.resize(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
        results[i] = compute_division_displacement(inputs[i], seed, step);
}

void gpu_evaluate_transformations(gpu_field*, double dt, unsigned int seed, std::uint64_t step,
                                  gpu_transformation_batch& batch)
{
    batch.targets.resize(batch.cells.size());
    for (std::size_t i = 0; i < batch.cells.size(); ++i)
        batch.targets[i] = select_transformation(batch.cells[i], batch.rates.data(), dt, seed, step);
}

void gpu_evaluate_lifecycle(gpu_field*, double dt, unsigned int seed, std::uint64_t step,
                            gpu_lifecycle_batch& batch)
{
    batch.results.resize(batch.cells.size());
    for (std::size_t i = 0; i < batch.cells.size(); ++i)
        batch.results[i] = evaluate_lifecycle(batch.cells[i], batch.links.data(), batch.deaths.data(), dt, seed, step);
}

void gpu_evaluate_rules(gpu_field* g, gpu_rule_batch& batch)
{
    batch.values.resize(batch.jobs.size());
    for (std::size_t i = 0; i < batch.jobs.size(); ++i)
    {
        const auto& job = batch.jobs[i];
        batch.values[i] = evaluate_density_rule(g->soa.data(), g->p.nv, batch.signals.data(),
                                                 batch.rules[job.rule], job);
    }
}

void gpu_compute_pair_forces(gpu_field* g, gpu_pair_batch& batch)
{
    g->pair_motion_owner = nullptr;
    batch.velocity_includes_motility = false;
    if (batch.cells.empty())
    {
        batch.results.clear();
        prepare_contact_offsets(batch);
        return;
    }
    const pair_view view{batch.domain, batch.cells.data(), batch.positions.data(),
                         batch.topology->centers.data(), batch.voxel_reach.data(),
                         batch.membership->offsets.data(), batch.membership->cells.data(),
                         batch.topology->offsets.data(), batch.topology->voxels.data(),
                         batch.affinities.data(), batch.affinity_overrides.empty() ? nullptr : batch.affinity_overrides.data(),
                         batch.types};
    batch.results.resize(batch.cells.size());
    for (std::size_t i = 0; i < batch.cells.size(); ++i)
        visit_pairs<false>(view, i, batch.results[i], nullptr);
    prepare_contact_offsets(batch);
    for (std::size_t i = 0; i < batch.cells.size(); ++i)
        if (batch.contact_offsets[i] != batch.contact_offsets[i + 1])
            visit_pairs<true>(view, i, batch.results[i], batch.contact_cells.data() + batch.contact_offsets[i]);
}

void gpu_resolve_interactions(gpu_field*, const gpu_pair_batch& pairs, gpu_interaction_batch& batch,
                              double dt, unsigned int seed, std::uint64_t step)
{
    const auto count = batch.cells.size();
    batch.results.resize(count);
    std::vector<unsigned long long> claims(count, ~0ULL);
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto result = propose_interactions(i, batch.cells.data(), batch.rates.data(), batch.types,
            pairs.contact_cells.empty() ? nullptr : pairs.contact_offsets.data(), pairs.contact_cells.data(), dt, seed, step);
        batch.results[i] = result;
        const auto id = batch.cells[i].id;
        if (result.ingest != gpu_no_contact)
            claims[result.ingest] = std::min(claims[result.ingest], claim_key(id, false));
        if (result.fuse != gpu_no_contact)
            claims[result.fuse] = std::min(claims[result.fuse], claim_key(id, true));
    }
    for (std::size_t i = 0; i < count; ++i)
        filter_interaction_claims(batch.results[i], batch.cells[i].id, claims.data());
}

void gpu_propose_attachments(gpu_field*, const gpu_pair_batch& pairs, gpu_attachment_batch& springs,
                             double dt, unsigned int seed, std::uint64_t step)
{
    springs.attach.resize(pairs.contact_cells.size());
    springs.detach.resize(springs.targets.size());
    pair_view view{};
    view.cells = pairs.cells.data();
    view.affinities = pairs.affinities.data();
    view.affinity_overrides = pairs.affinity_overrides.empty() ? nullptr : pairs.affinity_overrides.data();
    view.types = pairs.types;
    for (std::size_t i = 0; i < pairs.cells.size(); ++i)
        propose_attachments(view, i, springs.rates.data(), springs.offsets.data(),
                            pairs.contact_cells.empty() ? nullptr : pairs.contact_offsets.data(),
                            pairs.contact_cells.data(), springs.attach.data(), springs.detach.data(), dt, seed, step);
}

void gpu_apply_pair_springs(gpu_field*, gpu_pair_batch& pairs, gpu_spring_batch& springs)
{
    if (pairs.cells.empty() || springs.targets.empty())
        return;
    pair_view view{};
    view.cells = pairs.cells.data();
    view.positions = pairs.positions.data();
    view.affinities = pairs.affinities.data();
    view.affinity_overrides = pairs.affinity_overrides.empty() ? nullptr : pairs.affinity_overrides.data();
    view.types = pairs.types;
    springs.velocities.resize(pairs.cells.size());
    for (std::size_t i = 0; i < pairs.cells.size(); ++i)
        springs.velocities[i] = apply_pair_springs(view, i, pairs.results[i], pairs.motion_inputs[i],
                                                   springs.elasticity.data(), springs.offsets.data(), springs.targets.data());
    pairs.velocity_includes_motility = true;
}

void gpu_integrate_pair_motion(gpu_field* g, const gpu_motion_step& step, gpu_pair_batch& batch)
{
    batch.motion_outputs.resize(batch.motion_inputs.size());
    for (std::size_t i = 0; i < batch.motion_inputs.size(); ++i)
        batch.motion_outputs[i] = integrate_pair_motion(step, batch.cells[i], batch.positions[i], batch.results[i],
                                                          batch.motion_inputs[i], batch.velocity_includes_motility);
    g->pair_motion_owner = &batch;
    batch.motion_epoch = ++g->pair_motion_epoch;
}

void gpu_integrate_motion(gpu_field*, const gpu_motion_step& step, std::vector<gpu_motion_row>& rows)
{
    for (auto& row : rows)
        integrate_motion(step, row);
}

void gpu_compute_motility(gpu_field* g, gpu_gradient_spacing spacing,
                          const std::vector<gpu_motility_input>& inputs,
                          const std::vector<double>& weights,
                          std::vector<gpu_motility_output>& results, gpu_motility_random random)
{
    results.resize(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
        compute_motility(g->gradient_snapshot.data(), g->p.nx, g->p.ny, g->p.nz, g->p.nv,
                         spacing, inputs[i], weights.data(), results[i], random);
}

void gpu_apply_secretion(gpu_field* g, const gpu_secretion_batch& batch, bool layout_changed,
                         const gpu_pair_batch* motion)
{
    auto& layout = g->sec_layout;
    if (batch.keys.empty())
    {
        layout.base_rows = 0;
        return;
    }
    if (prepare_secretion_layout(layout, batch, layout_changed, layout.base_rows == 0, g->telemetry) ==
        secretion_layout_update::rebuild)
    {
        if (motion_keys_match(g->pair_motion_owner, g->pair_motion_epoch, motion, batch.keys))
        {
            g->secretion_keys.resize(batch.keys.size());
            for (std::size_t row = 0; row < batch.keys.size(); ++row)
                g->secretion_keys[row] = gpu_secretion_key(static_cast<unsigned int>(motion->motion_outputs[row].diffusion_voxel),
                                                            static_cast<unsigned int>(row));
            ++g->telemetry.secretion_motion_rebuilds;
        }
        else
            g->secretion_keys = batch.keys;
        std::sort(g->secretion_keys.begin(), g->secretion_keys.end());
    }
    const auto ns = g->p.ns;
    const auto nv = g->p.nv;
    const auto apply = [&](std::uint64_t key) {
        const auto voxel = static_cast<unsigned int>(key >> 32);
        const auto row = static_cast<unsigned int>(key);
        for (unsigned int substrate = 0; substrate < ns; ++substrate)
        {
            auto& value = g->soa[static_cast<std::size_t>(substrate) * nv + voxel];
            const auto index = static_cast<std::size_t>(row) * ns + substrate;
            value = (value + batch.temp1[index]) / batch.temp2[index] +
                    (batch.has_export ? batch.temp_export2[index] : 0.0);
        }
    };
    const auto& overridden = layout.overridden_voxels;
    for (const auto key : g->secretion_keys)
        if (!std::binary_search(overridden.begin(), overridden.end(), static_cast<unsigned int>(key >> 32)))
            apply(key);
    for (const auto key : layout.replacement_keys)
        apply(key);
}

void gpu_solve_3D_LOD( gpu_field* g )
{
    const gpu_solver_params& P = g->p;
    const unsigned int nx=P.nx, ny=P.ny, nz=P.nz, ns=P.ns, nv=P.nv;
    const int ijump = 1;
    const int jjump = (int)nx;
    const int kjump = (int)nx*(int)ny;
    double* __restrict__ soa = g->soa.data();

    const double* __restrict__ c1 = P.c1.data();
    const double* __restrict__ dx = P.denom_x.data();
    const double* __restrict__ cxf= P.cx.data();
    const double* __restrict__ dy = P.denom_y.data();
    const double* __restrict__ cyf= P.cy.data();
    const double* __restrict__ dz = P.denom_z.data();
    const double* __restrict__ czf= P.cz.data();
    const unsigned int nd = P.diff_subs.size();
    const unsigned int nn = P.nodiff_subs.size();
    const unsigned int* diff = P.diff_subs.data();

    // scalar decay for non-diffusing substrates
    if( nn > 0 )
    {
        #pragma omp parallel for
        for( unsigned int v=0; v<nv; ++v )
            for( unsigned int si=0; si<nn; ++si )
                soa[ P.nodiff_subs[si]*nv + v ] *= P.nodiff_decay[si];
    }

    if( nd == 0 ) return;

    // x-sweep
    #pragma omp parallel for collapse(2)
    for( unsigned int k=0;k<nz;++k) for( unsigned int j=0;j<ny;++j)
    {
        const int n0 = (int)(0 + j*jjump + k*kjump);
        for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si]; soa[s*nv+n0] /= dx[s]; }
        for( unsigned int i=1;i<nx;++i){ const int n=n0+(int)i*ijump,nm=n-ijump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]+=c1[s]*soa[s*nv+nm]; soa[s*nv+n]/=dx[i*ns+s]; } }
        for( int i=(int)nx-2;i>=0;--i){ const int n=n0+i*ijump,np=n+ijump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]-=cxf[i*ns+s]*soa[s*nv+np]; } }
    }
    // y-sweep
    #pragma omp parallel for collapse(2)
    for( unsigned int k=0;k<nz;++k) for( unsigned int i=0;i<nx;++i)
    {
        const int n0 = (int)(i + 0*jjump + k*kjump);
        for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si]; soa[s*nv+n0] /= dy[s]; }
        for( unsigned int j=1;j<ny;++j){ const int n=n0+(int)j*jjump,nm=n-jjump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]+=c1[s]*soa[s*nv+nm]; soa[s*nv+n]/=dy[j*ns+s]; } }
        for( int j=(int)ny-2;j>=0;--j){ const int n=n0+j*jjump,np=n+jjump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]-=cyf[j*ns+s]*soa[s*nv+np]; } }
    }
    // z-sweep
    #pragma omp parallel for collapse(2)
    for( unsigned int j=0;j<ny;++j) for( unsigned int i=0;i<nx;++i)
    {
        const int n0 = (int)(i + j*jjump + 0*kjump);
        for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si]; soa[s*nv+n0] /= dz[s]; }
        for( unsigned int kk=1;kk<nz;++kk){ const int n=n0+(int)kk*kjump,nm=n-kjump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]+=c1[s]*soa[s*nv+nm]; soa[s*nv+n]/=dz[kk*ns+s]; } }
        for( int kk=(int)nz-2;kk>=0;--kk){ const int n=n0+kk*kjump,np=n+kjump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]-=czf[kk*ns+s]*soa[s*nv+np]; } }
    }
}

bool gpu_backend_is_cuda() { return false; }

#endif // backend select

// The resident timestep shares internal device kernels with this translation unit.
#include "resident_cells.cuh"

// Telemetry belongs to each allocated field, so independent fields keep independent counts.
unsigned long long gpu_gradient_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.gradient_bytes : 0; }
unsigned long long gpu_gradient_snapshot_download_count(const gpu_field* g) { return g ? g->telemetry.gradient_snapshot_downloads : 0; }
unsigned long long gpu_motility_update_count(const gpu_field* g) { return g ? g->telemetry.motility_updates : 0; }
unsigned long long gpu_motility_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.motility_bytes : 0; }
unsigned long long gpu_motion_update_count(const gpu_field* g) { return g ? g->telemetry.motion_updates : 0; }
unsigned long long gpu_motion_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.motion_bytes : 0; }
unsigned long long gpu_shared_motion_update_count(const gpu_field* g) { return g ? g->telemetry.shared_motion_updates : 0; }
unsigned long long gpu_shared_motion_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.shared_motion_bytes : 0; }
unsigned long long gpu_pair_force_count(const gpu_field* g) { return g ? g->telemetry.pair_forces : 0; }
unsigned long long gpu_pair_force_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.pair_bytes : 0; }
unsigned long long gpu_interaction_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.interaction_bytes : 0; }
unsigned long long gpu_spring_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.spring_bytes : 0; }
unsigned long long gpu_phenotype_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.phenotype_bytes : 0; }
unsigned long long gpu_lifecycle_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.lifecycle_bytes : 0; }
unsigned long long gpu_rule_evaluation_count(const gpu_field* g) { return g ? g->telemetry.rule_evaluations : 0; }
unsigned long long gpu_rule_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.rule_bytes : 0; }
unsigned long long gpu_field_upload_count(const gpu_field* g) { return g ? g->telemetry.uploads : 0; }
unsigned long long gpu_field_download_count(const gpu_field* g) { return g ? g->telemetry.downloads : 0; }
unsigned long long gpu_field_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.field_bytes : 0; }
unsigned long long gpu_secretion_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.secretion_bytes : 0; }
unsigned long long gpu_secretion_layout_rebuild_count(const gpu_field* g) { return g ? g->telemetry.secretion_rebuilds : 0; }
unsigned long long gpu_secretion_layout_patch_count(const gpu_field* g) { return g ? g->telemetry.secretion_patches : 0; }
unsigned long long gpu_secretion_motion_rebuild_count(const gpu_field* g) { return g ? g->telemetry.secretion_motion_rebuilds : 0; }
const gpu_telemetry& gpu_field_telemetry(const gpu_field* g)
{
    static const gpu_telemetry empty;
    return g ? g->telemetry : empty;
}

void gpu_reset_transfer_counters(gpu_field* g)
{
    if (g)
        g->telemetry.reset();
}

}; // namespace BioFVM
