#pragma once

#include "gpu/numeric.h"
#include "simulation/mechanics/contact/axial_extent.h"

#include "simulation/population_records.h"
#include "simulation/rule_program.h"
#include "simulation/motion_grid.h"

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace BioFVM
{
struct mechanics_membership_link
{
    cell_slot next, previous;
    int voxel;
};

struct spatial_xyz
{
    coordinate position[3];
};

// In a one-type population a neighbor contributes its radius and position.
// The owning cell checks eligibility before computing forces. Contact
// readback only visits rows with a positive count from that same pass.
struct single_type_radius
{
    real radius;
    static constexpr int type = 0;
};

struct resident_pair_cell
{
    real radius;
    resident_type_index type;
    bool evaluate, domain_wall;
};

struct type_pair_strength
{
    real repulsion, adhesion;
};

// A bit per bin and a prefix per 32 bins map nonempty voxels to consecutive
// ranges, in exactly the order of the original (z, y, x) traversal.
struct occupied_bins
{
    const unsigned int* masks = nullptr;
    const unsigned int* prefixes = nullptr;

    PC_HOST_DEVICE
    static unsigned int popcount(unsigned int bits)
    {
        return gpu::popcount(bits);
    }

    PC_HOST_DEVICE
    unsigned int rank(unsigned int voxel) const
    {
        if (!masks)
            return voxel;
        const auto word = voxel / 32;
        const auto bit = 1u << (voxel % 32);
        return prefixes[word] + popcount(masks[word] & (bit - 1));
    }
};

template<class Cell, class Position = gpu_cell_location, class Reach = real>
struct pair_geometry
{
    gpu_motion_grid domain;
    const Cell* cells;
    const Position* positions;
    const gpu_pair_voxel_center* centers;
    const Reach* voxel_reach;
    const cell_slot *voxel_offsets, *voxel_cells;
    const unsigned int *neighbor_offsets, *neighboring_voxels;
    const real* affinities;
    const unsigned int* affinity_overrides;
    unsigned int types;
    const cell_slot* voxel_heads;
    const mechanics_membership_link* linked_members;
    const Reach* maximum_extent = nullptr;
    const resident_type* mechanical_types = nullptr;
    const type_pair_strength* type_pair_strengths = nullptr;
    occupied_bins occupied{};
    rule_rate_index rule_rates{};
    const real* rule_values = nullptr;
    unsigned int rule_width = 0;
    const real* saved_reach = nullptr;
    const axial_extent* axial = nullptr;
};

PC_HOST_DEVICE
inline bool pair_neighbor_voxel(const gpu_cell_location& position, real reach,
                                const gpu_pair_voxel_center& home, const gpu_pair_voxel_center& other,
                                real other_reach)
{
    real squared = 0.0;
    real delta = 0.0;
    int dimensions = 0;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (home.center[axis] == other.center[axis])
            continue;
        delta = local_real(position.position[axis]) - real(0.5) * (home.center[axis] + other.center[axis]);
        squared += delta * delta;
        ++dimensions;
    }
    const real limit = reach + other_reach;
    return dimensions == 1 ? !(fabs(delta) > limit) : !(squared > limit * limit);
}

struct wall_face_sample
{
    real distance;
    real inward_normal;
};

PC_HOST_DEVICE
static wall_face_sample nearest_wall_on_axis(const gpu_motion_grid& domain, coordinate position, int axis)
{
    const real lower = lower_wall_distance(domain, position, axis);
    const real upper = upper_wall_distance(domain, position, axis);
    if (lower < upper)
        return {lower, real(1)};
    if (upper < lower)
        return {upper, real(-1)};
    return {lower, real(0)};
}

PC_HOST_DEVICE
static void apply_domain_wall(const gpu_motion_grid& domain, const coordinate* position,
                              real radius, gpu_pair_result& result)
{
    constexpr real tolerance = 1e-7;
    constexpr real inverse_sqrt_2 = 0.7071067811865475244;
    constexpr real inverse_sqrt_3 = 0.5773502691896257645;
    const auto x_face = nearest_wall_on_axis(domain, position[0], 0);
    const auto y_face = nearest_wall_on_axis(domain, position[1], 1);
    const auto z_face = is_planar(domain.dimension) ? wall_face_sample{largest_real, real(0)} :
                                                      nearest_wall_on_axis(domain, position[2], 2);
    const real nearest_xy = x_face.distance < y_face.distance ? x_face.distance : y_face.distance;
    const real distance = nearest_xy < z_face.distance ? nearest_xy : z_face.distance;
    if (!(distance < radius))
        return;

    const bool nearest_x = x_face.inward_normal != 0 && x_face.distance < radius &&
                           fabs(x_face.distance - distance) < tolerance;
    const bool nearest_y = y_face.inward_normal != 0 && y_face.distance < radius &&
                           fabs(y_face.distance - distance) < tolerance;
    const bool nearest_z = z_face.inward_normal != 0 && z_face.distance < radius &&
                           fabs(z_face.distance - distance) < tolerance;
    const int normal_axes = nearest_x + nearest_y + nearest_z;
    const real normal_scale = normal_axes == 3 ? inverse_sqrt_3 :
                             normal_axes == 2 ? inverse_sqrt_2 : real(1);
    result.displacement[0] = nearest_x ? x_face.inward_normal * normal_scale : real(0);
    result.displacement[1] = nearest_y ? y_face.inward_normal * normal_scale : real(0);
    result.displacement[2] = nearest_z ? z_face.inward_normal * normal_scale : real(0);
    real force = real(1) - distance / radius;
    force *= force;
    force *= real(100);
    if (!(fabs(force) < real(1e-16)))
        for (int axis = 0; axis < 3; ++axis)
            result.velocity[axis] += force * result.displacement[axis];
}

template<bool dynamic_parameters = true, class Cell, class Position, class Reach>
PC_HOST_DEVICE
static real pair_parameter(const pair_geometry<Cell, Position, Reach>& view, cell_slot row,
                           resident_behavior behavior, unsigned int index, real base)
{
    if (!dynamic_parameters || !view.rule_rates.offsets)
        return base;
    constexpr bool sorted = std::is_same_v<Position, spatial_xyz>;
    const auto slot = sorted ? view.voxel_cells[row] : row;
    return view.rule_rates.resolve(view.cells[row].type, {behavior, index},
        view.rule_values + static_cast<std::size_t>(slot) * view.rule_width, base);
}

template<bool dynamic_parameters = true, class Cell, class Position, class Reach>
PC_HOST_DEVICE
static real pair_affinity(const pair_geometry<Cell, Position, Reach>& view, cell_slot slot, int target_type)
{
    constexpr bool sorted = std::is_same_v<Position, spatial_xyz>;
    const auto override_row = dynamic_parameters && view.affinity_overrides ?
        view.affinity_overrides[sorted ? view.voxel_cells[slot] : slot] : 0;
    const auto row = override_row ? override_row - 1 :
        static_cast<unsigned int>(view.cells[slot].type);
    return pair_parameter<dynamic_parameters>(view, slot, resident_behavior::adhesion_affinity, target_type,
                          view.affinities[static_cast<std::size_t>(row) * view.types + target_type]);
}

struct ignore_pair_contact
{
    PC_HOST_DEVICE
    void operator()(cell_slot, unsigned int) const {}
};

template<bool dynamic_parameters = true, class Cell, class Position, class Reach>
PC_HOST_DEVICE
static real pair_cell_reach(const pair_geometry<Cell, Position, Reach>& view, cell_slot row)
{
    const auto& cell = view.cells[row];
    if constexpr (requires { cell.reach; })
        return cell.reach;
    else
    {
        if (dynamic_parameters && view.saved_reach)
        {
            constexpr bool sorted = std::is_same_v<Position, spatial_xyz>;
            return view.saved_reach[sorted ? view.voxel_cells[row] : row];
        }
        const auto relative = pair_parameter<dynamic_parameters>(view, row, resident_behavior::adhesion_distance, 0,
                                             view.mechanical_types[cell.type].relative_reach);
        return gpu::rounded_product(cell.radius, relative);
    }
}

template<bool write_contacts, bool compact_ranges, bool dynamic_parameters, class Cell, class Position, class Reach, class Contact>
PC_HOST_DEVICE
static void visit_pair_bin(const pair_geometry<Cell, Position, Reach>& view, cell_slot i, unsigned int voxel,
                           gpu_pair_result& result, unsigned int* contacts, Contact& contact, unsigned int& count,
                           unsigned int range_end = 0)
{
    const auto& cell = view.cells[i];
    const auto& position = view.positions[i];
    const bool linked = !compact_ranges && view.linked_members;
    const auto first = linked ? view.voxel_heads[voxel] : view.voxel_offsets[voxel];
    const auto end = linked ? gpu_no_contact : view.voxel_offsets[compact_ranges ? range_end : voxel + 1];
    for (auto cursor = first; cursor != end; )
    {
        // Start fetching the next link while evaluating the current pair.
        const auto j = cursor;
        cursor = linked ? view.linked_members[j].next : j + 1;
        constexpr bool sorted_geometry = std::is_same_v<Position, spatial_xyz>;
        const auto other_index = sorted_geometry || linked ? j : view.voxel_cells[j];
        if (i == other_index)
            continue;
#if PHYSICELL_FP32
        // The longest axis separation is a lower bound on 3D distance.
        // The voxel maximum covers both repulsion and adhesion. Use the
        // same outward margin as the exact pair test. The unsigned tick
        // magnitude fits in 32 bits even when the signed difference does not.
        if (gpu::fast_tick_distance && linked && view.type_pair_strengths && view.voxel_reach)
        {
            unsigned int ticks = 0;
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto delta = gpu::tick_distance(position.position[axis].ticks(),
                    view.positions[other_index].position[axis].ticks());
                if (delta > ticks)
                    ticks = delta;
            }
            const real separation = real(ticks) / fixed_coordinate::scale;
            const real extent = fmax(cell.radius, pair_cell_reach<dynamic_parameters>(view, i));
            const real bound = extent + view.voxel_reach[voxel];
            if (separation * separation > bound * bound * (real(1) + search_margin))
                continue;
        }
#endif
        const auto& other = view.cells[other_index];
        real displacement[3];
        real distance_squared = 0.0;
        for (int axis = 0; axis < 3; ++axis)
        {
            displacement[axis] = coordinate_delta(position.position[axis], view.positions[other_index].position[axis]);
            distance_squared += displacement[axis] * displacement[axis];
            if (!write_contacts)
                result.displacement[axis] = displacement[axis];
        }
        const real reach = pair_cell_reach<dynamic_parameters>(view, i) + pair_cell_reach<dynamic_parameters>(view, other_index);
        const real radius = cell.radius + other.radius;
        real physical_squared = distance_squared;
        if (view.axial)
        {
            const auto a = view.axial[sorted_geometry ? view.voxel_cells[i] : i];
            const auto b = view.axial[sorted_geometry ? view.voxel_cells[other_index] : other_index];
            const auto scaled = a.scaled_separation(b, radius);
            distance_squared += scaled * scaled;
            displacement[2] = a.center - b.center;
            physical_squared += displacement[2] * displacement[2];
            if (!write_contacts) result.displacement[2] = displacement[2];
        }
        const auto& own_strength = [&]() -> const auto& {
            if constexpr (requires { cell.adhesion; cell.repulsion; }) return cell;
            else return view.mechanical_types[cell.type];
        }();
        const auto& other_strength = [&]() -> const auto& {
            if constexpr (requires { other.adhesion; other.repulsion; }) return other;
            else return view.mechanical_types[other.type];
        }();
        const auto* type_pairs = view.type_pair_strengths;
        const real repulsion = type_pairs ? real(0) :
            pair_parameter<dynamic_parameters>(view, i, resident_behavior::repulsion, 0, own_strength.repulsion) *
            pair_parameter<dynamic_parameters>(view, other_index, resident_behavior::repulsion, 0, other_strength.repulsion);
        const real limit = radius > reach ? radius : reach;
        if (distance_squared > limit * limit * (real(1) + search_margin) &&
            repulsion >= 0.0 && repulsion <= largest_real)
            continue;

        real distance = sqrt(distance_squared);
        if (distance < real(0.00001))
            distance = real(0.00001);
        // Physical contact and the longer adhesive interaction range differ.
        if constexpr (requires { contact.touch(other_index); })
            if (distance <= radius)
                contact.touch(other_index);
        const bool adjacent = distance < reach;
        if (write_contacts)
        {
            if (adjacent)
            {
                if (contacts)
                    contacts[count] = static_cast<unsigned int>(sorted_geometry ? view.voxel_cells[other_index] : other_index);
                contact(other_index, count++);
            }
            continue;
        }
        real force = 0.0;
        if (!(distance > radius))
        {
            force = -distance / radius + real(1);
            force *= force;
            result.pressure += force / real(0.027288820670331);
        }
        const auto* strengths = type_pairs ?
            type_pairs + static_cast<std::size_t>(cell.type) * view.types + other.type : nullptr;
        force *= strengths ? strengths->repulsion : sqrt(repulsion);
        if (adjacent)
        {
            real adhesion = -distance / reach + real(1);
            adhesion *= adhesion;
            if (strengths)
                adhesion *= strengths->adhesion;
            else
            {
                const auto my_affinity = pair_affinity<dynamic_parameters>(view, i, other.type);
                const auto their_affinity = pair_affinity<dynamic_parameters>(view, other_index, cell.type);
                const auto mine = pair_parameter<dynamic_parameters>(view, i, resident_behavior::adhesion, 0, own_strength.adhesion);
                const auto theirs = pair_parameter<dynamic_parameters>(view, other_index, resident_behavior::adhesion, 0, other_strength.adhesion);
                adhesion *= sqrt((mine * my_affinity) * (theirs * their_affinity));
            }
            force -= adhesion;
            contact(other_index, count++);
        }
        if (fabs(force) < real(1e-16))
            continue;
        force /= view.axial ? fmax(real(0.00001), sqrt(physical_squared)) : distance;
        for (int axis = 0; axis < 3; ++axis)
            result.velocity[axis] += displacement[axis] * force;
    }
}

PC_HOST_DEVICE
static unsigned int clamped_bin(real coordinate, unsigned int extent)
{
    return static_cast<unsigned int>(fmin(fmax(floor(coordinate), real(0)), real(extent - 1)));
}

PC_HOST_DEVICE
inline real bin_axis_distance_squared(real origin, real spacing, unsigned int bin)
{
    const auto lower = bin * spacing;
    const auto delta = fmax(real(0), fmax(lower - origin, origin - (lower + spacing)));
    return delta * delta;
}

template<bool write_contacts, bool dynamic_parameters, class Cell, class Position, class Reach, class Contact>
PC_HOST_DEVICE
static unsigned int visit_implicit_bins(const pair_geometry<Cell, Position, Reach>& view, cell_slot i,
    gpu_pair_result& result, unsigned int* contacts, Contact& contact)
{
    const auto& cell = view.cells[i];
    const auto& grid = view.domain;
    const auto extent = fmax(cell.radius, pair_cell_reach<dynamic_parameters>(view, i));
    // Round only the candidate search outward. The pair cutoff still uses the measured separation.
    const auto reach = extent + *view.maximum_extent + view.domain.padding;
    real origin[3];
    unsigned int lower[3], upper[3];
    for (int axis = 0; axis < 3; ++axis)
    {
        origin[axis] = local_real(view.positions[i].position[axis]) - grid.minimum[axis];
        lower[axis] = clamped_bin((origin[axis] - reach) / grid.spacing[axis], grid.extent[axis]);
        upper[axis] = clamped_bin((origin[axis] + reach) / grid.spacing[axis], grid.extent[axis]);
    }
    const real limit2 = reach * reach * (real(1) + search_margin);
    unsigned int count = 0;
    for (auto z = lower[2]; z <= upper[2]; ++z)
    {
        const auto dz2 = bin_axis_distance_squared(origin[2], grid.spacing[2], z);
        for (auto y = lower[1]; y <= upper[1]; ++y)
        {
            const auto dyz2 = dz2 + bin_axis_distance_squared(origin[1], grid.spacing[1], y);
            if (dyz2 > limit2)
                continue;
            // X is contiguous in the stable voxel sort. A single half-open
            // interval skips empty bins without changing the pair sequence.
            const auto offset = (z * grid.extent[1] + y) * grid.extent[0];
            const auto first = view.occupied.rank(offset + lower[0]);
            const auto end = view.occupied.rank(offset + upper[0] + 1);
            visit_pair_bin<write_contacts, true, dynamic_parameters>(view, i, first, result, contacts, contact, count, end);
        }
    }
    return count;
}

template<bool write_contacts, bool implicit_bins, bool dynamic_parameters, class Cell, class Position, class Reach, class Contact>
PC_HOST_DEVICE
static unsigned int visit_neighbor_cells(const pair_geometry<Cell, Position, Reach>& view, cell_slot i,
                                         gpu_pair_result& result, unsigned int* contacts, Contact& contact)
{
    const auto& cell = view.cells[i];
    const auto& position = view.positions[i];

    if constexpr (implicit_bins)
        return visit_implicit_bins<write_contacts, dynamic_parameters>(view, i, result, contacts, contact);
    else
    {
        unsigned int count = 0;
        const auto home = static_cast<unsigned int>(position.mechanics_voxel);
        const auto cell_reach = pair_cell_reach<dynamic_parameters>(view, i);
        const auto local_extent = view.maximum_extent ? fmax(cell.radius, cell_reach) : cell_reach;
        for (auto bin = view.neighbor_offsets[home]; bin < view.neighbor_offsets[home + 1]; ++bin)
        {
            const auto voxel = view.neighboring_voxels[bin];
            const bool empty = view.linked_members ? view.voxel_heads[voxel] == gpu_no_contact :
                view.voxel_offsets[voxel] == view.voxel_offsets[voxel + 1];
            if (empty)
                continue;
            if (voxel == home || pair_neighbor_voxel(position, local_extent, view.centers[home], view.centers[voxel],
                                                      view.voxel_reach[voxel]))
                visit_pair_bin<write_contacts, false, dynamic_parameters>(view, i, voxel, result, contacts, contact, count);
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
                    const auto origin = local_real(position.position[axis]) - grid.minimum[axis];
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
                            real squared = 0.0;
                            for (int axis = 0; axis < 3; ++axis)
                            {
                                const auto delta = fmax(real(0), fabs(local_real(position.position[axis]) -
                                    view.centers[voxel].center[axis]) - real(0.5) * grid.spacing[axis]);
                                squared += delta * delta;
                            }
                            if (squared <= bound * bound * (real(1) + search_margin))
                                visit_pair_bin<write_contacts, false, dynamic_parameters>(view, i, voxel, result, contacts, contact, count);
                        }
            }
        }
        return count;
    }
}

template<bool write_contacts, bool implicit_bins = false, bool dynamic_parameters = true, class Cell, class Position, class Reach, class Contact = ignore_pair_contact>
PC_HOST_DEVICE
static void visit_pairs(const pair_geometry<Cell, Position, Reach>& view, cell_slot i, gpu_pair_result& result, unsigned int* contacts,
                        Contact contact = {})
{
    const auto& cell = view.cells[i];
    if constexpr (!write_contacts)
    {
        result = {};
        if constexpr (requires { cell.velocity; cell.displacement; })
            for (int axis = 0; axis < 3; ++axis)
            {
                result.velocity[axis] = cell.velocity[axis];
                result.displacement[axis] = cell.displacement[axis];
            }
    }
    const auto& position = view.positions[i];
    if constexpr (std::is_same_v<Cell, single_type_radius>)
    {
        if (!write_contacts && view.mechanical_types[0].wall)
            apply_domain_wall(view.domain, position.position, cell.radius, result);
    }
    else
    {
        if (!cell.evaluate)
            return;
        if (!write_contacts && cell.domain_wall)
            apply_domain_wall(view.domain, position.position, cell.radius, result);
    }
    const auto count = visit_neighbor_cells<write_contacts, implicit_bins, dynamic_parameters>(view, i, result, contacts, contact);
    if constexpr (!write_contacts)
        result.contacts = count;
}
} // namespace BioFVM
