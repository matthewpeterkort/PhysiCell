#pragma once

#include "gpu/device_buffer.h"
#include "simulation/mechanics/motion/directions.h"
#include "simulation/population_records.h"

#include <span>
#include <stdexcept>

namespace BioFVM
{
struct resident_velocity
{
    real axes[3];
};

static_assert(sizeof(resident_velocity) == 3 * sizeof(real));

struct kinematics_state
{
    real previous_velocity[3];
};

struct kinematics_seed
{
    real pressure, speed;
    resident_direction orientation, bias_direction, motility;
};

struct kinematics_storage
{
    device_buffer<real> chemotaxis;
    device_buffer<resident_velocity> velocities;
};

struct kinematics_requirements
{
    position_frame frame;
    std::span<const real> chemotaxis;
    bool motility, speed, bias, pressure, host_pressure, orientation, host_orientation;
    bool enabled() const { return motility || speed || bias || pressure || orientation || !chemotaxis.empty(); }
};

class resident_kinematics
{
    friend struct kinematics_binding;
    gpu_cell_location* positions{};
    position_frame coordinates{};
    const real* weights{};
    real *pressures{}, *speeds{};
    resident_direction *orientations{}, *bias{}, *motion{};

    KOKKOS_FUNCTION void copy(cell_slot from, cell_slot to) const
    {
        if (motion) motion[to] = motion[from];
        if (bias) bias[to] = bias[from];
        if (speeds) speeds[to] = speeds[from];
    }

  public:
    resident_kinematics() = default;
    explicit constexpr resident_kinematics(gpu_cell_location* rows) noexcept : positions(rows) {}

    KOKKOS_FUNCTION constexpr const gpu_cell_location* locations() const noexcept { return positions; }
    KOKKOS_FUNCTION constexpr gpu_cell_location& location(cell_slot slot) const noexcept { return positions[slot]; }

    template<class Upload>
    void import_locations(std::span<const gpu_cell_location> source, Upload upload) const
    {
        upload(positions, source.data(), source.size_bytes());
    }

    using seed_type = kinematics_seed;
    using packed_type = kinematics_state;
    using capture_type = kinematics_capture;

    KOKKOS_FUNCTION bool enabled() const { return weights || pressures || speeds || orientations || bias || motion; }
    KOKKOS_FUNCTION const position_frame& frame() const { return coordinates; }
    KOKKOS_FUNCTION bool projectable() const { return pressures && orientations; }
    KOKKOS_FUNCTION real chemotaxis(std::size_t index) const { return weights[index]; }
    KOKKOS_FUNCTION const real* pressure_values() const { return pressures; }
    KOKKOS_FUNCTION real pressure(cell_slot i) const { return pressures ? pressures[i] : 0; }
    KOKKOS_FUNCTION void record_pressure(cell_slot i, real p) const { if (pressures) pressures[i] = p; }
    KOKKOS_FUNCTION void set_speed(cell_slot i, real speed) const { if (speeds) speeds[i] = speed; }
    KOKKOS_FUNCTION void stop(cell_slot i) const { if (motion) motion[i] = {}; }

    KOKKOS_FUNCTION resident_direction motility(cell_slot i) const
    {
        return motion ? motion[i] : resident_direction{};
    }
    KOKKOS_FUNCTION resident_direction orientation(cell_slot i) const
    {
        return orientations ? orientations[i] : resident_direction{};
    }

    KOKKOS_FUNCTION void seed(cell_slot i, const kinematics_seed& s) const
    {
        record_pressure(i, s.pressure);
        set_speed(i, s.speed);
        if (motion) motion[i] = s.motility;
        if (bias) bias[i] = s.bias_direction;
    }

    template<class Upload>
    void import(std::span<const resident_direction> values, cell_slot count, Upload upload) const
    {
        if (!orientations) return;
        if (values.size() != count) throw std::invalid_argument("Initial cell orientation count differs from the location count");
        upload(orientations, values.data(), values.size_bytes());
    }

    KOKKOS_FUNCTION void orient(cell_slot i, resident_direction value) const
    {
        if (orientations) orientations[i] = value;
    }

    KOKKOS_FUNCTION void generate(cell_slot i, unsigned seed, gpu_cell_id id, bool flat) const
    {
        if (orientations)
            random_unit_direction(cell_random(seed, 0, id, 15, 3), cell_random(seed, 0, id, 15, 4), flat, orientations[i].axes);
    }

    KOKKOS_FUNCTION void inherit(cell_slot from, cell_slot to) const
    {
        copy(from, to);
        record_pressure(to, 0);
    }

    KOKKOS_FUNCTION void birth(cell_slot i, kinematics_state& state, unsigned seed, std::uint64_t epoch,
                                gpu_cell_id id, bool flat) const
    {
        state = {};
        if (orientations)
            random_unit_direction(cell_random(seed, epoch, id, 12, 0), cell_random(seed, epoch, id, 12, 1), flat, orientations[i].axes);
    }

    KOKKOS_FUNCTION void relocate(cell_slot from, cell_slot to) const
    {
        copy(from, to);
        if (pressures) pressures[to] = pressures[from];
        if (orientations) orientations[to] = orientations[from];
        positions[to] = positions[from];
    }

    KOKKOS_FUNCTION void change_type(cell_slot i, const gpu_motility_input& input) const
    {
        set_speed(i, input.speed);
        stop(i);
        if (bias)
            for (int a = 0; a < 3; ++a) bias[i].axes[a] = input.bias_direction[a];
    }

    KOKKOS_FUNCTION void prepare(cell_slot i, gpu_motility_input& input) const
    {
        if (speeds) input.speed = speeds[i];
        if (input.mode == gpu_motility_bias::none && bias)
            for (int a = 0; a < 3; ++a) input.bias_direction[a] = bias[i].axes[a];
        if (input.temporal && motion)
        {
            // Temporal redraws sample around the current heading, which
            // is the live velocity direction (bias is not allocated for
            // temporal motility). A stationary cell keeps the input's
            // bias_direction (zero by default; the VMF primitive then
            // falls back to uniform).
            real squared = 0;
            for (int a = 0; a < 3; ++a)
                squared += motion[i].axes[a] * motion[i].axes[a];
            if (squared > real(1e-32))
            {
                const auto scale = real(1) / sqrt(squared);
                for (int a = 0; a < 3; ++a)
                    input.bias_direction[a] = motion[i].axes[a] * scale;
            }
        }
    }

    KOKKOS_FUNCTION void redraw(cell_slot i, const gpu_motility_output& draw) const
    {
        for (int a = 0; a < 3; ++a)
        {
            if (bias) bias[i].axes[a] = draw.bias_direction[a];
            motion[i].axes[a] = draw.velocity[a];
        }
    }

    template<class Well>
    KOKKOS_FUNCTION void separate(gpu_cell_location& parent, gpu_cell_location& daughter,
                                  const gpu_division_output& split, const Well& well) const
    {
        const auto original = parent;
        daughter = original;
        for (int axis = 0; axis < 3; ++axis)
        {
            move_coordinate(daughter.position[axis], split.displacement[axis]);
            move_coordinate(parent.position[axis], -real(0.5) * split.displacement[axis]);
        }
        if (!well.grid) return;
        if (!well.permits_move(coordinates, original.position, daughter.position)) daughter = original;
        if (!well.permits_move(coordinates, original.position, parent.position)) parent = original;
    }

    template<class Well>
    KOKKOS_FUNCTION void merge(gpu_cell_location& source, const gpu_cell_location& target,
                               real volume, real other_volume, real total, const Well& well) const
    {
        const auto original = source;
        const auto inverse = real(1) / total;
        for (int axis = 0; axis < 3; ++axis)
            merge_coordinate(source.position[axis], target.position[axis], volume, other_volume, inverse);
        if (well.grid && !well.permits_move(coordinates, original.position, source.position)) source = original;
    }

    template<class Well>
    KOKKOS_FUNCTION bool integrate(cell_slot row, kinematics_state& history, gpu_cell_location& location,
                                   const real* force, const gpu_motion_step& motion, bool includes_motility,
                                   spatial_dimension dimension, const Well& well) const
    {
        const auto original = location;
        const auto motility = includes_motility ? resident_direction{} : this->motility(row);
        for (int axis = 0; axis < active_axes(dimension); ++axis)
        {
            const auto velocity = includes_motility ? force[axis] : force[axis] + motility.axes[axis];
            move_coordinate(location.position[axis], motion.current_scale * velocity,
                            motion.previous_scale * history.previous_velocity[axis]);
            history.previous_velocity[axis] = velocity;
        }
        if (is_planar(dimension))
            history.previous_velocity[2] = 0;
        if (well.grid && !well.permits_move(coordinates, original.position, location.position))
        {
            location = original;
            history = {};
            return false;
        }
        return true;
    }

    template<class Align>
    KOKKOS_FUNCTION void align(cell_slot i, Align apply) const
    {
        if (motion) apply(motion[i].axes);
    }

    KOKKOS_FUNCTION kinematics_capture capture(cell_slot i, const kinematics_state& state,
                                               const gpu_motility_input& base) const
    {
        kinematics_capture result{};
        result.speed = speeds ? speeds[i] : base.speed;
        result.pressure = pressure(i);
        for (int a = 0; a < 3; ++a)
        {
            result.previous_velocity[a] = state.previous_velocity[a];
            result.motility[a] = motility(i).axes[a];
            result.orientation[a] = orientation(i).axes[a];
            result.bias_direction[a] = bias ? bias[i].axes[a] : base.bias_direction[a];
        }
        return result;
    }

    KOKKOS_FUNCTION bool matches(cell_slot a, cell_slot b) const
    {
        if (bias)
            for (int i = 0; i < 3; ++i)
                if (Kokkos::bit_cast<real_bits>(bias[a].axes[i]) != Kokkos::bit_cast<real_bits>(bias[b].axes[i])) return false;
        return !speeds || Kokkos::bit_cast<real_bits>(speeds[a]) == Kokkos::bit_cast<real_bits>(speeds[b]);
    }

    template<class Stream> void checkpoint_locations(Stream& stream, cell_slot count) const
    {
        stream.column(positions, count);
    }
    template<class Stream> void checkpoint_motion(Stream& stream, cell_slot count) const
    {
        stream.column(pressures, count);
        stream.column(orientations, count);
        stream.column(motion, count);
        stream.column(bias, count);
    }
    template<class Stream> void checkpoint_speed(Stream& stream, cell_slot count) const
    {
        stream.column(speeds, count);
    }
};

struct kinematics_binding
{
    using view_type = resident_kinematics;
    using storage_type = kinematics_storage;
    using program_type = kinematics_requirements;

    template<class Columns, class Storage>
    static view_type bind(const program_type& r, Storage& storage, Columns& columns, cell_slot slots)
    {
        view_type view{columns.template allocate<gpu_cell_location>(slots)};
        view.coordinates = r.frame;
        if (!r.enabled()) return view;
        view.weights = storage.chemotaxis.upload(r.chemotaxis);
        if (r.motility) view.motion = columns.template allocate<resident_direction>(slots);
        if (r.speed) view.speeds = columns.template allocate<real>(slots);
        if (r.pressure) view.pressures = columns.template allocate<real>(slots, r.host_pressure);
        if (r.orientation) view.orientations = columns.template allocate<resident_direction>(slots, r.host_orientation);
        if (r.bias) view.bias = columns.template allocate<resident_direction>(slots);
        return view;
    }
};
} // namespace BioFVM
