#pragma once

#include "gpu/host_device.h"

#include "simulation/motion_grid.h"
#include "simulation/field/device/diffusion/gradient.h"
#include "simulation/mechanics/motion/directions.h"
#include "simulation/mechanics/motion/temporal.h"

#include <cmath>
#include <cstdint>

namespace BioFVM
{
PC_HOST_DEVICE
static void normalize_motility(real (&vector)[3])
{
    real squared = 1e-32;
    for (const real v : vector)
        squared += v * v;
    const real magnitude = sqrt(squared);
    for (real& v : vector)
        v = magnitude <= real(1e-16) ? real(0) : v / magnitude;
}

PC_HOST_DEVICE
static gpu_division_output compute_division_displacement(const gpu_division_input& input,
                                                          unsigned int seed, std::uint64_t step, spatial_dimension dimension = spatial_dimension::space_xyz)
{
    gpu_division_output result{};
    random_unit_direction(cell_random(seed, step, input.id, 11, 0),
                           cell_random(seed, step, input.id, 11, 1), is_planar(dimension), result.displacement);
    const auto& orientation = input.orientation;
    const auto& draw = result.displacement;
    const auto projection = input.polarity * (draw[0] * orientation[0] + draw[1] * orientation[1] +
                                               draw[2] * orientation[2]);
    for (int axis = 0; axis < active_axes(dimension); ++axis)
        result.displacement[axis] = (draw[axis] - projection * orientation[axis]) * input.radius;
    return result;
}

template<class Weights>
PC_HOST_DEVICE
static void compute_motility(const real* field, unsigned int nx, unsigned int ny, unsigned int nz,
                             unsigned int nv, gpu_gradient_spacing spacing,
                             const gpu_motility_input& input, const Weights& weights,
                             gpu_motility_output& output, gpu_motility_random random)
{
    real generated[3];
    const real* random_direction;
    output.adaptation = real(0);
    if (input.temporal)
    {
        constexpr unsigned int motility_purpose = 1;
        const auto& draw = input.draw;
        const real concentration = field[input.substrate * nv + input.voxel];
        const real fraction = temporal_chemotaxis_fraction(concentration, input.half_saturation);
        const real inhibition_fraction =
            input.inhibition_response > real(0) && input.inhibition_half_saturation > real(0)
                ? temporal_chemotaxis_fraction(concentration, input.inhibition_half_saturation)
                : real(0);
        const real signal = temporal_chemotaxis_signal(concentration, input.half_saturation, input.adaptation);
        const real adaptation =
            temporal_chemotaxis_step(input.adaptation, fraction, input.adaptation_time, random.dt);
        output.adaptation = adaptation;
        output.twiddle_remaining = input.twiddle_remaining;
        // Unset memory (-1): equilibrate to the local fraction on
        // first evaluation and apply no rate term until a run starts.
        const bool memory_unset = input.memory < real(0);
        output.memory = memory_unset ? fraction : input.memory;
        const real memory_signal = memory_unset ? real(0) : temporal_chemotaxis_memory_signal(
            fraction, input.memory, input.signal_scale, input.rectified_response);
        const auto uniform = [&](unsigned int index) {
            return cell_random(random.seed, random.step, draw.cell_id, motility_purpose, index);
        };
        // The current run's persistence: the stored per-run draw when
        // one exists, else the type base. A fresh draw is taken only
        // when a new heading is assigned below, so a run keeps one
        // persistence for its whole duration.
        const real persistence =
            input.run_persistence > real(0) ? input.run_persistence : draw.persistence_time;
        if (input.twiddle_time > real(0) && input.twiddle_remaining > real(0))
        {
            if (input.twiddle_remaining > random.dt)
            {
                // Still twiddling: count down, hold heading, no motion.
                output.twiddle_remaining = input.twiddle_remaining - random.dt;
                output.redrawn = true;
                output.persistence = persistence;
                for (int axis = 0; axis < 3; ++axis)
                {
                    output.bias_direction[axis] = input.bias_direction[axis];
                    output.velocity[axis] = real(0);
                }
                return;
            }
            output.twiddle_remaining = real(0); // expired: redraw below
        }
        else if (input.twiddle_time > real(0))
        {
            // Not twiddling: sample the tumble event; on an event
            // enter a twiddle instead of redrawing immediately.
            const real probability = temporal_chemotaxis_probability(
                signal, persistence, input.tumble_response, random.dt, input.level_response, fraction,
                memory_signal, input.rate_response, input.inhibition_response, inhibition_fraction);
            if (!event_occurs(probability, random.seed, random.step, draw.cell_id, motility_purpose, 0))
            {
                output.redrawn = false;
                output.persistence = persistence;
                return;
            }
            output.twiddle_remaining =
                temporal_chemotaxis_twiddle_duration(uniform(5), input.twiddle_time);
            output.redrawn = true;
            output.persistence = persistence;
            for (int axis = 0; axis < 3; ++axis)
            {
                output.bias_direction[axis] = input.bias_direction[axis];
                output.velocity[axis] = real(0);
            }
            return;
        }
        else
        {
            const real probability = temporal_chemotaxis_probability(
                signal, persistence, input.tumble_response, random.dt, input.level_response, fraction,
                memory_signal, input.rate_response, input.inhibition_response, inhibition_fraction);
            if (!event_occurs(probability, random.seed, random.step, draw.cell_id, motility_purpose, 0))
            {
                output.redrawn = false;
                output.persistence = persistence;
                return;
            }
        }
        // Precedence: uniform_polar_angle (when requested) overrides
        // turn_concentration; planar inputs ignore turn_concentration
        // and use the flat uniform draw below (von Mises on a circle
        // is deferred).
        if (!draw.restrict_to_2D && random.distribution == direction_distribution::uniform_polar_angle)
        {
            constexpr real pi = 3.14159265358979323846;
            const auto azimuth = 2 * pi * uniform(1);
            const auto polar = pi * uniform(2);
            const auto radius = sin(polar);
            generated[0] = radius * cos(azimuth);
            generated[1] = radius * sin(azimuth);
            generated[2] = cos(polar);
        }
        else if (input.turn_concentration > real(0) && !draw.restrict_to_2D)
            turn_direction(input.bias_direction, uniform(3), uniform(4), input.turn_concentration, generated);
        else
            random_unit_direction(uniform(1), uniform(2), draw.restrict_to_2D, generated);
        output.redrawn = true;
        output.memory = fraction; // new run starts here
        // Draw the new run's persistence (mean-preserving lognormal
        // when a spread is set; the base otherwise). Per-cell
        // heterogeneity keeps the seeded draw for every run.
        output.persistence = input.persistence_per_cell
            ? persistence
            : input.persistence_time_spread > real(0)
                  ? temporal_chemotaxis_persistence_draw(uniform(6), uniform(7), draw.persistence_time,
                                                           input.persistence_time_spread)
                  : draw.persistence_time;
        for (int axis = 0; axis < 3; ++axis)
        {
            output.bias_direction[axis] = generated[axis];
            output.velocity[axis] = input.speed * generated[axis];
        }
        return;
    }
    if (random.enabled)
    {
        constexpr unsigned int motility_purpose = 1;
        const auto& draw = input.draw;
        const auto uniform = [&](unsigned int index) {
            return cell_random(random.seed, random.step, draw.cell_id, motility_purpose, index);
        };
        if (draw.persistence_time >= random.dt &&
            !event_occurs(random.dt / draw.persistence_time, random.seed, random.step,
                          draw.cell_id, motility_purpose, 0))
        {
            output = {};
            return;
        }
        if (!draw.restrict_to_2D && random.distribution == direction_distribution::uniform_polar_angle)
        {
            constexpr real pi = 3.14159265358979323846;
            const auto azimuth = 2 * pi * uniform(1);
            const auto polar = pi * uniform(2);
            const auto radius = sin(polar);
            generated[0] = radius * cos(azimuth);
            generated[1] = radius * sin(azimuth);
            generated[2] = cos(polar);
        }
        else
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
        for (real& v : direction)
            v *= input.direction;
        normalize_motility(direction);
    }
    else
    {
        for (real& v : direction)
            v = 0.0;
        for (unsigned int s = 0; s < input.weight_count; ++s)
        {
            real gradient[3];
            sample_gradient(field, nx, ny, nz, nv, input.voxel, s, spacing, gradient);
            if (input.mode == gpu_motility_bias::normalized_weighted)
                normalize_motility(gradient);
            const real weight = weights[input.weight_offset + s];
            for (int axis = 0; axis < 3; ++axis)
                direction[axis] += weight * gradient[axis];
        }
        normalize_motility(direction);
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        output.velocity[axis] = input.bias * direction[axis];
        output.velocity[axis] += (real(1) - input.bias) * random_direction[axis];
    }
    normalize_motility(output.velocity);
    for (real& v : output.velocity)
        v *= input.speed;
}

} // namespace BioFVM
