#pragma once

#include "../cell.h"
#include "../field/gradient.cuh"
#include "random.cuh"

#include <cmath>
#include <cstdint>

namespace BioFVM
{
#if defined(__CUDACC__)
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

#if defined(__CUDACC__)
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

#if defined(__CUDACC__)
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

#if defined(__CUDACC__)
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

} // namespace BioFVM
