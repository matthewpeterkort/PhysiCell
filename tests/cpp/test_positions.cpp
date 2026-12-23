#include "components/batches.h"
#include "simulation/motion_grid.h"
#include "simulation/cell/mechanics/motion/directions.h"

#include <array>
#include <gtest/gtest.h>
#include <cmath>
#include <iostream>
#include <memory>

using namespace BioFVM;

TEST(Positions, WorldCoordinatesMapToTheExpectedVoxel)
{
    constexpr double bounds[]{0, 0, -4, 63, 63, 4};
    gpu_motion_grid grid{{}, {}, {1, 1, 1}, {63, 63, 8}};
    set_grid_frame(grid, bounds);
    const auto lookup = [&](double x)
    {
        coordinate point[]{import_coordinate(x, bounds, grid, 0), import_coordinate(0, bounds, grid, 1),
                           import_coordinate(-4, bounds, grid, 2)};
        return motion_voxel(grid, point);
    };
    EXPECT_TRUE(lookup(0) == 0 && lookup(63) == 62);
    EXPECT_TRUE(lookup(1) == 1 && lookup(1 - 1e-5) == 0);
    EXPECT_TRUE(lookup(-1e-8) == -1 && lookup(63 + 1e-8) == -1);
    const auto outside = import_coordinate(72, bounds, grid, 0);
    EXPECT_TRUE(lookup(72) == -1 && grid.frame.world(outside, 0) == 72);
    coordinate low = -18500.0;
    coordinate high = 18500.0;
    EXPECT_TRUE(coordinate_delta(high, low) == 37000);
    merge_coordinate(low, high, real(1), real(1), real(0.5));
    EXPECT_TRUE(local_um(low) == 0);
    for (int i = 0; i < 100; ++i)
        move_coordinate(low, real(0.00015), real(-0.00005));
    EXPECT_TRUE(std::abs(local_um(low) - 0.01) < 1e-12);

    constexpr double shifted[]{100000.01234, -20, -20, 100063.01234, 43, -12};
    set_grid_frame(grid, shifted);
    const auto first = import_coordinate(shifted[0], shifted, grid, 0);
    const auto last = import_coordinate(shifted[3], shifted, grid, 0);
    EXPECT_TRUE(coordinate_delta(last, first) == 63);
    EXPECT_TRUE(std::abs(grid.frame.world(last, 0) - shifted[3]) < 1e-10);
    if constexpr (sizeof(real) == 4)
    {
        coordinate point = 21474.8;
        move_coordinate(point, 1);
        EXPECT_TRUE(!valid_coordinate(point));
        constexpr double large[]{0, 0, 0, 43000, 63, 8};
        EXPECT_THROW(set_grid_frame(grid, large), std::length_error);
    }
}

TEST(Positions, CounterBasedDrawsStayWithinPrecisionBounds)
{
    unsigned int changed = 0;
    double largest_error = 0;
    constexpr unsigned int count = 100000;
    for (unsigned int i = 0; i < count; ++i)
    {
        const gpu_cell_id id = (gpu_cell_id{1} << 32) + i;
        const auto bits = cell_random_bits(9, 31, id, 11, 0);
        const double reference = static_cast<double>(bits >> 11) * 0x1.0p-53;
        const auto draw = cell_random(9, 31, id, 11, 0);
        EXPECT_TRUE(draw >= 0 && draw < 1);
        largest_error = std::max(largest_error, std::abs(reference - draw));
        for (const real probability : {real(0), real(1e-6), real(1e-4), real(0.25), real(0.5), real(1)})
            changed += event_occurs(probability, 9, 31, id, 11, 0) != (reference < probability);
        real direction[3];
        random_unit_direction(draw, cell_random(9, 31, id, 11, 1), false, direction);
        double length = 0;
        for (const auto axis : direction)
            length += double(axis) * axis;
        EXPECT_TRUE(std::abs(length - 1) <= 5 * std::numeric_limits<real>::epsilon());
    }
    EXPECT_TRUE(largest_error <= 0x1.0p-24);
    EXPECT_TRUE(changed <= 1);
    std::cout << "Maximum uniform draw error " << largest_error
              << ", changed event decisions " << changed << " / " << 6 * count << '\n';
}

TEST(Positions, SmallDisplacementSurvivesWorldCoordinateOffset)
{
    // Two unit-radius cells 1.98 microns apart give a repulsive force of 0.0001.
    // At 10 mm an absolute float loses that displacement.
    gpu_solver_params params;
    params.nx = params.ny = params.nz = params.nv = params.ns = 1;
    std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(params), batch_field_free);
    gpu_pair_batch batch;
    batch.types = 1;
    batch.affinities = {0};
    batch.voxel_reach = {2};
    batch.membership = std::make_shared<gpu_pair_membership>(gpu_pair_membership{{0, 2}, {0, 1}});
    batch.topology = std::make_shared<gpu_pair_topology>(gpu_pair_topology{{0, 1}, {0}, {{{0, 0, 0}}}});
    batch.positions = {{{10000, 0, 0}, 0, 0}, {{10001.98, 0, 0}, 0, 0}};
    batch.cells = {{{}, {}, 1, 2, 1, 0, 0, true, false, 10},
                   {{}, {}, 1, 2, 1, 0, 0, true, false, 11}};
    gpu_compute_pair_forces(field.get(), batch);
    EXPECT_TRUE(batch.results[0].contacts == 1);
    const double tolerance = sizeof(real) == 4 ? 5e-8 : 1e-12;
    EXPECT_TRUE(std::abs(batch.results[0].velocity[0] + 0.0001) < tolerance);
    EXPECT_TRUE(std::abs(batch.results[0].pressure - 0.0001 / 0.027288820670331) < tolerance);
    const gpu_motion_grid grid{{-12000, -12000, -12000}, {12000, 12000, 12000},
                               {24000, 24000, 24000}, {1, 1, 1}};
    batch.motion_inputs.resize(2);
    gpu_integrate_pair_motion(field.get(), {grid, grid, 1, 0}, batch);
    const auto moved = local_um(batch.motion_outputs[0].position[0]);
    EXPECT_TRUE(std::abs(moved - 9999.9999) < 1e-9);
    std::cout << "Frozen pair displacement " << (moved - 10000) << " um\n";
}
