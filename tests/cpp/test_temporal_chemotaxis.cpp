#include "components/batches.h"
#include "simulation/mechanics/motion/directions.h"
#include "simulation/mechanics/motion/temporal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <memory>
#include <utility>
#include <vector>

using namespace BioFVM;

namespace
{
using Field = std::unique_ptr<batch_field, decltype(&batch_field_free)>;

const gpu_gradient_spacing spacing{2.0, 2.0, 2.0};
constexpr unsigned int seed = 1729;
constexpr std::uint64_t step = 19;

double test_tolerance()
{
    if constexpr (sizeof(real) == sizeof(float))
        return 2e-6;
    return 1e-12;
}

Field make_field(double concentration)
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = 1;
    params.nv = 1;
    params.ns = 1;
    Field field(batch_field_alloc(params), batch_field_free);
    batch_fill_field(field.get(), {concentration});
    std::vector<real> sampled;
    gpu_capture_gradients(field.get(), spacing, {}, sampled);
    return field;
}

gpu_motility_input temporal_input(double half_saturation, double adaptation_time, double tumble_response,
                                  double adaptation, double speed, std::uint64_t cell_id)
{
    gpu_motility_input input{};
    input.mode = gpu_motility_bias::none;
    input.voxel = 0;
    input.substrate = 0;
    input.temporal = true;
    input.half_saturation = half_saturation;
    input.adaptation_time = adaptation_time;
    input.tumble_response = tumble_response;
    input.adaptation = adaptation;
    input.speed = speed;
    input.draw.persistence_time = 1.0;
    input.draw.cell_id = cell_id;
    input.draw.restrict_to_2D = false;
    return input;
}

gpu_motility_random motility_random(double dt)
{
    gpu_motility_random random;
    random.enabled = true;
    random.seed = seed;
    random.step = step;
    random.dt = dt;
    random.distribution = direction_distribution::uniform_sphere;
    return random;
}

double adaptation_only(double concentration, double half_saturation, double adaptation_time, double dt,
                       double initial_adaptation, double tumble_response = 2.0, double speed = 12.0,
                       double tau_run = 1.0)
{
    auto field = make_field(concentration);
    auto input = temporal_input(half_saturation, adaptation_time, tumble_response,
                                initial_adaptation, speed, 0);
    input.draw.persistence_time = tau_run;
    std::vector<gpu_motility_output> results(1);
    gpu_compute_motility(field.get(), spacing, {input}, {}, results, motility_random(dt));
    EXPECT_EQ(results.size(), 1u);
    return double(results[0].adaptation);
}

void run_cells(batch_field* field, const std::vector<gpu_motility_input>& inputs, std::vector<gpu_motility_output>& results,
               double dt)
{
    gpu_compute_motility(field, spacing, inputs, {}, results, motility_random(dt));
}

void run_cells_distribution(batch_field* field, const std::vector<gpu_motility_input>& inputs,
                           std::vector<gpu_motility_output>& results, const gpu_motility_random& random)
{
    gpu_compute_motility(field, spacing, inputs, {}, results, random);
}
} // namespace

TEST(TemporalChemotaxis, AdaptationExact)
{
    const auto tolerance = test_tolerance();

    // K = 1, C = 3, tau_a = 2, dt = 0.5, p0 = 0.25.
    const double exact_fraction = 3.0 / 4.0;
    const double exact =
        exact_fraction + (0.25 - exact_fraction) * std::exp(-0.5 / 2.0);
    EXPECT_NEAR(adaptation_only(3.0, 1.0, 2.0, 0.5, 0.25), exact, tolerance);

    // The same state is a fixed point when p equals f(C).
    const auto steady = adaptation_only(3.0, 1.0, 2.0, 0.5, 0.75);
    EXPECT_NEAR(steady, 0.75, tolerance);
    EXPECT_NEAR(adaptation_only(3.0, 1.0, 2.0, 0.5, steady), 0.75, tolerance);

    // Zero field relaxes to zero from p0 = 0.5.
    const double zero_field = 0.5 * std::exp(-2.0 / 2.0);
    EXPECT_NEAR(adaptation_only(0.0, 1.0, 2.0, 2.0, 0.5), zero_field, tolerance);

    // dt = 0 leaves adaptation unchanged.
    EXPECT_EQ(adaptation_only(3.0, 1.0, 2.0, 0.0, 0.25), 0.25);
}

TEST(TemporalChemotaxis, TumbleRateAndRedraw)
{
    const auto tolerance = test_tolerance();

    // Exact q table for tau_run = 1, alpha = 2, dt = 0.01.
    const std::array<std::pair<double, double>, 3> probabilities{{
        {0.0, 0.009950166250831893},
        {0.5, 0.003672035937771434},
        {-0.5, 0.026816690443021374},
    }};
    for (const auto& [signal, expected] : probabilities)
    {
        const real q = temporal_chemotaxis_probability(real(signal), real(1.0), real(2.0), real(0.01));
        EXPECT_NEAR(double(q), expected, tolerance);
    }

    constexpr unsigned int cell_count = 4096;
    constexpr double speed = 12.0;
    const auto field = make_field(1.0);
    const auto make_inputs = [](double adaptation) {
        std::vector<gpu_motility_input> inputs(cell_count);
        for (unsigned int id = 0; id < cell_count; ++id)
            inputs[id] = temporal_input(1.0, 2.0, 2.0, adaptation, speed, id);
        return inputs;
    };

    // C = 1, K = 1 gives f(C) = 0.5: p = 0 yields s = +0.5, p = 1 yields s = -0.5.
    const auto positive_inputs = make_inputs(0.0);
    const auto negative_inputs = make_inputs(1.0);
    std::vector<gpu_motility_output> positive, negative;
    run_cells(field.get(), positive_inputs, positive, 0.01);
    run_cells(field.get(), negative_inputs, negative, 0.01);
    ASSERT_EQ(positive.size(), cell_count);
    ASSERT_EQ(negative.size(), cell_count);

    const auto count_redrawn = [](const std::vector<gpu_motility_output>& results) {
        return static_cast<unsigned int>(
            std::count_if(results.begin(), results.end(), [](const auto& result) { return result.redrawn; }));
    };
    const auto positive_redrawn = count_redrawn(positive);
    const auto negative_redrawn = count_redrawn(negative);
    EXPECT_GE(positive_redrawn, 0u);
    EXPECT_LE(positive_redrawn, 34u);
    EXPECT_GE(negative_redrawn, 58u);
    EXPECT_LE(negative_redrawn, 161u);
    EXPECT_GT(negative_redrawn, positive_redrawn);

    const double component_tolerance = sizeof(real) == sizeof(float) ? 1e-4 : 1e-9;
    const auto check_draw = [&](const gpu_motility_output& result) {
        double velocity_squared = 0.0;
        double direction_squared = 0.0;
        for (int axis = 0; axis < 3; ++axis)
        {
            velocity_squared += double(result.velocity[axis]) * result.velocity[axis];
            direction_squared += double(result.bias_direction[axis]) * result.bias_direction[axis];
        }
        EXPECT_NEAR(std::sqrt(velocity_squared), speed, component_tolerance);
        EXPECT_NEAR(std::sqrt(direction_squared), 1.0, component_tolerance);
    };
    for (const auto& result : positive)
        if (result.redrawn)
            check_draw(result);
    for (const auto& result : negative)
        if (result.redrawn)
            check_draw(result);

    // At dt = 1e6 q = 1 and every cell redraws.
    const real large_dt_q = temporal_chemotaxis_probability(real(0.5), real(1.0), real(2.0), real(1e6));
    EXPECT_EQ(large_dt_q, real(1.0));
    std::vector<gpu_motility_output> all_redrawn;
    run_cells(field.get(), positive_inputs, all_redrawn, 1e6);
    ASSERT_EQ(all_redrawn.size(), cell_count);
    for (const auto& result : all_redrawn)
        EXPECT_TRUE(result.redrawn);

    // At dt = 0 no redraw occurs and the previous velocity is preserved bitwise.
    const auto previous = all_redrawn;
    run_cells(field.get(), positive_inputs, all_redrawn, 0.0);
    ASSERT_EQ(all_redrawn.size(), cell_count);
    for (unsigned int id = 0; id < cell_count; ++id)
    {
        EXPECT_FALSE(all_redrawn[id].redrawn);
        EXPECT_EQ(all_redrawn[id].adaptation, positive_inputs[id].adaptation);
        EXPECT_EQ(std::memcmp(all_redrawn[id].velocity, previous[id].velocity, sizeof(previous[id].velocity)), 0);
    }
}

TEST(TemporalChemotaxis, ProbabilityZeroDtAndClampBounds)
{
    // dt = 0 yields q = 0 for any finite clamped signal.
    for (const double signal : {-100.0, -1.0, -0.5, 0.0, 0.5, 1.0, 100.0})
        EXPECT_EQ(temporal_chemotaxis_probability(real(signal), real(1.0), real(2.0), real(0.0)), real(0.0));

    const double relative_tolerance = sizeof(real) == sizeof(float) ? 1e-5 : 1e-12;
    const auto expect_relative = [&](real actual, double expected) {
        EXPECT_NEAR(double(actual), expected, std::abs(expected) * relative_tolerance);
    };

    // Positive signal: alpha * s = 100 clamps at +30, so r = exp(-30).
    // Without the clamp r = exp(-100) and q would be indistinguishable from 0.
    const double upper_expected = 1.0 - std::exp(-std::exp(-30.0) * 1e14);
    expect_relative(temporal_chemotaxis_probability(real(1.0), real(1.0), real(100.0), real(1e14)),
                    upper_expected);
    EXPECT_GT(upper_expected, 1e-3);

    // Negative signal: alpha * s = -100 clamps at -30, so r = exp(30).
    // Without the clamp r = exp(100) and q would saturate to 1.
    const double lower_expected = 1.0 - std::exp(-std::exp(30.0) * 1e-14);
    expect_relative(temporal_chemotaxis_probability(real(-1.0), real(1.0), real(100.0), real(1e-14)),
                    lower_expected);
    EXPECT_LT(lower_expected, 0.5);
}

TEST(TemporalChemotaxis, LevelResponsePrimitive)
{
    // Absolute-level term: exponent = level_response * fraction +
    // tumble_response * signal, rate = exp(-exponent) / persistence.
    const double tolerance = sizeof(real) == sizeof(float) ? 1e-6 : 1e-12;
    // Level only (signal = 0): fraction 0.5, level 2 -> rate exp(-1).
    EXPECT_NEAR(double(temporal_chemotaxis_probability(real(0.0), real(1.0), real(2.0), real(0.01), real(2.0), real(0.5))),
                1.0 - std::exp(-std::exp(-1.0) * 0.01), tolerance);
    // Combined: signal 0.5 (tumble 2 -> 1.0) + level 2 * fraction 0.25
    // (= 0.5) -> exponent 1.5, rate exp(-1.5).
    EXPECT_NEAR(double(temporal_chemotaxis_probability(real(0.5), real(1.0), real(2.0), real(0.01), real(2.0), real(0.25))),
                1.0 - std::exp(-std::exp(-1.5) * 0.01), tolerance);
    // Disabled: level_response = 0 reproduces the previous law for
    // any fraction, and the defaulted call equals the explicit one.
    EXPECT_EQ(temporal_chemotaxis_probability(real(0.5), real(1.0), real(2.0), real(0.01)),
              temporal_chemotaxis_probability(real(0.5), real(1.0), real(2.0), real(0.01), real(0.0), real(0.9)));
    // Zero fraction: level term vanishes.
    EXPECT_EQ(temporal_chemotaxis_probability(real(-0.5), real(1.0), real(2.0), real(0.01), real(3.0), real(0.0)),
              temporal_chemotaxis_probability(real(-0.5), real(1.0), real(2.0), real(0.01)));
    // dt = 0 still yields 0 with a level term.
    EXPECT_EQ(temporal_chemotaxis_probability(real(0.0), real(1.0), real(2.0), real(0.0), real(2.0), real(1.0)), real(0.0));
}

TEST(TemporalChemotaxis, InhibitionResponsePrimitive)
{
    // Two-site inhibition: exponent = level_response * fraction -
    // inhibition_response * inhibition_fraction (other terms zero).
    const double tolerance = sizeof(real) == sizeof(float) ? 1e-6 : 1e-12;
    // Level 1.5 * fraction 0.5 (= 0.75) - inhibition 1.0 * fraction 0.25
    // (= 0.25) -> exponent 0.5, rate exp(-0.5).
    EXPECT_NEAR(double(temporal_chemotaxis_probability(real(0.0), real(1.0), real(0.0), real(0.01), real(1.5), real(0.5),
                                                         real(0.0), real(0.0), real(1.0), real(0.25))),
                1.0 - std::exp(-std::exp(-0.5) * 0.01), tolerance);
    // Disabled: inhibition_response = 0 reproduces the level-only law
    // for any inhibition_fraction, and defaults equal explicit zeros.
    EXPECT_EQ(temporal_chemotaxis_probability(real(0.0), real(1.0), real(0.0), real(0.01), real(1.5), real(0.5)),
              temporal_chemotaxis_probability(real(0.0), real(1.0), real(0.0), real(0.01), real(1.5), real(0.5),
                                              real(0.0), real(0.0), real(0.0), real(1.0)));
    // Zero inhibition fraction: inhibition term vanishes.
    EXPECT_EQ(temporal_chemotaxis_probability(real(0.0), real(1.0), real(0.0), real(0.01), real(1.5), real(0.5)),
              temporal_chemotaxis_probability(real(0.0), real(1.0), real(0.0), real(0.01), real(1.5), real(0.5),
                                              real(0.0), real(0.0), real(2.0), real(0.0)));
}

TEST(TemporalChemotaxis, InhibitionMakesLevelResponseNonMonotone)
{
    // Steady-state hazard in a uniform field (signal and memory zero):
    // rate(C) = exp(-beta*C/(K1+C) + gamma*C/(K2+C)) / persistence.
    // With beta = 1.5, K1 = 1, gamma = 2.0, K2 = 16 the exponent
    // peaks near C ~ 4 and falls thereafter, so the hazard falls then
    // rises: the run-length ratio is non-monotone in C.
    const auto hazard = [](double concentration) {
        const real fraction = temporal_chemotaxis_fraction(real(concentration), real(1.0));
        const real inhibition_fraction = temporal_chemotaxis_fraction(real(concentration), real(16.0));
        const real q = temporal_chemotaxis_probability(real(0.0), real(1.0), real(0.0), real(0.001), real(1.5),
                                                       fraction, real(0.0), real(0.0), real(2.0), inhibition_fraction);
        return -std::log(real(1.0) - q) / real(0.001); // rate = -ln(1-q)/dt
    };
    const double h0 = double(hazard(0.0));
    const double h1 = double(hazard(1.0));
    const double h4 = double(hazard(4.0));
    const double h16 = double(hazard(16.0));
    const double h128 = double(hazard(128.0));
    EXPECT_LT(h1, h0); // response rises at low C: exponent up, hazard down
    EXPECT_LT(h4, h1);
    EXPECT_GT(h16, h4); // response falls at high C: exponent down, hazard up
    EXPECT_GT(h128, h16);
    // Saturates toward exp(-(beta - gamma)) = exp(0.5) as C -> infinity.
    EXPECT_NEAR(double(hazard(1e9)), std::exp(0.5), 0.01);
}

TEST(TemporalChemotaxis, LevelResponseSuppressesRedrawAtZeroSignal)
{
    // C = 1, K = 1 gives fraction 0.5; adaptation 0.5 makes signal 0,
    // so only the level term acts. dt = 0.01, persistence 1:
    // level 0 -> q = 1 - exp(-0.01) ~ 0.00995; level 2 ->
    // rate exp(-1) ~ 0.368, q ~ 0.00367. Redraw counts must separate.
    constexpr unsigned int cell_count = 4096;
    constexpr double speed = 12.0;
    const auto field = make_field(1.0);
    const auto make_inputs = [](double level) {
        std::vector<gpu_motility_input> inputs(cell_count);
        for (unsigned int id = 0; id < cell_count; ++id)
        {
            inputs[id] = temporal_input(1.0, 2.0, 2.0, 0.5, speed, id);
            inputs[id].level_response = level;
        }
        return inputs;
    };
    const auto count_redrawn = [](const std::vector<gpu_motility_output>& results) {
        return static_cast<unsigned int>(
            std::count_if(results.begin(), results.end(), [](const auto& result) { return result.redrawn; }));
    };
    std::vector<gpu_motility_output> level_zero, level_two;
    run_cells(field.get(), make_inputs(0.0), level_zero, 0.01);
    run_cells(field.get(), make_inputs(2.0), level_two, 0.01);
    ASSERT_EQ(level_zero.size(), cell_count);
    ASSERT_EQ(level_two.size(), cell_count);
    EXPECT_GE(count_redrawn(level_zero), 25u);
    EXPECT_LE(count_redrawn(level_zero), 55u);
    EXPECT_GE(count_redrawn(level_two), 5u);
    EXPECT_LE(count_redrawn(level_two), 28u);
    EXPECT_LT(count_redrawn(level_two), count_redrawn(level_zero));
}

TEST(TemporalChemotaxis, MemorySignalPrimitive)
{
    const double tolerance = sizeof(real) == sizeof(float) ? 1e-6 : 1e-12;
    // No change -> 0. Increase: 0.25/(0.05+0.25) = 5/6.
    EXPECT_EQ(double(temporal_chemotaxis_memory_signal(real(0.5), real(0.5), real(0.05), false)), 0.0);
    EXPECT_NEAR(double(temporal_chemotaxis_memory_signal(real(0.75), real(0.5), real(0.05), false)), 5.0 / 6.0, tolerance);
    EXPECT_NEAR(double(temporal_chemotaxis_memory_signal(real(0.25), real(0.5), real(0.05), false)), -5.0 / 6.0, tolerance);
    // Rectified: decreases clamp to 0, increases unchanged.
    EXPECT_EQ(double(temporal_chemotaxis_memory_signal(real(0.25), real(0.5), real(0.05), true)), 0.0);
    EXPECT_NEAR(double(temporal_chemotaxis_memory_signal(real(0.75), real(0.5), real(0.05), true)), 5.0 / 6.0, tolerance);
    // Bounded in (-1, 1) for arbitrarily large changes.
    EXPECT_LT(double(temporal_chemotaxis_memory_signal(real(1.0), real(0.0), real(0.05), false)), 1.0);
    EXPECT_GT(double(temporal_chemotaxis_memory_signal(real(0.0), real(1.0), real(0.05), false)), -1.0);
    // Non-positive scale disables the signal.
    EXPECT_EQ(double(temporal_chemotaxis_memory_signal(real(1.0), real(0.0), real(0.0), false)), 0.0);
    // Probability: rectified memory term suppresses tumbling on an
    // increase (rate_response 2 * 5/6 = 5/3 exponent) and does
    // nothing on a decrease; unrectified reverses the sign.
    EXPECT_NEAR(double(temporal_chemotaxis_probability(real(0.0), real(1.0), real(2.0), real(0.01), real(0.0), real(0.75), real(5.0 / 6.0), real(2.0))),
                1.0 - std::exp(-std::exp(-5.0 / 3.0) * 0.01), tolerance);
    EXPECT_EQ(temporal_chemotaxis_probability(real(0.0), real(1.0), real(2.0), real(0.01), real(0.0), real(0.25), real(0.0), real(2.0)),
              temporal_chemotaxis_probability(real(0.0), real(1.0), real(2.0), real(0.01)));
}

TEST(TemporalChemotaxis, MemoryUpdatesOnlyOnRedraw)
{
    // C = 3, K = 1 -> fraction 0.75. Start memory 0.5. A forced
    // redraw (dt huge) must set output.memory to 0.75; a later
    // small-dt call with no redraw must preserve it.
    const auto field = make_field(3.0);
    auto input = temporal_input(1.0, 2.0, 2.0, 0.75, 12.0, 0);
    input.memory = 0.5;
    input.rate_response = 2.0;
    input.signal_scale = 0.05;
    input.rectified_response = true;
    std::vector<gpu_motility_output> results(1);
    gpu_compute_motility(field.get(), spacing, {input}, {}, results, motility_random(1e6));
    ASSERT_EQ(results.size(), 1u);
    EXPECT_TRUE(results[0].redrawn);
    EXPECT_NEAR(double(results[0].memory), 0.75, test_tolerance());
    // No redraw at dt = 0: memory preserved.
    gpu_compute_motility(field.get(), spacing, {input}, {}, results, motility_random(0.0));
    ASSERT_EQ(results.size(), 1u);
    EXPECT_FALSE(results[0].redrawn);
    EXPECT_NEAR(double(results[0].memory), 0.5, test_tolerance());
}

TEST(TemporalChemotaxis, UnsetMemoryEquilibratesOnFirstEvaluation)
{
    // memory = -1 (unset seed): the first evaluation equilibrates
    // memory to the local fraction (C = 3, K = 1 -> 0.75) with no
    // rate term applied, even when no redraw occurs (dt = 0).
    const auto field = make_field(3.0);
    auto input = temporal_input(1.0, 2.0, 2.0, 0.75, 12.0, 0);
    input.memory = -1.0;
    input.rate_response = 2.0;
    input.signal_scale = 0.05;
    input.rectified_response = true;
    std::vector<gpu_motility_output> results(1);
    gpu_compute_motility(field.get(), spacing, {input}, {}, results, motility_random(0.0));
    ASSERT_EQ(results.size(), 1u);
    EXPECT_FALSE(results[0].redrawn);
    EXPECT_NEAR(double(results[0].memory), 0.75, test_tolerance());
}

TEST(TemporalChemotaxis, RedrawVelocityMatchesDirectionComponentwise)
{
    constexpr unsigned int cell_count = 512;
    constexpr double speed = 12.0;
    const auto field = make_field(1.0);
    std::vector<gpu_motility_input> inputs(cell_count);
    for (unsigned int id = 0; id < cell_count; ++id)
        inputs[id] = temporal_input(1.0, 2.0, 2.0, 0.0, speed, id);

    std::vector<gpu_motility_output> results;
    run_cells(field.get(), inputs, results, 1e6);
    ASSERT_EQ(results.size(), cell_count);
    for (const auto& result : results)
    {
        ASSERT_TRUE(result.redrawn);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_EQ(result.velocity[axis], real(speed) * result.bias_direction[axis]);
    }
}

TEST(TemporalChemotaxis, UniformPolarAngleRedrawDistribution)
{
    // The polar-uniform branch draws polar in [0, pi] and azimuth in
    // [0, 2*pi), so z = cos(polar) has mean 0 and variance 1/2 (the
    // arcsine law), unlike the uniform-sphere law whose z variance is
    // 1/3. x and y each have variance 1/4 under both laws.
    constexpr unsigned int cell_count = 8192;
    constexpr double speed = 12.0;
    const auto field = make_field(1.0);
    std::vector<gpu_motility_input> inputs(cell_count);
    for (unsigned int id = 0; id < cell_count; ++id)
        inputs[id] = temporal_input(1.0, 2.0, 2.0, 0.0, speed, id);

    auto random = motility_random(1e6);
    random.distribution = direction_distribution::uniform_polar_angle;
    std::vector<gpu_motility_output> results;
    run_cells_distribution(field.get(), inputs, results, random);
    ASSERT_EQ(results.size(), cell_count);

    const double component_tolerance = sizeof(real) == sizeof(float) ? 1e-4 : 1e-9;
    std::array<double, 3> mean{}, second_moment{};
    for (const auto& result : results)
    {
        ASSERT_TRUE(result.redrawn);
        double velocity_squared = 0.0;
        double direction_squared = 0.0;
        for (int axis = 0; axis < 3; ++axis)
        {
            velocity_squared += double(result.velocity[axis]) * result.velocity[axis];
            direction_squared += double(result.bias_direction[axis]) * result.bias_direction[axis];
            mean[axis] += double(result.bias_direction[axis]);
            second_moment[axis] += double(result.bias_direction[axis]) * result.bias_direction[axis];
        }
        EXPECT_NEAR(std::sqrt(velocity_squared), speed, component_tolerance);
        EXPECT_NEAR(std::sqrt(direction_squared), 1.0, component_tolerance);
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        mean[axis] /= double(cell_count);
        second_moment[axis] /= double(cell_count);
        EXPECT_NEAR(mean[axis], 0.0, 0.03);
    }
    // Var(z) = 1/2 for polar-uniform, 1/3 for uniform sphere.
    EXPECT_NEAR(second_moment[2] - mean[2] * mean[2], 0.5, 0.03);
    EXPECT_NEAR(second_moment[0] - mean[0] * mean[0], 0.25, 0.02);
    EXPECT_NEAR(second_moment[1] - mean[1] * mean[1], 0.25, 0.02);
}

TEST(TemporalChemotaxis, RestrictTo2DRedrawStaysInPlane)
{
    // With restrict_to_2D set, redraws must stay in the xy-plane
    // (z exactly 0) and the uniform_polar_angle branch must be
    // skipped in favour of random_unit_direction(..., flat).
    constexpr unsigned int cell_count = 1024;
    constexpr double speed = 12.0;
    const auto field = make_field(1.0);
    std::vector<gpu_motility_input> inputs(cell_count);
    for (unsigned int id = 0; id < cell_count; ++id)
    {
        inputs[id] = temporal_input(1.0, 2.0, 2.0, 0.0, speed, id);
        inputs[id].draw.restrict_to_2D = true;
    }

    const double component_tolerance = sizeof(real) == sizeof(float) ? 1e-4 : 1e-9;
    for (const auto distribution : {direction_distribution::uniform_sphere,
                                     direction_distribution::uniform_polar_angle})
    {
        auto random = motility_random(1e6);
        random.distribution = distribution;
        std::vector<gpu_motility_output> results;
        run_cells_distribution(field.get(), inputs, results, random);
        ASSERT_EQ(results.size(), cell_count);
        for (const auto& result : results)
        {
            ASSERT_TRUE(result.redrawn);
            EXPECT_EQ(double(result.bias_direction[2]), 0.0);
            EXPECT_EQ(double(result.velocity[2]), 0.0);
            double direction_squared = 0.0;
            for (int axis = 0; axis < 3; ++axis)
                direction_squared += double(result.bias_direction[axis]) * result.bias_direction[axis];
            EXPECT_NEAR(std::sqrt(direction_squared), 1.0, component_tolerance);
            for (int axis = 0; axis < 3; ++axis)
                EXPECT_EQ(result.velocity[axis], real(speed) * result.bias_direction[axis]);
        }
    }
}

TEST(TemporalChemotaxis, TurnConcentrationRedrawDistribution)
{
    // With a fixed heading and kappa = 1.25, the redrawn heading is
    // von Mises-Fisher around the heading: mean dot(new, heading)
    // = coth(1.25) - 1/1.25 ~= 0.379 (mean turn angle ~68 deg, the
    // Berg and Brown Table 1 value), versus 0 for the uniform redraw
    // (kappa = 0). Planar inputs must ignore kappa and stay in plane.
    constexpr unsigned int cell_count = 8192;
    constexpr double speed = 12.0;
    const auto field = make_field(1.0);
    std::vector<gpu_motility_input> inputs(cell_count);
    for (unsigned int id = 0; id < cell_count; ++id)
    {
        inputs[id] = temporal_input(1.0, 2.0, 2.0, 0.0, speed, id);
        inputs[id].bias_direction[0] = 0.0;
        inputs[id].bias_direction[1] = 0.0;
        inputs[id].bias_direction[2] = 1.0;
        inputs[id].turn_concentration = 1.25;
    }
    auto random = motility_random(1e6);
    std::vector<gpu_motility_output> results;
    run_cells_distribution(field.get(), inputs, results, random);
    ASSERT_EQ(results.size(), cell_count);
    double mean_dot = 0.0;
    for (const auto& result : results)
    {
        ASSERT_TRUE(result.redrawn);
        mean_dot += double(result.bias_direction[2]);
        double direction_squared = 0.0;
        for (int axis = 0; axis < 3; ++axis)
        {
            direction_squared += double(result.bias_direction[axis]) * result.bias_direction[axis];
            EXPECT_EQ(result.velocity[axis], real(speed) * result.bias_direction[axis]);
        }
        EXPECT_NEAR(std::sqrt(direction_squared), 1.0, 1e-4);
    }
    EXPECT_NEAR(mean_dot / double(cell_count), 1.0 / std::tanh(1.25) - 1.0 / 1.25, 0.03);

    inputs[0].turn_concentration = 0.0;
    for (unsigned int id = 1; id < cell_count; ++id)
        inputs[id].turn_concentration = 0.0;
    run_cells_distribution(field.get(), inputs, results, random);
    ASSERT_EQ(results.size(), cell_count);
    mean_dot = 0.0;
    for (const auto& result : results)
    {
        ASSERT_TRUE(result.redrawn);
        mean_dot += double(result.bias_direction[2]);
    }
    EXPECT_NEAR(mean_dot / double(cell_count), 0.0, 0.03);
}

TEST(TemporalChemotaxis, TwiddlePausesMotionUntilExpiry)
{
    // With twiddle_time > 0 a tumble event enters a twiddle: velocity
    // is zero and a positive remaining time is drawn. While remaining
    // exceeds dt the heading holds and the remaining time counts down;
    // once it expires the cell redraws with full speed. With
    // twiddle_time == 0 the event redraws immediately (existing
    // behaviour, covered by the other tests).
    const auto field = make_field(1.0);
    auto input = temporal_input(1.0, 2.0, 2.0, 0.5, 12.0, 0);
    input.bias_direction[0] = 0.0;
    input.bias_direction[1] = 0.0;
    input.bias_direction[2] = 1.0;
    input.twiddle_time = 1.0;
    std::vector<gpu_motility_output> results(1);
    gpu_compute_motility(field.get(), spacing, {input}, {}, results, motility_random(1e6));
    ASSERT_EQ(results.size(), 1u);
    EXPECT_TRUE(results[0].redrawn);
    for (int axis = 0; axis < 3; ++axis)
    {
        EXPECT_EQ(double(results[0].velocity[axis]), 0.0);
        EXPECT_EQ(double(results[0].bias_direction[axis]), double(input.bias_direction[axis]));
    }
    EXPECT_GT(double(results[0].twiddle_remaining), 0.0);

    input.twiddle_remaining = 0.5;
    gpu_compute_motility(field.get(), spacing, {input}, {}, results, motility_random(0.1));
    EXPECT_TRUE(results[0].redrawn);
    EXPECT_NEAR(double(results[0].twiddle_remaining), 0.4, test_tolerance());
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_EQ(double(results[0].velocity[axis]), 0.0);

    input.twiddle_remaining = 0.05;
    gpu_compute_motility(field.get(), spacing, {input}, {}, results, motility_random(0.1));
    EXPECT_TRUE(results[0].redrawn);
    EXPECT_EQ(double(results[0].twiddle_remaining), 0.0);
    double speed = 0.0;
    for (int axis = 0; axis < 3; ++axis)
        speed += double(results[0].velocity[axis]) * double(results[0].velocity[axis]);
    EXPECT_NEAR(std::sqrt(speed), 12.0, 1e-4);
}

TEST(TemporalChemotaxis, PersistencePerCellKeepsSeededDrawOnRedraw)
{
    // At dt = 1e6 q = 1 and every cell redraws. With
    // persistence_per_cell the stored seeded draw must be kept
    // through the redraw; without it a fresh per-run draw is
    // taken from draws 6/7 of the same random stream.
    const auto field = make_field(1.0);
    auto input = temporal_input(1.0, 2.0, 2.0, 0.5, 12.0, 42);
    input.persistence_time_spread = 0.5;
    input.run_persistence = 2.0;
    input.persistence_per_cell = true;
    std::vector<gpu_motility_output> per_cell;
    run_cells(field.get(), {input}, per_cell, 1e6);
    ASSERT_EQ(per_cell.size(), 1u);
    EXPECT_TRUE(per_cell[0].redrawn);
    EXPECT_EQ(double(per_cell[0].persistence), 2.0);

    input.persistence_per_cell = false;
    std::vector<gpu_motility_output> per_run;
    run_cells(field.get(), {input}, per_run, 1e6);
    ASSERT_EQ(per_run.size(), 1u);
    EXPECT_TRUE(per_run[0].redrawn);
    const real expected = temporal_chemotaxis_persistence_draw(
        primitives::cell_random(seed, step, 42, 1, 6), primitives::cell_random(seed, step, 42, 1, 7), 1.0, 0.5);
    EXPECT_EQ(per_run[0].persistence, expected);
    EXPECT_NE(double(per_run[0].persistence), 2.0);
}

TEST(TemporalChemotaxis, PersistenceDrawDisabledIsBase)
{
    // A zero (or negative) spread, or a degenerate uniform, returns
    // the base persistence exactly: disabled behavior is unchanged.
    EXPECT_EQ(double(temporal_chemotaxis_persistence_draw(0.25, 0.75, 1.5, 0.0)), 1.5);
    EXPECT_EQ(double(temporal_chemotaxis_persistence_draw(0.25, 0.75, 1.5, -0.5)), 1.5);
    EXPECT_EQ(double(temporal_chemotaxis_persistence_draw(0.0, 0.5, 1.5, 0.5)), 1.5);
    EXPECT_EQ(double(temporal_chemotaxis_persistence_draw(1.0, 0.5, 1.5, 0.5)), 1.5);
    EXPECT_EQ(double(temporal_chemotaxis_persistence_draw(0.5, 1.0, 1.5, 0.5)), 1.5);
}

TEST(TemporalChemotaxis, PersistenceDrawIsMeanPreservingLognormal)
{
    // Sample the Box-Muller draw over a deterministic uniform grid:
    // the sample mean must match the base (mean preservation) and the
    // sample coefficient of variation must match the requested CV.
    constexpr double base = 1.5;
    constexpr double cv = 0.5;
    double sum = 0.0;
    double sumsq = 0.0;
    std::size_t count = 0;
    for (unsigned int i = 0; i < 200; ++i)
    {
        for (unsigned int j = 0; j < 200; ++j)
        {
            const double u1 = (i + 0.5) / 200.0;
            const double u2 = (j + 0.5) / 200.0;
            const double draw = double(temporal_chemotaxis_persistence_draw(real(u1), real(u2), real(base), real(cv)));
            sum += draw;
            sumsq += draw * draw;
            ++count;
        }
    }
    const double mean = sum / double(count);
    const double variance = sumsq / double(count) - mean * mean;
    const double sample_cv = std::sqrt(variance) / mean;
    EXPECT_NEAR(mean, base, 0.02);
    EXPECT_NEAR(sample_cv, cv, 0.02);
    // Every draw is strictly positive (lognormal support).
    EXPECT_GT(double(temporal_chemotaxis_persistence_draw(0.999, 0.25, real(base), real(cv))), 0.0);
}

TEST(TemporalChemotaxis, DisabledTemporalModePreservesLegacyBehavior)
{
    constexpr unsigned int cell_count = 4096;
    constexpr double speed = 12.0;
    const auto field = make_field(1.0);
    const auto make_legacy = [](std::uint64_t id) {
        gpu_motility_input input{};
        input.mode = gpu_motility_bias::none;
        input.voxel = 0;
        input.substrate = 0;
        input.temporal = false;
        input.speed = speed;
        input.draw.persistence_time = 1.0;
        input.draw.cell_id = id;
        input.draw.restrict_to_2D = false;
        return input;
    };

    std::vector<gpu_motility_input> legacy(cell_count), disabled(cell_count);
    for (unsigned int id = 0; id < cell_count; ++id)
    {
        legacy[id] = make_legacy(id);
        disabled[id] = legacy[id];
        disabled[id].temporal = false;
        disabled[id].half_saturation = 1.0;
        disabled[id].adaptation_time = 2.0;
        disabled[id].tumble_response = 2.0;
        disabled[id].initial_adaptation = 0.25;
        disabled[id].adaptation = 0.75;
    }

    std::vector<gpu_motility_output> legacy_results, disabled_results;
    run_cells(field.get(), legacy, legacy_results, 0.25);
    run_cells(field.get(), disabled, disabled_results, 0.25);
    ASSERT_EQ(legacy_results.size(), cell_count);
    ASSERT_EQ(disabled_results.size(), cell_count);
    for (unsigned int id = 0; id < cell_count; ++id)
    {
        // Legacy redraw is the first-order hazard dt / persistence_time.
        const bool expected_redrawn = BioFVM::primitives::event_occurs(
            real(0.25) / real(1.0), seed, step, legacy[id].draw.cell_id, 1, 0);
        EXPECT_EQ(legacy_results[id].redrawn, expected_redrawn);
        EXPECT_EQ(disabled_results[id].redrawn, legacy_results[id].redrawn);
        // Legacy mode does not write the adaptation field; only require that
        // disabled temporal parameters leave it equal to the legacy result.
        EXPECT_EQ(std::memcmp(&disabled_results[id].adaptation, &legacy_results[id].adaptation,
                              sizeof(real)), 0);
        EXPECT_EQ(std::memcmp(disabled_results[id].velocity, legacy_results[id].velocity,
                              sizeof(legacy_results[id].velocity)), 0);
        EXPECT_EQ(std::memcmp(disabled_results[id].bias_direction, legacy_results[id].bias_direction,
                              sizeof(legacy_results[id].bias_direction)), 0);
    }

    // The deterministic (non-random) legacy direction path is also unchanged.
    gpu_motility_input deterministic{};
    deterministic.mode = gpu_motility_bias::none;
    deterministic.speed = speed;
    deterministic.random_direction[0] = real(3.0);
    deterministic.random_direction[1] = real(4.0);
    deterministic.random_direction[2] = real(0.0);
    gpu_motility_input deterministic_disabled = deterministic;
    deterministic_disabled.half_saturation = 1.0;
    deterministic_disabled.adaptation_time = 2.0;
    deterministic_disabled.tumble_response = 2.0;
    deterministic_disabled.initial_adaptation = 0.5;
    deterministic_disabled.adaptation = 0.5;
    std::vector<gpu_motility_output> deterministic_results, deterministic_disabled_results;
    gpu_motility_random random_disabled{};
    random_disabled.dt = 0.25;
    gpu_compute_motility(field.get(), spacing, {deterministic}, {}, deterministic_results, random_disabled);
    gpu_compute_motility(field.get(), spacing, {deterministic_disabled}, {}, deterministic_disabled_results,
                         random_disabled);
    ASSERT_EQ(deterministic_results.size(), 1u);
    ASSERT_EQ(deterministic_disabled_results.size(), 1u);
    const auto& legacy_deterministic = deterministic_results[0];
    const auto& disabled_deterministic = deterministic_disabled_results[0];
    EXPECT_TRUE(legacy_deterministic.redrawn);
    EXPECT_TRUE(disabled_deterministic.redrawn);
    EXPECT_EQ(std::memcmp(&disabled_deterministic.adaptation, &legacy_deterministic.adaptation,
                          sizeof(real)), 0);
    const double component_tolerance = sizeof(real) == sizeof(float) ? 1e-4 : 1e-9;
    EXPECT_NEAR(double(legacy_deterministic.velocity[0]), 0.6 * speed, component_tolerance);
    EXPECT_NEAR(double(legacy_deterministic.velocity[1]), 0.8 * speed, component_tolerance);
    EXPECT_NEAR(double(legacy_deterministic.velocity[2]), 0.0, component_tolerance);
    EXPECT_EQ(std::memcmp(disabled_deterministic.velocity, legacy_deterministic.velocity,
                          sizeof(legacy_deterministic.velocity)), 0);
}
