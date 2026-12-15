#include "cuda/batches.h"
#include "cuda/rule_program.h"
#include "numerics/vector_math.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using namespace BioFVM;

using Field = std::unique_ptr<batch_field, decltype(&batch_field_free)>;

static double precision_tolerance(double scale, double operation_count = 16.0)
{
    if constexpr (sizeof(real) == sizeof(float))
        return operation_count * std::numeric_limits<float>::epsilon() * std::max(1.0, std::abs(scale));
    return 1e-12;
}

static double gradient_tolerance(const std::vector<double>& field, double minimum_spacing)
{
    double maximum = 0.0;
    for (const auto value : field)
        maximum = std::max(maximum, std::abs(value));
    const auto input_rounding = 2.0 * std::numeric_limits<real>::epsilon() * maximum / minimum_spacing;
    return std::max(precision_tolerance(1.0, 32.0), input_rounding);
}

static bool near_position(coordinate value, double expected)
{
    if constexpr (sizeof(real) == sizeof(float))
        return std::abs(local_um(value) - expected) <= 5.0e-6;
    return local_um(value) == expected;
}

static Field create_field(unsigned int nx, unsigned int ny, unsigned int nz, unsigned int substrates)
{
    gpu_solver_params params;
    params.nx = nx;
    params.ny = ny;
    params.nz = nz;
    params.nv = nx * ny * nz;
    params.ns = substrates;
    return Field(batch_field_alloc(params), batch_field_free);
}

static int test_cuda_allocation_failure_recovery()
{
    if (!gpu_backend_is_cuda())
        return 0;

    gpu_solver_params impossible;
    impossible.nx = 1;
    impossible.ny = 1;
    impossible.nz = 1;
    impossible.ns = 256;
    impossible.nv = std::numeric_limits<unsigned int>::max();
    bool allocation_failed = false;
    try
    {
        std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(impossible), batch_field_free);
    }
    catch (const std::runtime_error& error)
    {
        allocation_failed = std::string(error.what()).find("cudaMalloc") != std::string::npos;
    }
    if (!allocation_failed)
    {
        std::fprintf(stderr, "A multi-terabyte CUDA field allocation did not fail with an allocation diagnostic\n");
        return 1;
    }

    gpu_solver_params small;
    small.nx = 2;
    small.ny = 2;
    small.nz = 2;
    small.ns = 1;
    small.nv = 8;
    std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(small), batch_field_free);
    batch_fill_field(field.get(), {3.0});
    std::array<double, 8> result{};
    batch_download(field.get(), result.data());
    if (!std::all_of(result.begin(), result.end(), [](double value) { return value == 3.0; }))
        return 1;
    std::puts("[CUDA allocation failure recovery] PASS");
    return 0;
}

static int test_ordered_secretion()
{
    const auto field = create_field(2, 1, 1, 1);
    const auto apply = [&](const gpu_secretion_batch& batch, bool layout_changed) {
        gpu_apply_secretion(field.get(), batch, layout_changed);
        std::array<double, 2> values{};
        batch_download(field.get(), values.data());
        return values;
    };

    batch_fill_field(field.get(), {2.0});
    gpu_secretion_batch batch;
    batch.keys = {gpu_secretion_key(0, 0), gpu_secretion_key(0, 1)};
    batch.temp1 = {4.0, 0.0};
    batch.temp2 = {2.0, 4.0};
    batch.temp_export2 = {1.0, 0.5};
    batch.has_export = true;
    bool ok = apply(batch, true) == std::array{1.5, 2.0};

    // A coefficient update keeps the original order and voxel membership.
    batch.temp1[0] = 2.5;
    batch.updated_rows = {1, 0};
    ok &= apply(batch, false) == std::array{1.25, 2.0};
    batch.has_export = false;
    batch.updated_rows.clear();
    ok &= apply(batch, false) == std::array{0.46875, 2.0};

    std::puts(ok ? "[Ordered secretion and coefficient updates] PASS" :
                   "[Ordered secretion and coefficient updates] FAIL");
    return ok ? 0 : 1;
}

static constexpr gpu_gradient_spacing gradient_spacing{2.0, 3.0, 4.0};
static constexpr unsigned int gradient_nx = 4, gradient_ny = 3, gradient_nz = 5;
static constexpr unsigned int gradient_voxels = gradient_nx * gradient_ny * gradient_nz;
static constexpr unsigned int gradient_interior = (gradient_ny + 1) * gradient_nx + 1;
using Gradient = std::array<double, 3>;

template<std::size_t N>
static std::vector<double> linear_field(const std::array<Gradient, N>& gradients)
{
    std::vector<double> values(N * gradient_voxels);
    for (std::size_t s = 0; s < N; ++s)
        for (unsigned int voxel = 0; voxel < gradient_voxels; ++voxel)
        {
            const auto x = (voxel % gradient_nx + 0.5) * gradient_spacing.dx;
            const auto y = (voxel / gradient_nx % gradient_ny + 0.5) * gradient_spacing.dy;
            const auto z = (voxel / (gradient_nx * gradient_ny) + 0.5) * gradient_spacing.dz;
            const auto& gradient = gradients[s];
            values[s * gradient_voxels + voxel] = gradient[0] * x + gradient[1] * y + gradient[2] * z;
        }
    return values;
}

static int test_sparse_gradients()
{
    const auto field = create_field(gradient_nx, gradient_ny, gradient_nz, 2);
    const std::array gradients{Gradient{2, -3, 4}, Gradient{4, -6, 8}};
    const auto original = linear_field(gradients);
    batch_upload(field.get(), original.data());

    const std::vector<unsigned int> probes{0, gradient_interior, gradient_voxels - 1};
    std::vector<real> values;
    gpu_capture_gradients(field.get(), gradient_spacing, probes, values);
    std::vector<real> expected;
    for (std::size_t i = 0; i < probes.size(); ++i)
        for (const auto& gradient : gradients)
            expected.insert(expected.end(), gradient.begin(), gradient.end());
    const auto tolerance = gradient_tolerance(original, gradient_spacing.dx);
    bool ok = values.size() == expected.size() && batch_field_telemetry(field.get()).downloads == 0;
    for (std::size_t i = 0; i < values.size(); ++i)
        ok &= std::abs(values[i] - expected[i]) <= tolerance;

    batch_fill_field(field.get(), {0.0, 0.0});
    std::vector<real> captured(original.size());
    gpu_download_gradient_snapshot(field.get(), captured.data());
    for (std::size_t i = 0; i < captured.size(); ++i)
        ok &= std::abs(captured[i] - original[i]) <= precision_tolerance(original[i], 1.0);
    std::puts(ok ? "[Sparse gradients and previous-epoch snapshot] PASS" :
                   "[Sparse gradients and previous-epoch snapshot] FAIL");
    return ok ? 0 : 1;
}

static int test_motility()
{
    const std::array gradients{Gradient{2, -3, 4}, Gradient{0, 4, 3},
                               Gradient{0, 0, 0}, Gradient{1, 0, 0}};
    const auto field = create_field(gradient_nx, gradient_ny, gradient_nz, gradients.size());
    const auto values = linear_field(gradients);
    const auto tolerance = gradient_tolerance(values, gradient_spacing.dx);
    batch_upload(field.get(), values.data());
    std::vector<real> sampled;
    gpu_capture_gradients(field.get(), gradient_spacing, {}, sampled);

    std::vector<gpu_motility_input> inputs(5);
    inputs[0].mode = gpu_motility_bias::none;
    inputs[0].bias_direction[0] = 1.0;
    inputs[1].mode = gpu_motility_bias::single;
    inputs[1].substrate = 1;
    inputs[1].direction = -1.0;
    inputs[2].mode = gpu_motility_bias::weighted;
    inputs[3].mode = gpu_motility_bias::normalized_weighted;
    inputs[4].mode = gpu_motility_bias::single;
    inputs[4].substrate = 2;
    inputs[4].direction = 1.0;
    const std::vector<real> weights{0, 0.25, -2.0, 1.0, 3.0};
    for (std::size_t i = 0; i < inputs.size(); ++i)
    {
        auto& input = inputs[i];
        input.voxel = i % 2 ? gradient_voxels - 1 : gradient_interior;
        input.weight_offset = 1;
        input.weight_count = gradients.size();
        input.random_direction[1] = 1.0;
        input.bias = i == 4 ? 1.0 : 0.6;
        input.speed = 2.5;
    }
    const auto downloads = batch_field_telemetry(field.get()).downloads;
    const auto snapshots = gpu_batch_telemetry(field.get()).gradient_snapshot_downloads;
    const auto updates = gpu_batch_telemetry(field.get()).motility_updates;
    std::vector<gpu_motility_output> results;
    gpu_compute_motility(field.get(), gradient_spacing, inputs, weights, results);
    bool ok = results.size() == inputs.size() && batch_field_telemetry(field.get()).downloads == downloads &&
              gpu_batch_telemetry(field.get()).gradient_snapshot_downloads == snapshots &&
              gpu_batch_telemetry(field.get()).motility_updates == updates + (gpu_backend_is_cuda() ? inputs.size() : 0);
    if (!ok)
        return 1;

    for (std::size_t i = 0; i < inputs.size(); ++i)
    {
        const auto& input = inputs[i];
        std::array<double, 3> bias{};
        if (input.mode == gpu_motility_bias::none)
            bias[0] = 1.0;
        else if (input.mode == gpu_motility_bias::single)
        {
            bias = gradients[input.substrate];
            BioFVM::operator*=(bias, input.direction);
            normalize(&bias);
        }
        else
        {
            for (std::size_t s = 0; s < gradients.size(); ++s)
            {
                auto gradient = gradients[s];
                if (input.mode == gpu_motility_bias::normalized_weighted)
                    normalize(&gradient);
                axpy(&bias, weights[input.weight_offset + s], gradient);
            }
            normalize(&bias);
        }
        auto velocity = bias;
        BioFVM::operator*=(velocity, input.bias);
        axpy(&velocity, 1.0 - input.bias, std::array<double, 3>{{0, 1, 0}});
        normalize(&velocity);
        BioFVM::operator*=(velocity, input.speed);
        for (int axis = 0; axis < 3; ++axis)
        {
            ok &= std::abs(results[i].bias_direction[axis] - bias[axis]) <= tolerance;
            ok &= std::abs(results[i].velocity[axis] - velocity[axis]) <= tolerance;
        }
    }
    gpu_compute_motility(field.get(), gradient_spacing, {}, {}, results);
    ok &= results.empty();
    std::printf("[Motility modes against CPU operations] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_motion_integration()
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = 2;
    params.nv = 8;
    params.ns = 1;
    const std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(params), batch_field_free);
    const gpu_motion_grid mechanics{{0, 0, 0}, {4, 4, 4}, {2, 2, 2}, {2, 2, 2}};
    const gpu_motion_grid diffusion{{0, 0, 0}, {4, 4, 4}, {1, 1, 1}, {4, 4, 4}};
    const gpu_motion_step step{mechanics, diffusion, 0.75, -0.25};
    std::vector<gpu_motion_row> rows{
        {{1.5, 1.5, 1.5}, {1, 0, 0}, {1, 0, 0}, -1, -1},
        {{3.5, 3.5, 3.5}, {1, 1, 1}, {1, 1, 1}, -1, -1},
        {{3.75, 1, 1}, {1, 0, 0}, {0, 0, 0}, -1, -1}
    };
    const auto count = gpu_batch_telemetry(field.get()).motion_updates;
    gpu_integrate_motion(field.get(), step, rows);
    const bool ok = rows[0].position[0] == 2.0 && rows[0].mechanics_voxel == 1 && rows[0].diffusion_voxel == 22 &&
                    rows[1].position[0] == 4.0 && rows[1].mechanics_voxel == 7 && rows[1].diffusion_voxel == 63 &&
                    rows[2].position[0] == 4.5 && rows[2].mechanics_voxel == -1 && rows[2].diffusion_voxel == -1 &&
                    gpu_batch_telemetry(field.get()).motion_updates - count == (gpu_backend_is_cuda() ? rows.size() : 0);
    std::printf("[Motion integration and independent voxel grids] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_pair_forces()
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = 4;
    params.nv = 64;
    params.ns = 1;
    const std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(params), batch_field_free);
    const std::unique_ptr<batch_field, decltype(&batch_field_free)> other(batch_field_alloc(params), batch_field_free);
    const std::vector<double> field_values(params.nv, 0.0);
    batch_upload(other.get(), field_values.data());
    const bool counters_are_per_field =
        batch_field_telemetry(field.get()).uploads == 0 &&
        batch_field_telemetry(other.get()).uploads == 1;
    std::printf("[CUDA telemetry belongs to its field] %s\n", counters_are_per_field ? "PASS" : "FAIL");
    if (!counters_are_per_field)
        return 1;

    gpu_pair_batch batch;
    batch.types = 1;
    batch.affinities = {0};
    batch.voxel_reach = {2, 2};
    batch.membership = std::make_shared<gpu_pair_membership>(gpu_pair_membership{{0, 2, 3}, {2, 0, 1}});
    batch.topology = std::make_shared<gpu_pair_topology>(gpu_pair_topology{{0, 2, 4}, {0, 1, 1, 0}, {{{1, 1, 1}}, {{3, 1, 1}}}});
    batch.positions = {{{1, 1, 1}, 0, 21}, {{2, 1, 1}, 1, 22}, {{1.5, 1, 1}, 0, 21}};
    batch.cells = {
        {{}, {}, 1, 2, 1, 0, 0, true, false, 10},
        {{}, {}, 1, 2, 1, 0, 0, false, false, 11},
        {{}, {}, 1, 2, 1, 0, 0, true, false, 12}
    };
    const auto calls = gpu_batch_telemetry(field.get()).pair_forces;
    const auto initial_bytes = gpu_batch_telemetry(field.get()).pair_bytes;
    gpu_compute_pair_forces(field.get(), batch);
    const auto initial_upload = gpu_batch_telemetry(field.get()).pair_bytes - initial_bytes;
    const auto& result = batch.results[0];
    const bool ok = result.velocity[0] == -0.8125 && result.displacement[0] == -1.0 &&
                    std::abs(result.pressure - 0.8125 / 0.027288820670331) <=
                        precision_tolerance(0.8125 / 0.027288820670331) &&
                    batch.results[1].contacts == 0 &&
                    batch.contact_offsets == std::vector<unsigned int>({0, 2, 2, 4}) &&
                    batch.contact_cells == std::vector<unsigned int>({2, 1, 0, 1}) &&
                    gpu_batch_telemetry(field.get()).pair_forces - calls == (gpu_backend_is_cuda() ? batch.cells.size() : 0);
    std::printf("[Pair forces, pressure and ordered contacts] %s\n", ok ? "PASS" : "FAIL");

    const auto before_reuse = gpu_batch_telemetry(field.get()).pair_bytes;
    gpu_compute_pair_forces(field.get(), batch);
    const auto reusable_bytes = (batch.topology->offsets.size() + batch.topology->voxels.size() +
                                 batch.membership->offsets.size() + batch.membership->cells.size()) *
        sizeof(unsigned int) + batch.topology->centers.size() * sizeof(gpu_pair_voxel_center);
    const bool layout_ok = initial_upload - (gpu_batch_telemetry(field.get()).pair_bytes - before_reuse) ==
                           (gpu_backend_is_cuda() ? reusable_bytes : 0);
    std::printf("[Unchanged mechanics layout is reused] %s\n", layout_ok ? "PASS" : "FAIL");

    const gpu_motion_grid mechanics{{0, 0, 0}, {4, 4, 4}, {2, 2, 2}, {2, 2, 2}};
    const gpu_motion_grid diffusion{{0, 0, 0}, {4, 4, 4}, {1, 1, 1}, {4, 4, 4}};
    const gpu_motion_step step{mechanics, diffusion, 0.5, -0.25};
    batch.motion_inputs = {{{1, 0, 0}, {0.125, 0, 0}}, {{}, {99, 0, 0}}, {{}, {}}};
    const auto shared_bytes = gpu_batch_telemetry(field.get()).shared_motion_bytes;
    gpu_integrate_pair_motion(field.get(), step, batch);
    const auto& moved = batch.motion_outputs[0];
    const auto expected_bytes = batch.cells.size() *
        (sizeof(gpu_pair_motion_input) + sizeof(gpu_cell_location));
    const bool shared_ok = near_position(moved.position[0], 0.40625) &&
        moved.mechanics_voxel == 0 && moved.diffusion_voxel == 20 &&
        near_position(batch.motion_outputs[1].position[0], 2.0) &&
        gpu_batch_telemetry(field.get()).shared_motion_bytes - shared_bytes == (gpu_backend_is_cuda() ? expected_bytes : 0);
    std::printf("[Motion reuses pair inputs and forces on the device] %s\n", shared_ok ? "PASS" : "FAIL");

    gpu_secretion_batch secretion;
    for (std::size_t row = 0; row < batch.motion_outputs.size(); ++row)
        secretion.keys.push_back(gpu_secretion_key(batch.motion_outputs[row].diffusion_voxel,
                                                  static_cast<unsigned int>(row)));
    secretion.temp1 = {1, 4, 16};
    secretion.temp2 = {2, 2, 2};
    secretion.updated_rows.resize(secretion.keys.size(), 0);
    const std::vector<double> empty_field(params.nv, 0.0);
    std::vector<double> actual_field(params.nv);
    const auto check_secretion = [&](bool from_motion, std::size_t expected_upload) {
        batch_upload(field.get(), empty_field.data());
        const auto previous = gpu_batch_telemetry(field.get()).secretion_motion_rebuilds;
        const auto bytes = gpu_batch_telemetry(field.get()).secretion_bytes;
        gpu_apply_secretion(field.get(), secretion, true, &batch);
        batch_download(field.get(), actual_field.data());
        auto expected = empty_field;
        for (std::size_t row = 0; row < secretion.keys.size(); ++row)
        {
            auto& value = expected[secretion.keys[row] >> 32];
            value = (value + secretion.temp1[row]) / secretion.temp2[row];
        }
        bool values_match = expected.size() == actual_field.size();
        for (std::size_t i = 0; i < expected.size(); ++i)
            values_match &= std::abs(expected[i] - actual_field[i]) <= precision_tolerance(expected[i]);
        return values_match && gpu_batch_telemetry(field.get()).secretion_motion_rebuilds - previous == from_motion &&
            gpu_batch_telemetry(field.get()).secretion_bytes - bytes == (gpu_backend_is_cuda() ? expected_upload : 0);
    };
    const auto full_key_bytes = secretion.keys.size() * sizeof(std::uint64_t);
    const bool motion_secretion_ok = check_secretion(true, 2 * secretion.keys.size() * sizeof(real));
    const auto predicted_key = secretion.keys[0];
    secretion.keys[0] = gpu_secretion_key(secretion.keys[1] >> 32, 0);
    const bool edited_secretion_ok = check_secretion(false, full_key_bytes);
    secretion.keys[0] = predicted_key;

    const auto before_reconcile = gpu_batch_telemetry(field.get()).pair_bytes;
    gpu_compute_pair_forces(field.get(), batch);
    const auto reconciled_bytes = gpu_batch_telemetry(field.get()).pair_bytes - before_reconcile;
    const bool positions_ok = batch.results[0].velocity[0] == -0.8125 &&
        initial_upload - reconciled_bytes ==
            (gpu_backend_is_cuda() ? reusable_bytes + 2 * sizeof(gpu_cell_location) : 0);
    std::printf("[Resident positions patch only changed rows] %s\n", positions_ok ? "PASS" : "FAIL");
    const bool stale_secretion_ok = check_secretion(false, full_key_bytes);
    const bool handoff_ok = motion_secretion_ok && edited_secretion_ok && stale_secretion_ok;
    std::printf("[Secretion builds keys from resident motion and rejects edited or stale rows] %s\n",
                handoff_ok ? "PASS" : "FAIL");

    batch.affinities = {1.0};
    for (auto& cell : batch.cells)
        cell.adhesion = 1.0;
    const bool shared_default = batch.append_affinity_override(0, {1.0}) && batch.affinity_overrides.empty();
    const bool override_added = batch.append_affinity_override(1, {0.0}) &&
                                batch.affinities == std::vector<real>({1.0, 0.0});
    gpu_compute_pair_forces(field.get(), batch);
    // Cell 0 is attracted to cell 2. Cell 1 shares its type but disables its own affinity.
    const bool affinity_ok = shared_default && override_added &&
                             batch.results[0].velocity[0] == -0.046875 &&
                             batch.contact_cells == std::vector<unsigned int>({2, 1, 0, 1});
    std::printf("[Shared type affinities and per-cell overrides] %s\n", affinity_ok ? "PASS" : "FAIL");

    gpu_spring_batch springs;
    springs.elasticity = {2, 2, 2};
    springs.offsets = {0, 2, 2, 3};
    springs.targets = {1, 2, 0};
    gpu_apply_pair_springs(field.get(), batch, springs);
    gpu_integrate_pair_motion(field.get(), step, batch);
    const bool springs_ok = batch.velocity_includes_motility && springs.velocities[0].components[0] == 1.078125 &&
                            springs.velocities[1].components[0] == 0.0 &&
                            near_position(batch.motion_outputs[0].position[0], 1.2890625);
    std::printf("[Ordered springs share device pair data with motion] %s\n", springs_ok ? "PASS" : "FAIL");

    batch.domain = {{-4, -4, -4}, {4, 4, 4}, {8, 8, 8}, {1, 1, 1}};
    batch.positions = {{{3.75, 0, 0}}};
    batch.cells = {{{}, {}, 1, 2, 1, 0, 0, true, true, 10}};
    batch.voxel_reach = {2};
    batch.membership = std::make_shared<gpu_pair_membership>(gpu_pair_membership{{0, 1}, {0}});
    batch.topology = std::make_shared<gpu_pair_topology>(gpu_pair_topology{{0, 1}, {0}, {{{0, 0, 0}}}});
    batch.affinities = {0};
    batch.affinity_overrides.clear();
    gpu_compute_pair_forces(field.get(), batch);
    const auto face_ok = batch.results[0].velocity[0] == -56.25 && batch.results[0].velocity[1] == 0;
    batch.positions[0].position[1] = batch.positions[0].position[2] = 3.75;
    gpu_compute_pair_forces(field.get(), batch);
    const auto diagonal = -56.25 / std::sqrt(3.0);
    const auto diagonal_tolerance = precision_tolerance(56.25, 8.0);
    const auto diagonal_ok = std::abs(batch.results[0].velocity[0] - diagonal) <= diagonal_tolerance &&
                             std::abs(batch.results[0].velocity[2] - diagonal) <= diagonal_tolerance;
    const auto clear_of_wall = [&](real x) {
        batch.positions[0].position[0] = x;
        batch.positions[0].position[1] = batch.positions[0].position[2] = 0;
        gpu_compute_pair_forces(field.get(), batch);
        const auto& velocity = batch.results[0].velocity;
        return velocity[0] == 0 && velocity[1] == 0 && velocity[2] == 0;
    };
    const bool wall_ok = face_ok && diagonal_ok && clear_of_wall(3) && clear_of_wall(1);
    std::printf("[Domain wall face, diagonal, cutoff and interior] %s\n", wall_ok ? "PASS" : "FAIL");

    batch.domain.dimension = spatial_dimension::plane_xy;
    batch.domain.minimum[2] = -0.125;
    batch.domain.maximum[2] = 0.125;
    const bool planar_interior = clear_of_wall(1);
    batch.positions[0].position[0] = 3.75;
    gpu_compute_pair_forces(field.get(), batch);
    const auto& planar_velocity = batch.results[0].velocity;
    const bool planar_wall_ok = planar_interior && planar_velocity[0] == -56.25 &&
                                planar_velocity[1] == 0 && planar_velocity[2] == 0;
    std::printf("[Planar wall ignores Z faces] %s\n", planar_wall_ok ? "PASS" : "FAIL");

    // World bounds are [10, 18] on X and [8, 16] on Y.
    batch.domain.frame.origin[0] = 14;
    batch.domain.frame.origin[1] = 12;
    const auto check_planar_wall = [&](real x, real y, real vx, real vy) {
        batch.positions[0].position[0] = x;
        batch.positions[0].position[1] = y;
        gpu_compute_pair_forces(field.get(), batch);
        const auto& velocity = batch.results[0].velocity;
        return std::abs(velocity[0] - vx) <= diagonal_tolerance &&
               std::abs(velocity[1] - vy) <= diagonal_tolerance && velocity[2] == 0;
    };
    const real corner = 56.25 / std::sqrt(2.0);
    const bool shifted_wall_ok = check_planar_wall(-3.75, -1.75, 56.25, 0) &&
                                 check_planar_wall(-3.75, 3.5, 56.25, 0) &&
                                 check_planar_wall(-3.75, -3.75, corner, corner) &&
                                 check_planar_wall(-3.75, 3.75, corner, -corner) &&
                                 check_planar_wall(3.75, -3.75, -corner, corner) &&
                                 check_planar_wall(3.75, 3.75, -corner, -corner);
    std::printf("[Planar wall points inward at shifted faces and corners] %s\n",
                shifted_wall_ok ? "PASS" : "FAIL");

    batch.domain.dimension = spatial_dimension::space_xyz;
    batch.domain.minimum[2] = -4;
    batch.domain.maximum[2] = 4;
    batch.domain.frame.origin[2] = 10;
    const auto check_3d_wall = [&](real x, real y, real z, real vx, real vy, real vz) {
        batch.positions[0].position[0] = x;
        batch.positions[0].position[1] = y;
        batch.positions[0].position[2] = z;
        gpu_compute_pair_forces(field.get(), batch);
        const auto& velocity = batch.results[0].velocity;
        return std::abs(velocity[0] - vx) <= diagonal_tolerance &&
               std::abs(velocity[1] - vy) <= diagonal_tolerance &&
               std::abs(velocity[2] - vz) <= diagonal_tolerance;
    };
    const real edge_force = 56.25 / std::sqrt(2.0);
    const real corner_force_3d = 56.25 / std::sqrt(3.0);
    const bool shifted_3d_wall_ok =
        check_3d_wall(3.75, 3.75, 3.75, -corner_force_3d, -corner_force_3d, -corner_force_3d) &&
        check_3d_wall(3.75, -3.75, 0, -edge_force, edge_force, 0) &&
        check_3d_wall(0, 2, 4, 0, 0, -100);
    batch.domain.minimum[0] = -0.5;
    batch.domain.maximum[0] = 0.5;
    const bool opposite_face_tie_ok = check_3d_wall(0, 0, 0, 0, 0, 0);
    batch.domain.minimum[0] = -4;
    batch.domain.maximum[0] = 4;
    const bool wall_3d_ok = shifted_3d_wall_ok && opposite_face_tie_ok;
    std::printf("[3D wall follows shifted physical faces, edges and corners] %s\n",
                wall_3d_ok ? "PASS" : "FAIL");
    return ok && layout_ok && shared_ok && positions_ok && handoff_ok && affinity_ok &&
               springs_ok && wall_ok && planar_wall_ok && shifted_wall_ok && wall_3d_ok ? 0 : 1;
}

static int test_density_rules()
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = 1;
    params.nv = 1;
    params.ns = 2;
    const std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(params), batch_field_free);
    const double density[]{1, 2};
    batch_upload(field.get(), density);
    gpu_rule_batch batch;
    batch.signals = {{1, 1, 1, 0, true, false}, {1, 2, 2, 1, false, true}};
    batch.rules = {{2, 0, 10, 0, 2}, {2, 0, 10, 0, 1}};
    batch.jobs = {{0, 0, false}, {0, 0, true}, {0, 1, true}};
    const auto count = gpu_batch_telemetry(field.get()).rule_evaluations;
    gpu_evaluate_rules(field.get(), batch);
    const bool ok = batch.values == std::vector<real>({3, 1, no_rule_result}) &&
                    gpu_batch_telemetry(field.get()).rule_evaluations - count == (gpu_backend_is_cuda() ? batch.jobs.size() : 0);
    std::printf("[Density rules with up/down regulation and dead-cell masks] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_mixed_rule_signals()
{
    const gpu_rule_signal signals[]{
        {2, 1, 1, 0, true, false, gpu_rule_input::pressure},
        {1, 1, 1, 0, false, false, gpu_rule_input::contact},
        {1, 1, 1, 0, true, true, gpu_rule_input::dead},
    };
    const gpu_rule rule{2, 0, 10, 0, 3};
    const auto run = [&](bool dead) {
        return evaluate_rule(signals, rule, dead, [dead](const gpu_rule_signal& input) {
            if (input.source == gpu_rule_input::pressure)
                return real(2);
            return input.source == gpu_rule_input::contact || dead ? real(1) : real(0);
        });
    };
    const bool ok = run(false) == real(3) && run(true) == real(6);
    std::printf("[Cell rules combine scaled signals and dead-cell masks] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_compiled_rule_rates()
{
    const rule_target cycle{resident_behavior::cycle_entry, 0};
    const rule_target attack{resident_behavior::attack, 1};
    const rule_target other_attack{resident_behavior::attack, 0};
    const rule_rate_layout layout{{0, 3, 3}, {{cycle.key(), 0}, {attack.key(), 1}, {attack.key(), 2}}};
    const auto index = layout.view();
    real values[]{2, 3, no_rule_result};
    const bool fallback = index.resolve(0, other_attack, values, 7.0) == 7.0 &&
                          index.resolve(1, attack, values, 7.0) == 7.0;
    const bool first = index.resolve(0, attack, values, 7.0) == 3.0;
    values[2] = 5;
    const bool last = index.resolve(0, attack, values, 7.0) == 5.0 &&
                      index.resolve(0, cycle, values, 7.0) == 2.0;
    const bool ok = fallback && first && last;
    std::printf("[Compiled rule rates preserve defaults and alias precedence] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_device_motility_randomness()
{
    const auto field = create_field(2, 2, 2, 1);
    batch_fill_field(field.get(), {0.0});
    std::vector<real> sampled;
    gpu_capture_gradients(field.get(), {2.0, 2.0, 2.0}, {}, sampled);

    constexpr unsigned int cells = 4096;
    std::vector<gpu_motility_input> inputs(cells);
    for (unsigned int id = 0; id < cells; ++id)
    {
        auto& input = inputs[id];
        input.mode = gpu_motility_bias::none;
        input.speed = 1.0;
        input.draw.persistence_time = 4.0;
        input.draw.cell_id = id;
        input.draw.restrict_to_2D = id % 2 == 0;
    }
    gpu_motility_random random;
    random.enabled = true;
    random.seed = 1729;
    random.step = 19;
    random.dt = 1.0;
    std::vector<gpu_motility_output> first, reordered, next;
    gpu_compute_motility(field.get(), {2.0, 2.0, 2.0}, inputs, {}, first, random);
    std::reverse(inputs.begin(), inputs.end());
    gpu_compute_motility(field.get(), {2.0, 2.0, 2.0}, inputs, {}, reordered, random);
    ++random.step;
    gpu_compute_motility(field.get(), {2.0, 2.0, 2.0}, inputs, {}, next, random);

    bool ok = true;
    unsigned int redrawn = 0, different = 0;
    for (unsigned int id = 0; id < cells; ++id)
    {
        const auto& forward = first[id];
        const auto& reverse = reordered[cells - id - 1];
        const auto& later = next[cells - id - 1];
        ok &= forward.redrawn == reverse.redrawn;
        different += forward.redrawn != later.redrawn;
        if (!forward.redrawn)
            continue;
        ++redrawn;
        double squared = 0.0;
        for (int axis = 0; axis < 3; ++axis)
        {
            ok &= forward.velocity[axis] == reverse.velocity[axis];
            squared += forward.velocity[axis] * forward.velocity[axis];
        }
        ok &= std::abs(squared - 1.0) <= precision_tolerance(1.0, 8.0);
        if (id % 2 == 0)
            ok &= forward.velocity[2] == 0.0;
    }
    ok &= redrawn > 900 && redrawn < 1150 && different > 1000;
    std::printf("[Counter-based motility draws survive reordering] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_standard_phenotype_update()
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = params.ns = params.nv = 1;
    const std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(params), batch_field_free);
    const std::vector<gpu_phenotype_input> inputs{
        {100, 20, 60, 8, 32, 0.25, 0.5, 10, 4, 0.2, 0.1, 0.25, 0.4, 2, 0.5, 0.2},
        {100, 20, 1, 8, 32, 0.25, 0, 10, 4, 10, 0, 0, 0, 2, 0, 0}
    };
    std::vector<gpu_phenotype_output> results;
    gpu_update_phenotype(field.get(), 0.5, inputs, results);
    const auto near = [](real a, double b) {
        return std::abs(a - b) <= precision_tolerance(b, 16.0);
    };
    const auto& grown = results[0];
    const auto& clamped = results[1];
    const bool ok = near(grown.fluid, 59) && near(grown.nuclear_fluid, 11.8) &&
                    near(grown.nuclear_solid, 8.1) && near(grown.cytoplasmic_solid, 33) &&
                    near(grown.total, 100.1) && near(grown.calcified, 0.4) &&
                    near(grown.damage, 2.25 / 1.1) &&
                    near(grown.surface_area, 3.0 * grown.total / grown.radius) &&
                    clamped.fluid == 0.0 && clamped.damage == 2.0;
    std::printf("[Standard phenotype volume, geometry and damage] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_lifecycle_decisions()
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = params.ns = params.nv = 1;
    const std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(params), batch_field_free);
    gpu_lifecycle_batch batch;
    batch.links = {{2.0, 0, false, false}, {0.4, 1, true, false}, {2.0, 1, false, true}};
    batch.deaths = {{2.0, 2.0, {0.0, 2, 3, false, false}}};
    batch.cells = {
        {100, 100, {0.0, 0, 1, true, false}, 1, 0, 0},
        {100, 100, {0.0, 0, 1, true, false}, 2, 0, 1},
        {210, 200, {0.0, 2, 3, false, false}, 3, 0, 0},
        {100, 100, {2.0, 1, 2, false, true}, 4, 0, 0}
    };
    gpu_evaluate_lifecycle(field.get(), 1.0, 1729, 3, batch);
    const auto& live = batch.results[0];
    const auto& swelling = batch.results[1];
    const auto& ruptured = batch.results[2];
    const auto& removed = batch.results[3];
    const bool ok = live.divide && live.death_model == -1 && live.destination == 0 && live.elapsed == 0.0 &&
                    swelling.death_model == 0 && swelling.destination == -1 && swelling.elapsed == 1.0 &&
                    ruptured.destination == 1 && ruptured.elapsed == 0.0 &&
                    removed.remove && removed.destination == -1 && removed.elapsed == 3.0;
    std::printf("[Device lifecycle decisions for division, rupture and removal] %s\n", ok ? "PASS" : "FAIL");

    gpu_transformation_batch transformations;
    transformations.cells = {{1, 0, 3}, {2, 3, 3}, {3, 3, 6}};
    transformations.rates = {-1, 2, 2, 2, 2, 2};
    gpu_evaluate_transformations(field.get(), 1.0, 1729, 3, transformations);
    const bool transforms_ok = transformations.targets == std::vector<int>({1, -1, 0});
    std::printf("[Device transformations preserve configured target order] %s\n", transforms_ok ? "PASS" : "FAIL");

    const std::vector<gpu_division_input> parents{
        {{0, 0, 1}, 4, 0, 7}, {{0, 0, 1}, 4, 1, 7}, {{0, 0, 1}, 4, 0, (gpu_cell_id{1} << 32) + 7}};
    std::vector<gpu_division_output> placements;
    gpu_compute_division_displacements(field.get(), 1729, 3, parents, placements);
    const auto& full = placements[0].displacement;
    const auto& planar = placements[1].displacement;
    const auto norm_squared = full[0] * full[0] + full[1] * full[1] + full[2] * full[2];
    const bool division_ok = full[0] != placements[2].displacement[0] &&
                             std::abs(norm_squared - 16.0) <= precision_tolerance(16.0, 16.0) &&
                             full[0] == planar[0] && full[1] == planar[1] && planar[2] == 0.0;
    std::printf("[Device daughter placement respects radius and polarity] %s\n", division_ok ? "PASS" : "FAIL");
    return ok && transforms_ok && division_ok ? 0 : 1;
}

static int test_interaction_claims()
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = params.ns = params.nv = 1;
    const std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(params), batch_field_free);
    gpu_pair_batch pair;
    pair.types = 1;
    pair.affinities = {1};
    pair.topology = std::make_shared<gpu_pair_topology>(gpu_pair_topology{{0, 1}, {0}, {{{1, 0, 0}}}});
    pair.membership = std::make_shared<gpu_pair_membership>(gpu_pair_membership{{0, 3}, {0, 1, 2}});
    pair.voxel_reach = {0.75};
    pair.positions = {{{0, 0, 0}}, {{1, 0, 0}}, {{2, 0, 0}}};
    pair.cells = {
        {{}, {}, 0.5, 0.75, 0, 0, 0, true, false, 99},
        {{}, {}, 0.5, 0.75, 0, 0, 0, false, false, 23},
        {{}, {}, 0.5, 0.75, 0, 0, 0, true, false, 42}
    };
    gpu_compute_pair_forces(field.get(), pair);
    gpu_interaction_batch batch;
    batch.types = 1;
    batch.cells = {
        {100, 0, 0, 0, 0, 99, 0, gpu_no_contact, gpu_contact_death::live, true},
        {100, 0, 0, 0, 0, 23, 0, gpu_no_contact, gpu_contact_death::live, false},
        {100, 2, 0, 0, 0, 42, 0, gpu_no_contact, gpu_contact_death::live, true}
    };
    batch.rates = {{0, 2, 2, 1}, {0, 0, 0, 1}, {2, 0, 0, 1}};
    gpu_resolve_interactions(field.get(), pair, batch, 1.0, 1729, 2);
    bool ok = batch.results[0].fuse == gpu_no_contact && batch.results[0].attack == 1 &&
              batch.results[0].stop_attack && batch.results[2].ingest == 1;
    // The larger ID has a smaller low word. It must still lose the claim.
    batch.cells[0].id = (gpu_cell_id{1} << 32) + 1;
    gpu_resolve_interactions(field.get(), pair, batch, 1.0, 1729, 2);
    ok &= batch.results[0].fuse == gpu_no_contact && batch.results[2].ingest == 1;
    batch.cells[2].id = (gpu_cell_id{1} << 63) + 1;
    batch.rates[0].phagocytosis = 2;
    gpu_resolve_interactions(field.get(), pair, batch, 1.0, 1729, 2);
    ok &= batch.results[0].ingest == 1 && batch.results[0].fuse == gpu_no_contact &&
          batch.results[2].ingest == gpu_no_contact;
    batch.rates[0].phagocytosis = 0;
    batch.cells[2].id = 42;
    batch.cells[1].death = gpu_contact_death::apoptotic;
    gpu_resolve_interactions(field.get(), pair, batch, 1.0, 1729, 2);
    ok &= batch.results[0].attack == gpu_no_contact && batch.results[0].fuse == gpu_no_contact &&
          batch.results[2].ingest == 1;
    std::printf("[Device contact claims resolve by stable cell ID] %s\n", ok ? "PASS" : "FAIL");

    gpu_attachment_batch springs;
    springs.rates = {{2, 2, true}, {2, 2, false}, {-1, -1, true}};
    springs.offsets = {0, 1, 1, 2};
    springs.targets = {1, 1};
    gpu_propose_attachments(field.get(), pair, springs, 1.0, 1729, 2);
    const bool spring_proposals = springs.attach == std::vector<unsigned char>({1, 0}) &&
                                  springs.detach == std::vector<unsigned char>({1, 0});
    std::printf("[Device attachment and detachment proposals] %s\n", spring_proposals ? "PASS" : "FAIL");
    ok &= spring_proposals;

    for (auto& cell : pair.cells)
        cell.evaluate = false;
    gpu_compute_pair_forces(field.get(), pair);
    batch.cells[0].attack_target = 1;
    gpu_resolve_interactions(field.get(), pair, batch, 1.0, 1729, 2);
    gpu_propose_attachments(field.get(), pair, springs, 1.0, 1729, 2);
    const bool empty_graph = pair.contact_cells.empty() && batch.results[0].attack == 1 &&
        batch.results[0].stop_attack && batch.results[2].ingest == gpu_no_contact &&
        springs.attach.empty() && springs.detach == std::vector<unsigned char>({1, 0});
    std::printf("[An empty contact graph still permits ongoing attacks and detachments] %s\n",
                empty_graph ? "PASS" : "FAIL");
    ok &= empty_graph;
    return ok ? 0 : 1;
}

int main()
{
    std::printf( "backend            : %s\n", gpu_backend_is_cuda() ? "CUDA" : "Host adapter" );
    int rc = 0;
    rc |= test_cuda_allocation_failure_recovery();
    rc |= test_ordered_secretion();
    rc |= test_sparse_gradients();
    rc |= test_motility();
    rc |= test_motion_integration();
    rc |= test_pair_forces();
    rc |= test_density_rules();
    rc |= test_mixed_rule_signals();
    rc |= test_compiled_rule_rates();
    rc |= test_device_motility_randomness();
    rc |= test_standard_phenotype_update();
    rc |= test_lifecycle_decisions();
    rc |= test_interaction_claims();
    std::printf( "RESULT: %s\n", rc==0 ? "PASS" : "FAIL" );
    return rc;
}
