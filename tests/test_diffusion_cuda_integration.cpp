/*
###############################################################################
# test_diffusion_cuda_integration.cpp
#
# End-to-end integration tests for the GPU-resident BioFVM path:
#
#  Test 1 (diffusion only): run N steps of diffusion-decay two ways from
#    identical state — production CPU LOD_3D solver vs GPU LOD_3D_GPU solver —
#    and compare the fields.
#
#  Test 2 (diffusion + secretion, resident): place cells with secretion/uptake,
#    then compare:
#      (a) CPU: simulate_diffusion_decay + simulate_cell_sources_and_sinks
#      (b) GPU: simulate_diffusion_and_secretion_gpu  (field stays on device,
#          only the per-cell batch is transferred each step)
#    These must agree to tight tolerance.
#
# Exercises the full engine path (sync, dirichlet, agent packing) — not just the
# kernels. Build via Makefile target `test-cuda-integration`.
###############################################################################
*/

#include "microenvironment/BioFVM.h"
#include "microenvironment/BioFVM_solvers.h"
#include "cuda/runtime.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <memory>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace BioFVM;

static constexpr int    NX = 21, NY = 17, NZ = 13;
static constexpr int    N_SUBSTRATES = 4;
static constexpr double DT = 0.01;
static constexpr int    N_STEPS = 40;
static constexpr int    N_AGENTS = 150;

static void set_agent_test_environment(Microenvironment& field)
{
    static Agent_Container container;
    field.agent_container = &container;
    set_default_microenvironment(&field);
}

static void config_densities( Microenvironment& M )
{
    M.set_density( 0, "s0", "dimensionless" );
    M.diffusion_coefficients[0] = 600.0; M.decay_rates[0] = 0.1;
    for( int s = 1; s < N_SUBSTRATES; s++ )
    {
        M.add_density( "s" + std::to_string(s), "dimensionless" );
        M.diffusion_coefficients[s] = (s == 2) ? 0.0 : (100.0 + 50.0*s); // s2 non-diffusing
        M.decay_rates[s] = 0.01 * s;
    }
}

static void init_field( Microenvironment& M )
{
    for( int v = 0; v < (int)M.mesh.voxels.size(); v++ )
        for( int s = 0; s < N_SUBSTRATES; s++ )
            M(v)[s] = 1.0 + 0.5*std::sin( 0.13*v + 0.7*s );
}

static void extract( Microenvironment& M, std::vector<double>& out )
{
    const int nv = (int)M.mesh.voxels.size();
    out.assign( (size_t)nv*N_SUBSTRATES, 0.0 );
    for( int v = 0; v < nv; v++ )
        for( int s = 0; s < N_SUBSTRATES; s++ )
            out[(size_t)s*nv + v] = M(v)[s];
}

static double compare( const std::vector<double>& a, const std::vector<double>& b,
                       double& max_rel )
{
    double max_abs = 0.0; max_rel = 0.0;
    for( size_t i = 0; i < a.size(); i++ )
    {
        double d = std::fabs( a[i]-b[i] );
        double r = d / (std::fabs(b[i]) + 1e-300);
        if (!std::isfinite(d))
            return INFINITY;
        if( d > max_abs ) max_abs = d;
        if( r > max_rel ) max_rel = r;
    }
    return max_abs;
}

// ---- Test 1: diffusion only ------------------------------------------------
static int test_diffusion_only()
{
    auto run = [&]( void(*solver)(Microenvironment&,double), std::vector<double>& out ){
        Microenvironment M; M.name="t1"; config_densities(M);
        M.resize_space_uniform( 0,(double)NX, 0,(double)NY, 0,(double)NZ, 1.0 );
        init_field(M);
        M.diffusion_decay_solver = solver;
        for( int s=0;s<N_STEPS;s++) M.simulate_diffusion_decay(DT);
        extract(M,out);
        while (!all_basic_agents.empty())
            delete_basic_agent(all_basic_agents.back());
        set_default_microenvironment(nullptr);
    };
    std::vector<double> f_cpu, f_gpu;
    run( diffusion_decay_solver__constant_coefficients_LOD_3D,     f_cpu );
    run( diffusion_decay_solver__constant_coefficients_LOD_3D_GPU, f_gpu );
    double max_rel; double max_abs = compare( f_gpu, f_cpu, max_rel );
    std::printf( "[Test1 diffusion-only ] max abs %.3e  max rel %.3e  -> %s\n",
                 max_abs, max_rel, (max_abs<=1e-9)?"PASS":"FAIL" );
    return max_abs<=1e-9 ? 0 : 1;
}

// ---- Test 2: diffusion + secretion (resident) ------------------------------
static void place_agents( Microenvironment& M )
{
    for( int a=0;a<N_AGENTS;a++)
    {
        Basic_Agent* ag = create_basic_agent();
        ag->register_microenvironment( &M );
        // Interleave several visits to each voxel with noncommutative rate updates.
        const int voxel = 37 * (a % 12);
        const double x = voxel % NX + 0.5;
        const double y = (voxel / NX) % NY + 0.5;
        const double z = voxel / (NX * NY) + 0.5;
        ag->assign_position( x, y, z );
        for( int s=0;s<N_SUBSTRATES;s++)
        {
            (*ag->secretion_rates)[s]      = 0.1*(s+1);
            (*ag->saturation_densities)[s] = 5.0;
            (*ag->uptake_rates)[s]         = 0.05*(s+1)*(1+a%7);
            if (a % 4 == 0)
                (*ag->net_export_rates)[s] = 0.003 * (s + 1);
        }
        ag->set_total_volume( 1.0 );
        ag->set_internal_uptake_constants( DT );
    }
}

static int test_diffusion_and_secretion(bool fixed_boundary = false, bool track_internalized = false)
{
#ifdef _OPENMP
    omp_set_num_threads(6);
#endif
    default_microenvironment_options.track_internalized_substrates_in_each_agent = track_internalized;
    auto run = [&]( bool use_gpu_combined, std::vector<double>& out ){
        all_basic_agents.clear(); reset_max_basic_agent_ID();
        Microenvironment M; M.name="t2"; config_densities(M);
        M.resize_space_uniform( 0,(double)NX, 0,(double)NY, 0,(double)NZ, 1.0 );
        set_agent_test_environment(M);
        init_field(M);
        place_agents(M);
        if (fixed_boundary)
        {
            std::vector<double> values(N_SUBSTRATES, 1.5);
            M.add_dirichlet_node(0, values);
            for (int s = 0; s < N_SUBSTRATES; ++s)
                M.set_substrate_dirichlet_activation(s, 0, true);
        }
        M.diffusion_decay_solver = use_gpu_combined
            ? diffusion_decay_solver__constant_coefficients_LOD_3D_GPU
            : diffusion_decay_solver__constant_coefficients_LOD_3D;
        for( int s=0;s<N_STEPS;s++)
        {
            if( use_gpu_combined )
                M.simulate_diffusion_and_secretion_gpu( DT );
            else
            {
                M.simulate_diffusion_decay( DT );
                M.sync_soa_before_soa_write();
                for (auto* agent : all_basic_agents)
                    agent->simulate_secretion_and_uptake(&M, DT);
            }
        }
        extract(M,out);
        if (track_internalized)
            for (const auto* agent : all_basic_agents)
                out.insert(out.end(), agent->internalized_substrates->begin(), agent->internalized_substrates->end());
        while (!all_basic_agents.empty())
            delete_basic_agent(all_basic_agents.back());
        set_default_microenvironment(nullptr);
    };
    std::vector<double> f_cpu, f_gpu;
    run( false, f_cpu );
    run( true,  f_gpu );
    default_microenvironment_options.track_internalized_substrates_in_each_agent = false;
    double max_rel; double max_abs = compare( f_gpu, f_cpu, max_rel );
    const char* case_name = fixed_boundary ? "fixed boundary" : track_internalized ? "internalized" : "shared voxels";
    std::printf("[Test2 %s] max abs %.3e  max rel %.3e  -> %s\n",
                 case_name, max_abs, max_rel, (max_abs<=1e-9)?"PASS":"FAIL" );
    return max_abs<=1e-9 ? 0 : 1;
}

// ---- Test 3: interleaved host reads (exercises lazy device->host download) --
// The zero-transfer path keeps the field on the device and only downloads on a host
// read. This test reads the field mid-simulation (every few steps, like sensing) to
// prove the lazy download fires correctly and a read does not corrupt the resident
// state for subsequent steps.
static int test_interleaved_reads()
{
#ifdef _OPENMP
    omp_set_num_threads(6);
#endif
    auto run = [&]( bool use_gpu_combined, std::vector<double>& out ){
        all_basic_agents.clear(); reset_max_basic_agent_ID();
        Microenvironment M; M.name="t3"; config_densities(M);
        M.resize_space_uniform( 0,(double)NX, 0,(double)NY, 0,(double)NZ, 1.0 );
        set_agent_test_environment(M);
        init_field(M);
        place_agents(M);
        M.diffusion_decay_solver = use_gpu_combined
            ? diffusion_decay_solver__constant_coefficients_LOD_3D_GPU
            : diffusion_decay_solver__constant_coefficients_LOD_3D;
        volatile double sink = 0.0;
        for( int s=0;s<N_STEPS;s++)
        {
            if( use_gpu_combined ) M.simulate_diffusion_and_secretion_gpu( DT );
            else { M.simulate_diffusion_decay( DT ); M.simulate_cell_sources_and_sinks( DT ); }
            // every 5th step, read the field (forces a device->host sync in GPU mode)
            if( s % 5 == 0 )
                for( int v = 0; v < (int)M.mesh.voxels.size(); v += 37 )
                    sink += M(v)[0];
        }
        (void)sink;
        extract(M,out);
        while (!all_basic_agents.empty())
            delete_basic_agent(all_basic_agents.back());
        set_default_microenvironment(nullptr);
    };
    std::vector<double> f_cpu, f_gpu;
    run( false, f_cpu );
    run( true,  f_gpu );
    double max_rel; double max_abs = compare( f_gpu, f_cpu, max_rel );
    std::printf( "[Test3 interleaved-read] max abs %.3e  max rel %.3e  -> %s\n",
                 max_abs, max_rel, (max_abs<=1e-9)?"PASS":"FAIL" );
    return max_abs<=1e-9 ? 0 : 1;
}

static int test_export_cache_refresh()
{
    Microenvironment field;
    config_densities(field);
    field.resize_space_uniform(0.0, 4.0, 0.0, 4.0, 0.0, 4.0, 2.0);
    set_agent_test_environment(field);
    Basic_Agent* agent = create_basic_agent();
    agent->assign_position(1.0, 1.0, 1.0);
    constexpr double step = 0.5;
    constexpr int substrate = 2;
    double sources[N_SUBSTRATES], denominators[N_SUBSTRATES], exports[N_SUBSTRATES];
    int voxel;
    const auto pack_export = [&] {
        agent->pack_secretion_row(step, voxel, sources, denominators, exports);
        return exports[substrate];
    };

    bool ok = pack_export() == 0.0;
    auto& rate = (*agent->net_export_rates)[substrate];
    rate = 4.0;
    ok &= pack_export() == 0.0;
    agent->set_total_volume(2.0);
    ok &= pack_export() == 0.25;
    rate = 0.0;
    ok &= pack_export() == 0.25;
    agent->set_internal_uptake_constants(step);
    ok &= pack_export() == 0.0;
    rate = -0.0;
    agent->set_internal_uptake_constants(step);
    ok &= std::signbit(pack_export());
    rate = 0.0;
    agent->set_internal_uptake_constants(step);
    ok &= !std::signbit(pack_export());

    delete_basic_agent(agent);
    set_default_microenvironment(nullptr);
    std::printf("[Export cache refresh] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_resident_secretion_updates()
{
    constexpr auto export_bytes = N_SUBSTRATES * sizeof(double);
    constexpr auto row_bytes = 2 * export_bytes;
    bool ok = true;
    const auto run = [&](bool gpu) {
        Microenvironment field;
        config_densities(field);
        field.resize_space_uniform(0, 4, 0, 4, 0, 4, 2.0);
        set_agent_test_environment(field);
        field.diffusion_decay_solver = gpu ? diffusion_decay_solver__constant_coefficients_LOD_3D_GPU
                                          : diffusion_decay_solver__constant_coefficients_LOD_3D;
        auto* first = create_basic_agent();
        auto* second = create_basic_agent();
        first->assign_position(1, 1, 1);
        second->assign_position(1, 1, 1);
        (*first->secretion_rates)[0] = 0.5;
        (*first->saturation_densities)[0] = 2.0;
        (*second->uptake_rates)[0] = 0.5;
        first->set_total_volume(1.0);
        second->set_total_volume(1.0);
        const auto step = [&](std::size_t expected_bytes) {
            const auto before = gpu_secretion_transfer_bytes();
            if (gpu)
                field.simulate_diffusion_and_secretion_gpu(DT);
            else
            {
                field.simulate_diffusion_decay(DT);
                field.simulate_cell_sources_and_sinks(DT);
            }
            if (gpu && gpu_backend_is_cuda())
                ok &= gpu_secretion_transfer_bytes() - before == expected_bytes;
        };
        step(0); // CPU solver setup.
        step(2 * row_bytes + 2 * sizeof(std::uint64_t));
        step(0);
        (*second->uptake_rates)[0] = 1.0;
        step(0); // The rate edit waits for the existing coefficient refresh.
        second->set_total_volume(1.0);
        step(row_bytes);
        auto& export_rate = (*first->net_export_rates)[0];
        export_rate = 4.0;
        first->set_total_volume(1.0);
        step(2 * export_bytes);
        step(0);
        export_rate = -0.0;
        first->set_total_volume(1.0);
        step(row_bytes + export_bytes);
        export_rate = 0.0;
        first->set_total_volume(1.0);
        step(row_bytes);
        second->assign_position(3, 1, 1);
        step(2 * sizeof(std::uint64_t));
        first->assign_position(3, 1, 1);
        second->assign_position(1, 1, 1);
        step(2 * sizeof(std::uint64_t));
        first->is_active = false;
        second->is_active = false;
        step(0);
        second->is_active = true;
        step(row_bytes + sizeof(std::uint64_t));
        step(0);

        std::vector<double> result;
        extract(field, result);
        delete_basic_agent(second);
        delete_basic_agent(first);
        set_default_microenvironment(nullptr);
        return result;
    };
    const auto cpu = run(false);
    const auto gpu = run(true);
    double relative;
    ok &= compare(cpu, gpu, relative) <= 1e-9;
    std::printf("[Resident secretion reuse, optional export and voxel changes] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_sparse_secretion_membership()
{
    constexpr int side = 8;
    constexpr int cells = side * side;
    constexpr auto key_bytes = sizeof(std::uint64_t);
    constexpr auto voxel_bytes = sizeof(unsigned int);
    bool ok = true;
    const auto run = [&](bool gpu) {
        Microenvironment field;
        config_densities(field);
        field.resize_space_uniform(0, side, 0, side, 0, 2, 1.0);
        init_field(field);
        set_agent_test_environment(field);
        field.diffusion_decay_solver = gpu ? diffusion_decay_solver__constant_coefficients_LOD_3D_GPU
                                          : diffusion_decay_solver__constant_coefficients_LOD_3D;
        std::vector<Basic_Agent*> agents;
        for (int row = 0; row < cells; ++row)
        {
            auto* agent = create_basic_agent();
            agent->assign_position(row % side + 0.5, row / side + 0.5, 0.5);
            (*agent->secretion_rates)[0] = row % 2 ? 0.5 : 0.0;
            (*agent->saturation_densities)[0] = 2.0;
            (*agent->uptake_rates)[0] = row % 2 ? 0.0 : 0.5;
            agent->set_total_volume(1.0);
            agents.push_back(agent);
        }

        std::vector<std::vector<double>> results;
        const auto step = [&](unsigned int rebuilds, unsigned int patches, std::size_t bytes) {
            const auto before_rebuilds = gpu_secretion_layout_rebuild_count();
            const auto before_patches = gpu_secretion_layout_patch_count();
            const auto before_bytes = gpu_secretion_transfer_bytes();
            if (gpu)
            {
                field.simulate_diffusion_and_secretion_gpu(DT);
                ok &= gpu_secretion_layout_rebuild_count() - before_rebuilds == rebuilds;
                ok &= gpu_secretion_layout_patch_count() - before_patches == patches;
                if (gpu_backend_is_cuda())
                    ok &= gpu_secretion_transfer_bytes() - before_bytes == bytes;
            }
            else
            {
                field.simulate_diffusion_decay(DT);
                field.simulate_cell_sources_and_sinks(DT);
            }
            results.emplace_back();
            extract(field, results.back());
        };

        constexpr auto row_bytes = 2 * N_SUBSTRATES * sizeof(double);
        step(0, 0, 0); // CPU solver setup.
        step(1, 0, cells * (key_bytes + row_bytes));
        agents[1]->assign_position(2.5, 0.5, 0.5);
        step(0, 1, 2 * voxel_bytes + 2 * key_bytes); // Two rows share a voxel and one voxel empties.
        step(0, 0, 0);
        agents[2]->assign_position(1.5, 0.5, 0.5);
        step(0, 1, 2 * voxel_bytes + 2 * key_bytes); // Reuse already overridden voxels.
        agents.back()->is_active = false;
        step(0, 1, voxel_bytes + 2 * key_bytes); // Suppress the removed row in the base.
        agents.back()->is_active = true;
        step(0, 1, voxel_bytes + 3 * key_bytes + row_bytes);
        for (int row = 0; row < 16; ++row)
            agents[row]->assign_position(row % side + 0.5, row / side + 0.5, 1.5);
        step(1, 0, cells * key_bytes);
        step(0, 0, 0);

        for (auto it = agents.rbegin(); it != agents.rend(); ++it)
            delete_basic_agent(*it);
        set_default_microenvironment(nullptr);
        return results;
    };
    const auto cpu = run(false);
    const auto gpu = run(true);
    for (std::size_t i = 0; i < cpu.size(); ++i)
    {
        double relative;
        ok &= compare(cpu[i], gpu[i], relative) <= 1e-9;
    }
    std::printf("[Sparse secretion patches, row order and full rebuild] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_sparse_gradients()
{
    Microenvironment field;
    config_densities(field);
    field.resize_space(0, 8, 0, 9, 0, 20, 2.0, 3.0, 4.0);
    for (int s = 0; s < N_SUBSTRATES; ++s)
    {
        field.diffusion_coefficients[s] = 0.0;
        field.decay_rates[s] = 0.0;
    }
    for (std::size_t v = 0; v < field.number_of_voxels(); ++v)
    {
        const auto& point = field.voxels(v).center;
        for (int s = 0; s < N_SUBSTRATES; ++s)
            field(v)[s] = (s + 1) * (2 * point[0] - 3 * point[1] + 4 * point[2]);
    }
    field.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_3D_GPU;
    const std::vector<Basic_Agent*> no_agents;
    field.simulate_diffusion_and_secretion_gpu(no_agents, DT);
    field.simulate_diffusion_and_secretion_gpu(no_agents, DT);
    const auto first = static_cast<unsigned int>(field.voxel_index(0, 0, 0));
    const auto inside = static_cast<unsigned int>(field.voxel_index(1, 1, 1));
    const auto last = field.number_of_voxels() - 1;
    const auto missing = field.voxel_index(2, 1, 1);
    const auto downloads = gpu_field_download_count();
    const auto snapshot_downloads = gpu_gradient_snapshot_download_count();
    bool ok = field.compute_sparse_gradients({first, inside, last});
    if (!ok)
    {
        std::printf("[Sparse gradients] unsupported fixture\n");
        return 1;
    }
    const auto matches = [&](int voxel) {
        const auto& gradients = field.gradient_vector(voxel);
        for (int s = 0; s < N_SUBSTRATES; ++s)
            if (gradients[s][0] != 2 * (s + 1) || gradients[s][1] != -3 * (s + 1) ||
                gradients[s][2] != 4 * (s + 1))
                return false;
        return true;
    };
    ok &= matches(first) && matches(inside) && matches(last);
    ok &= gpu_field_download_count() == downloads;
    ok &= gpu_gradient_snapshot_download_count() == snapshot_downloads;

    // A miss belongs to the previous mechanics epoch even after the live field changes.
    field(3, 1, 1)[0] += 128.0;
    field.simulate_diffusion_and_secretion_gpu(no_agents, DT);
    ok &= matches(missing);
    ok &= gpu_gradient_snapshot_download_count() == snapshot_downloads + (gpu_backend_is_cuda() ? 1 : 0);
    ok &= field.compute_sparse_gradients({static_cast<unsigned int>(missing)});
    ok &= field.gradient_vector(missing)[0][0] == 34.0;
    std::printf("[Sparse gradients and previous-epoch fallback] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_motility()
{
    Microenvironment field;
    config_densities(field);
    field.resize_space(0, 8, 0, 9, 0, 20, 2.0, 3.0, 4.0);
    const std::array<std::array<double, 3>, N_SUBSTRATES> gradients{{
        {{2, -3, 4}}, {{0, 4, 3}}, {{0, 0, 0}}, {{1, 0, 0}}
    }};
    for (int s = 0; s < N_SUBSTRATES; ++s)
    {
        field.diffusion_coefficients[s] = 0.0;
        field.decay_rates[s] = 0.0;
        for (unsigned int v = 0; v < field.number_of_voxels(); ++v)
        {
            const auto& point = field.voxels(v).center;
            field(v)[s] = gradients[s][0] * point[0] + gradients[s][1] * point[1] + gradients[s][2] * point[2];
        }
    }
    field.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_3D_GPU;
    field.simulate_diffusion_and_secretion_gpu({}, DT);
    field.simulate_diffusion_and_secretion_gpu({}, DT);
    if (!field.compute_sparse_gradients({}))
        return 1;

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
    const std::vector<double> weights{0, 0.25, -2.0, 1.0, 3.0};
    for (std::size_t i = 0; i < inputs.size(); ++i)
    {
        auto& input = inputs[i];
        input.voxel = i % 2 ? field.number_of_voxels() - 1 : field.voxel_index(1, 1, 1);
        input.weight_offset = 1;
        input.weight_count = N_SUBSTRATES;
        input.random_direction[1] = 1.0;
        input.bias = i == 4 ? 1.0 : 0.6;
        input.speed = 2.5;
    }
    const auto downloads = gpu_field_download_count();
    const auto snapshots = gpu_gradient_snapshot_download_count();
    const auto updates = gpu_motility_update_count();
    std::vector<gpu_motility_output> results;
    field.compute_gpu_motility(inputs, weights, results);
    bool ok = results.size() == inputs.size() && gpu_field_download_count() == downloads &&
              gpu_gradient_snapshot_download_count() == snapshots &&
              gpu_motility_update_count() == updates + (gpu_backend_is_cuda() ? inputs.size() : 0);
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
            for (int s = 0; s < N_SUBSTRATES; ++s)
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
            ok &= std::abs(results[i].bias_direction[axis] - bias[axis]) < 1e-13;
            ok &= std::abs(results[i].velocity[axis] - velocity[axis]) < 1e-13;
        }
    }
    field.compute_gpu_motility({}, {}, results);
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
    const std::unique_ptr<gpu_field, decltype(&gpu_field_free)> field(gpu_field_alloc(params), gpu_field_free);
    const gpu_motion_grid mechanics{{0, 0, 0}, {4, 4, 4}, {2, 2, 2}, {2, 2, 2}};
    const gpu_motion_grid diffusion{{0, 0, 0}, {4, 4, 4}, {1, 1, 1}, {4, 4, 4}};
    const gpu_motion_step step{mechanics, diffusion, 0.75, -0.25};
    std::vector<gpu_motion_row> rows{
        {{1.5, 1.5, 1.5}, {1, 0, 0}, {1, 0, 0}, -1, -1},
        {{3.5, 3.5, 3.5}, {1, 1, 1}, {1, 1, 1}, -1, -1},
        {{3.75, 1, 1}, {1, 0, 0}, {0, 0, 0}, -1, -1}
    };
    const auto count = gpu_motion_update_count();
    gpu_integrate_motion(field.get(), step, rows);
    const bool ok = rows[0].position[0] == 2.0 && rows[0].mechanics_voxel == 1 && rows[0].diffusion_voxel == 22 &&
                    rows[1].position[0] == 4.0 && rows[1].mechanics_voxel == 7 && rows[1].diffusion_voxel == 63 &&
                    rows[2].position[0] == 4.5 && rows[2].mechanics_voxel == -1 && rows[2].diffusion_voxel == -1 &&
                    gpu_motion_update_count() - count == (gpu_backend_is_cuda() ? rows.size() : 0);
    std::printf("[Motion integration and independent voxel grids] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_pair_forces()
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = 4;
    params.nv = 64;
    params.ns = 1;
    const std::unique_ptr<gpu_field, decltype(&gpu_field_free)> field(gpu_field_alloc(params), gpu_field_free);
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
    const auto calls = gpu_pair_force_count();
    const auto initial_bytes = gpu_pair_force_transfer_bytes();
    gpu_compute_pair_forces(field.get(), batch);
    const auto initial_upload = gpu_pair_force_transfer_bytes() - initial_bytes;
    const auto& result = batch.results[0];
    const bool ok = result.velocity[0] == -0.8125 && result.displacement[0] == -1.0 &&
                    std::abs(result.pressure - 0.8125 / 0.027288820670331) < 1e-13 &&
                    batch.results[1].contacts == 0 &&
                    batch.contact_offsets == std::vector<unsigned int>({0, 2, 2, 4}) &&
                    batch.contact_cells == std::vector<unsigned int>({2, 1, 0, 1}) &&
                    gpu_pair_force_count() - calls == (gpu_backend_is_cuda() ? batch.cells.size() : 0);
    std::printf("[Pair forces, pressure and ordered contacts] %s\n", ok ? "PASS" : "FAIL");

    const auto before_reuse = gpu_pair_force_transfer_bytes();
    gpu_compute_pair_forces(field.get(), batch);
    const auto reusable_bytes = (batch.topology->offsets.size() + batch.topology->voxels.size() +
                                 batch.membership->offsets.size() + batch.membership->cells.size()) *
        sizeof(unsigned int) + batch.topology->centers.size() * sizeof(gpu_pair_voxel_center);
    const bool layout_ok = initial_upload - (gpu_pair_force_transfer_bytes() - before_reuse) ==
                           (gpu_backend_is_cuda() ? reusable_bytes : 0);
    std::printf("[Unchanged mechanics layout is reused] %s\n", layout_ok ? "PASS" : "FAIL");

    const gpu_motion_grid mechanics{{0, 0, 0}, {4, 4, 4}, {2, 2, 2}, {2, 2, 2}};
    const gpu_motion_grid diffusion{{0, 0, 0}, {4, 4, 4}, {1, 1, 1}, {4, 4, 4}};
    const gpu_motion_step step{mechanics, diffusion, 0.5, -0.25};
    batch.motion_inputs = {{{1, 0, 0}, {0.125, 0, 0}}, {{}, {99, 0, 0}}, {{}, {}}};
    const auto shared_bytes = gpu_shared_motion_transfer_bytes();
    gpu_integrate_pair_motion(field.get(), step, batch);
    const auto& moved = batch.motion_outputs[0];
    const auto expected_bytes = batch.cells.size() *
        (sizeof(gpu_pair_motion_input) + sizeof(gpu_cell_location));
    const bool shared_ok = moved.position[0] == 0.40625 && moved.mechanics_voxel == 0 && moved.diffusion_voxel == 20 &&
        batch.motion_outputs[1].position[0] == 2.0 &&
        gpu_shared_motion_transfer_bytes() - shared_bytes == (gpu_backend_is_cuda() ? expected_bytes : 0);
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
        gpu_upload(field.get(), empty_field.data());
        const auto previous = gpu_secretion_motion_rebuild_count();
        const auto bytes = gpu_secretion_transfer_bytes();
        gpu_apply_secretion(field.get(), secretion, true, &batch);
        gpu_download(field.get(), actual_field.data());
        auto expected = empty_field;
        for (std::size_t row = 0; row < secretion.keys.size(); ++row)
        {
            auto& value = expected[secretion.keys[row] >> 32];
            value = (value + secretion.temp1[row]) / secretion.temp2[row];
        }
        return expected == actual_field && gpu_secretion_motion_rebuild_count() - previous == from_motion &&
            gpu_secretion_transfer_bytes() - bytes == (gpu_backend_is_cuda() ? expected_upload : 0);
    };
    const auto full_key_bytes = secretion.keys.size() * sizeof(std::uint64_t);
    const bool motion_secretion_ok = check_secretion(true, 2 * secretion.keys.size() * sizeof(double));
    const auto predicted_key = secretion.keys[0];
    secretion.keys[0] = gpu_secretion_key(secretion.keys[1] >> 32, 0);
    const bool edited_secretion_ok = check_secretion(false, full_key_bytes);
    secretion.keys[0] = predicted_key;

    const auto before_reconcile = gpu_pair_force_transfer_bytes();
    gpu_compute_pair_forces(field.get(), batch);
    const auto reconciled_bytes = gpu_pair_force_transfer_bytes() - before_reconcile;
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
                                batch.affinities == std::vector<double>({1.0, 0.0});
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
                            batch.motion_outputs[0].position[0] == 1.2890625;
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
    const auto diagonal = -56.25 * 0.57735026919;
    const auto diagonal_ok = batch.results[0].velocity[0] == diagonal && batch.results[0].velocity[2] == diagonal;
    std::printf("[Domain wall face and diagonal forces] %s\n", face_ok && diagonal_ok ? "PASS" : "FAIL");
    return ok && layout_ok && shared_ok && positions_ok && handoff_ok && affinity_ok && springs_ok && face_ok && diagonal_ok ? 0 : 1;
}

static int test_density_rules()
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = 1;
    params.nv = 1;
    params.ns = 2;
    const std::unique_ptr<gpu_field, decltype(&gpu_field_free)> field(gpu_field_alloc(params), gpu_field_free);
    const double density[]{1, 2};
    gpu_upload(field.get(), density);
    gpu_rule_batch batch;
    batch.signals = {{1, 1, 1, 0, true, false}, {1, 2, 2, 1, false, true}};
    batch.rules = {{2, 0, 10, 0, 2}, {2, 0, 10, 0, 1}};
    batch.jobs = {{0, 0, false}, {0, 0, true}, {0, 1, true}};
    const auto count = gpu_rule_evaluation_count();
    gpu_evaluate_rules(field.get(), batch);
    const bool ok = batch.values == std::vector<double>({3, 1, -9e99}) &&
                    gpu_rule_evaluation_count() - count == (gpu_backend_is_cuda() ? batch.jobs.size() : 0);
    std::printf("[Density rules with up/down regulation and dead-cell masks] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_device_motility_randomness()
{
    Microenvironment field;
    config_densities(field);
    field.resize_space_uniform(0, 4, 0, 4, 0, 4, 2.0);
    field.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_3D_GPU;
    field.simulate_diffusion_and_secretion_gpu({}, DT);
    field.simulate_diffusion_and_secretion_gpu({}, DT);
    if (!field.compute_sparse_gradients({}))
        return 1;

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
    field.compute_gpu_motility(inputs, {}, first, random);
    std::reverse(inputs.begin(), inputs.end());
    field.compute_gpu_motility(inputs, {}, reordered, random);
    ++random.step;
    field.compute_gpu_motility(inputs, {}, next, random);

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
        ok &= std::abs(squared - 1.0) < 1e-12;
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
    const std::unique_ptr<gpu_field, decltype(&gpu_field_free)> field(gpu_field_alloc(params), gpu_field_free);
    const std::vector<gpu_phenotype_input> inputs{
        {100, 20, 60, 8, 32, 0.25, 0.5, 10, 4, 0.2, 0.1, 0.25, 0.4, 2, 0.5, 0.2},
        {100, 20, 1, 8, 32, 0.25, 0, 10, 4, 10, 0, 0, 0, 2, 0, 0}
    };
    std::vector<gpu_phenotype_output> results;
    gpu_update_phenotype(field.get(), 0.5, inputs, results);
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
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
    const std::unique_ptr<gpu_field, decltype(&gpu_field_free)> field(gpu_field_alloc(params), gpu_field_free);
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

    const std::vector<gpu_division_input> parents{{{0, 0, 1}, 4, 0, 7}, {{0, 0, 1}, 4, 1, 7}};
    std::vector<gpu_division_output> placements;
    gpu_compute_division_displacements(field.get(), 1729, 3, parents, placements);
    const auto& full = placements[0].displacement;
    const auto& planar = placements[1].displacement;
    const auto norm_squared = full[0] * full[0] + full[1] * full[1] + full[2] * full[2];
    const bool division_ok = std::abs(norm_squared - 16.0) < 1e-12 &&
                             full[0] == planar[0] && full[1] == planar[1] && planar[2] == 0.0;
    std::printf("[Device daughter placement respects radius and polarity] %s\n", division_ok ? "PASS" : "FAIL");
    return ok && transforms_ok && division_ok ? 0 : 1;
}

static int test_interaction_claims()
{
    gpu_solver_params params;
    params.nx = params.ny = params.nz = params.ns = params.nv = 1;
    const std::unique_ptr<gpu_field, decltype(&gpu_field_free)> field(gpu_field_alloc(params), gpu_field_free);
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
    std::printf( "backend            : %s\n", gpu_backend_is_cuda() ? "CUDA" : "CPU-fallback" );
    std::printf( "grid %dx%dx%d, %d substrates, %d steps, %d agents\n",
                 NX,NY,NZ,N_SUBSTRATES,N_STEPS,N_AGENTS );
    int rc = 0;
    rc |= test_diffusion_only();
    rc |= test_diffusion_and_secretion();
    rc |= test_diffusion_and_secretion(true);
    rc |= test_diffusion_and_secretion(false, true);
    rc |= test_interleaved_reads();
    rc |= test_export_cache_refresh();
    rc |= test_resident_secretion_updates();
    rc |= test_sparse_secretion_membership();
    rc |= test_sparse_gradients();
    rc |= test_motility();
    rc |= test_motion_integration();
    rc |= test_pair_forces();
    rc |= test_density_rules();
    rc |= test_device_motility_randomness();
    rc |= test_standard_phenotype_update();
    rc |= test_lifecycle_decisions();
    rc |= test_interaction_claims();
    std::printf( "RESULT: %s\n", rc==0 ? "PASS" : "FAIL" );
    return rc;
}
