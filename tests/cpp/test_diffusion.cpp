#include <gtest/gtest.h>

// Compare the solver with an independent scalar sweep on partial and full tiles.
// make check uses the test adapter. make check-gpu exercises the Kokkos kernels.

#include <algorithm>
#include <memory>
#include "components/batches.h"
#include "simulation/field/device/boundary/exchange.h"

#include <vector>
#include <cmath>
#include <cstdio>
#include <random>
#include <limits>

using namespace BioFVM;

// Build the LOD Thomas coefficients for a regular mesh with given dt, D, lambda.
// Mirrors diffusion_decay_solver__constant_coefficients_LOD_3D setup.
static void build_params( gpu_solver_params& P,
                          unsigned int nx, unsigned int ny, unsigned int nz,
                          const std::vector<double>& D,
                          const std::vector<double>& lambda,
                          double dx, double dt )
{
    const unsigned int ns = D.size();
    P.nx=nx; P.ny=ny; P.nz=nz; P.ns=ns; P.nv=nx*ny*nz;
    P.c1.resize(ns);
    P.axis_decay.resize(ns);
    P.denom_x.resize(nx*ns); P.cx.resize(nx*ns);
    P.denom_y.resize(ny*ns); P.cy.resize(ny*ns);
    if (!is_planar(P.dimension))
    {
        P.denom_z.resize(nz * ns);
        P.cz.resize(nz * ns);
    }
    const int sweeps = active_axes(P.dimension);

    for( unsigned int s=0; s<ns; ++s )
    {
        const double c1  = dt*D[s]/(dx*dx);          // constant1
        const double c2  = dt*lambda[s]/sweeps;       // constant2 (split over active axes)
        const double c3  = 1.0 + 2.0*c1 + c2;          // interior diagonal
        const double c3a = 1.0 + c1 + c2;              // boundary diagonal
        P.c1[s] = c1;
        P.axis_decay[s] = c2;

        if( D[s] == 0.0 )
        {
            P.nodiff_subs.push_back(s);
            const double f = 1.0 + c2;
            P.nodiff_decay.push_back(std::pow(f, -sweeps));
            continue;
        }
        P.diff_subs.push_back(s);

        // one axis builder, reused for x/y/z (same n? no -> per axis)
        auto build_axis = [&]( unsigned int n, std::vector<double>& denom, std::vector<double>& c )
        {
            for( unsigned int t=0; t<n; ++t ){ denom[t*ns+s] = c3; c[t*ns+s] = -c1; }
            denom[0*ns+s] = c3a; denom[(n-1)*ns+s] = c3a;
            if (n == 1)
                denom[s] = 1.0 + c2;
            c[0*ns+s] /= denom[0*ns+s];
            for( unsigned int t=1; t<n; ++t )
            {
                denom[t*ns+s] += c1 * c[(t-1)*ns+s];
                c[t*ns+s] /= denom[t*ns+s];
            }
        };
        build_axis( nx, P.denom_x, P.cx );
        build_axis( ny, P.denom_y, P.cy );
        if (!is_planar(P.dimension))
            build_axis(nz, P.denom_z, P.cz);
    }
}

// Reference: independent, simple Thomas LOD over an AoS-ish flat array indexed
// [s*nv + v] with v=i+nx*j+nx*ny*k. Strided, unoptimized, easy to trust.
static void reference_solve( const gpu_solver_params& P, std::vector<double>& f )
{
    const unsigned int nx=P.nx,ny=P.ny,nz=P.nz,ns=P.ns,nv=P.nv;
    const int ij=1, jj=(int)nx, kj=(int)nx*(int)ny;
    auto idx=[&](unsigned int i,unsigned int j,unsigned int k){ return (size_t)i*ij + (size_t)j*jj + (size_t)k*kj; };
    const auto reset = [&](unsigned int s) {
        for (const auto& face : P.fixed_faces)
        {
            if (face.substrate != s)
                continue;
            for (unsigned int k = 0; k < nz; ++k)
                for (unsigned int j = 0; j < ny; ++j)
                    for (unsigned int i = 0; i < nx; ++i)
                    {
                        switch (face.face)
                        {
                            case Field_Face::xmin: if (i != 0) continue; break;
                            case Field_Face::xmax: if (i != nx - 1) continue; break;
                            case Field_Face::ymin: if (j != 0) continue; break;
                            case Field_Face::ymax: if (j != ny - 1) continue; break;
                            case Field_Face::zmin: if (k != 0) continue; break;
                            case Field_Face::zmax: if (k != nz - 1) continue; break;
                        }
                        f[s * nv + idx(i, j, k)] = face.value;
                    }
        }
    };

    // decay
    for( unsigned int si=0; si<P.nodiff_subs.size(); ++si ){ unsigned int s=P.nodiff_subs[si];
        for( unsigned int v=0; v<nv; ++v ) f[s*nv+v] *= P.nodiff_decay[si];
        reset(s); }

    for( unsigned int si=0; si<P.diff_subs.size(); ++si )
    {
        unsigned int s = P.diff_subs[si];
        const double c1 = P.c1[s];
        reset(s);
        // x
        for( unsigned int k=0;k<nz;++k) for( unsigned int j=0;j<ny;++j){
            size_t n0=idx(0,j,k); f[s*nv+n0]/=P.denom_x[0*ns+s];
            for( unsigned int i=1;i<nx;++i){ size_t n=n0+(size_t)i*ij;
                f[s*nv+n]=(f[s*nv+n]+c1*f[s*nv+n-ij])/P.denom_x[i*ns+s]; }
            for( int i=(int)nx-2;i>=0;--i){ size_t n=n0+(size_t)i*ij;
                f[s*nv+n]-=P.cx[i*ns+s]*f[s*nv+n+ij]; } }
        reset(s);
        // y
        for( unsigned int k=0;k<nz;++k) for( unsigned int i=0;i<nx;++i){
            size_t n0=idx(i,0,k); f[s*nv+n0]/=P.denom_y[0*ns+s];
            for( unsigned int j=1;j<ny;++j){ size_t n=n0+(size_t)j*jj;
                f[s*nv+n]=(f[s*nv+n]+c1*f[s*nv+n-jj])/P.denom_y[j*ns+s]; }
            for( int j=(int)ny-2;j>=0;--j){ size_t n=n0+(size_t)j*jj;
                f[s*nv+n]-=P.cy[j*ns+s]*f[s*nv+n+jj]; } }
        reset(s);
        if (is_planar(P.dimension))
            continue;
        // z
        for( unsigned int j=0;j<ny;++j) for( unsigned int i=0;i<nx;++i){
            size_t n0=idx(i,j,0); f[s*nv+n0]/=P.denom_z[0*ns+s];
            for( unsigned int k=1;k<nz;++k){ size_t n=n0+(size_t)k*kj;
                f[s*nv+n]=(f[s*nv+n]+c1*f[s*nv+n-kj])/P.denom_z[k*ns+s]; }
            for( int k=(int)nz-2;k>=0;--k){ size_t n=n0+(size_t)k*kj;
                f[s*nv+n]-=P.cz[k*ns+s]*f[s*nv+n+kj]; } }
        reset(s);
    }
}

static bool check_grid(unsigned int nx, unsigned int ny, unsigned int nz, bool fixed = false, bool planar = false)
{
    gpu_solver_params params;
    params.dimension = model_dimension(planar);
    build_params(params, nx, ny, nz, {1000., 0., 100.}, {.1, .5, 0.}, 20., .01);
    if (fixed)
        params.fixed_faces = {{0, Field_Face::xmin, 1}, {0, Field_Face::xmax, 2},
            {0, Field_Face::ymin, 3}, {0, Field_Face::ymax, 4},
            {1, Field_Face::xmax, 7}};
    if (fixed && !planar)
    {
        params.fixed_faces.push_back({0, Field_Face::zmin, 5});
        params.fixed_faces.push_back({0, Field_Face::zmax, 6});
    }
    std::vector<double> values(static_cast<std::size_t>(params.nv) * params.ns);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> distribution(0., 10.);
    for (auto& value : values)
        value = distribution(rng);

    auto reference = values;
    std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(params), batch_field_free);
    batch_upload(field.get(), values.data());
    for (int step = 0; step < 3; ++step)
    {
        reference_solve(params, reference);
        batch_solve_3D_LOD(field.get());
    }
    batch_download(field.get(), values.data());

    double maximum_error = 0.;
    double reference_scale = 1.0;
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        const auto error = std::abs(values[i] - reference[i]);
        if (!std::isfinite(error))
            return false;
        maximum_error = std::max(maximum_error, error);
        reference_scale = std::max(reference_scale, std::abs(reference[i]));
    }
    // The implicit Thomas sweeps are diagonally dominant. Sixty-four FP32 epsilons
    // cover rounding across the three sweeps and three time steps without hiding drift.
    const auto tolerance = sizeof(real) == sizeof(float)
        ? 64.0 * std::numeric_limits<float>::epsilon() * reference_scale
        : 1e-10;
    std::printf("%s %s diffusion on %ux%ux%u, maximum error %.3e\n",
                batch_backend(), fixed ? "fixed boundary" : "zero flux",
                nx, ny, nz, maximum_error);
    return maximum_error <= tolerance;
}

static bool check_uniform_field(unsigned int nx, unsigned int ny, unsigned int nz)
{
    gpu_solver_params params;
    build_params(params, nx, ny, nz, {600., 14000.}, {0., 0.}, 20., .125);
    std::vector<double> values(std::size_t(params.nv) * params.ns, 0.8125);
    std::unique_ptr<batch_field, decltype(&batch_field_free)> field(batch_field_alloc(params), batch_field_free);
    batch_upload(field.get(), values.data());
    for (int step = 0; step < 100; ++step)
        batch_solve_3D_LOD(field.get());
    batch_download(field.get(), values.data());
    return std::all_of(values.begin(), values.end(), [](double value) {
        return std::abs(value - 0.8125) <= (sizeof(real) == 4 ? 0.0 : 1e-11);
    });
}

static bool check_weak_uptake()
{
    for (const double rate : {0.00001, 0.00779375, 0.01, 0.25, 0.75})
    {
        real value = 1;
        for (int i = 0; i < 100; ++i)
            value = implicit_exchange(value, 0, 0, static_cast<real>(rate));
        const auto expected = std::pow(1.0 + rate, -100);
        if (!std::isfinite(value) || std::abs(value / expected - 1.0) > (sizeof(real) == 4 ? 4e-6 : 1e-12))
            return false;
    }
    return true;
}

TEST(Diffusion, PreservesUniformConcentrations)
{
    EXPECT_TRUE(check_uniform_field(17, 3, 5));
    EXPECT_TRUE(check_uniform_field(65, 9, 7));
}

TEST(Diffusion, RepeatedWeakUptakeMatchesAnalyticDecay)
{
    EXPECT_TRUE(check_weak_uptake());
}

TEST(Diffusion, MatchesIndependentReferenceAcrossThreeDimensionalGridSizes)
{
    for (auto width : {1u, 15u, 16u, 23u, 31u, 32u, 33u, 64u, 65u, 127u, 128u, 129u, 150u, 596u})
    {
        SCOPED_TRACE(width);
        EXPECT_TRUE(check_grid(width, 17, 19));
        EXPECT_TRUE(check_grid(width, 4, 8));
    }
}

TEST(Diffusion, MatchesIndependentReferenceInPlanarGrids)
{
    EXPECT_TRUE(check_grid(1, 7, 1, false, true));
    EXPECT_TRUE(check_grid(33, 17, 1, false, true));
}

TEST(Diffusion, MatchesIndependentReferenceWithFixedFaces)
{
    if (!uses_kokkos())
        GTEST_SKIP() << "Fixed-face solver tests require a Kokkos backend";
    EXPECT_TRUE(check_grid(1, 7, 9, true));
    EXPECT_TRUE(check_grid(33, 4, 7, true));
    EXPECT_TRUE(check_grid(90, 75, 8, true));
    EXPECT_TRUE(check_grid(17, 128, 33, true));
    EXPECT_TRUE(check_grid(33, 17, 1, true, true));
}
