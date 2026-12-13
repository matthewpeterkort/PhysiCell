#include "storage.cuh"
#include "thomas.h"

namespace BioFVM
{
static __global__ void k_decay(unsigned int first, real* field, unsigned int voxels,
    const unsigned int* non_diffusing, unsigned int count, const real* decay)
{
    const auto voxel = (first + blockIdx.x) * blockDim.x + threadIdx.x;
    if (voxel >= voxels)
        return;
    for (unsigned int i = 0; i < count; ++i)
        field[static_cast<std::size_t>(non_diffusing[i]) * voxels + voxel] *= decay[i];
}

// Each thread owns one line in one substrate plane. Keep the field in XYZ
// order through all three sweeps, so adjacent Y/Z lines share memory transactions.
static __global__ void k_thomas_axis(unsigned int first_block, real* __restrict__ field, unsigned int voxels,
    unsigned int substrates, unsigned int length, unsigned int stride, unsigned int lines,
    const real* __restrict__ denominator, const real* __restrict__ coefficient,
    const real* __restrict__ diffusion, const unsigned int* diffusing, unsigned int count)
{
    const auto thread = static_cast<std::size_t>(first_block + blockIdx.x) * blockDim.x + threadIdx.x;
    if (thread >= static_cast<std::size_t>(lines) * count)
        return;
    const auto substrate = diffusing[thread / lines];
    const auto line = static_cast<unsigned int>(thread % lines);
    const auto first = (line / stride) * (stride * length) + line % stride;
    auto* values = field + static_cast<std::size_t>(substrate) * voxels + first;
    const auto scale = diffusion[substrate];

    real previous = thomas_forward(values[0], 0, scale, denominator[substrate]);
    values[0] = previous;
    for (unsigned int i = 1; i < length; ++i)
    {
        const auto offset = static_cast<std::size_t>(i) * substrates + substrate;
        previous = thomas_forward(values[i * stride], previous, scale, denominator[offset]);
        values[i * stride] = previous;
    }
    for (unsigned int i = length - 1; i > 0; --i)
    {
        const auto offset = static_cast<std::size_t>(i - 1) * substrates + substrate;
        auto& current = values[(i - 1) * stride];
        previous = thomas_backward(current, previous, coefficient[offset]);
        current = previous;
    }
}

// X lines are contiguous. A warp transfers a square tile one row at a time,
// then each lane solves one line in the original order. The extra column
// keeps lanes on different banks during the transposed access.
static constexpr unsigned int diffusion_block = 128;
static constexpr unsigned int tile_width = 32;

static __global__ void k_thomas_x(unsigned int first_block, real* __restrict__ field, unsigned int voxels,
    unsigned int substrates, unsigned int length, unsigned int lines, unsigned int tiles_per_plane,
    const real* __restrict__ denominator, const real* __restrict__ coefficient,
    const real* __restrict__ diffusion, const unsigned int* diffusing, unsigned int count)
{
    constexpr auto warps = diffusion_block / tile_width;
    __shared__ real storage[warps][tile_width][tile_width + 1];
    const auto warp = threadIdx.x / tile_width;
    const auto lane = threadIdx.x % tile_width;
    const auto group = static_cast<std::size_t>(first_block + blockIdx.x) * warps + warp;
    if (group >= static_cast<std::size_t>(tiles_per_plane) * count)
        return;
    const auto substrate = diffusing[group / tiles_per_plane];
    const auto first = static_cast<unsigned int>(group % tiles_per_plane) * tile_width;
    const auto rows = min(tile_width, lines - first);
    auto* plane = field + static_cast<std::size_t>(substrate) * voxels + first * length;
    auto& tile = storage[warp];
    const auto scale = diffusion[substrate];
    const auto chunks = 1 + (length - 1) / tile_width;
    real previous = real{0};
    for (unsigned int step = 0; step < 2 * chunks; ++step)
    {
        const bool forward = step < chunks;
        const auto start = (forward ? step : 2 * chunks - 1 - step) * tile_width;
        const auto column = start + lane;
        #pragma unroll
        for (unsigned int row = 0; row < tile_width; ++row)
            if (row < rows && column < length)
                tile[row][lane] = plane[row * length + column];
        __syncwarp();

        if (lane < rows && forward)
        {
            #pragma unroll
            for (unsigned int i = 0; i < tile_width; ++i)
            {
                const auto x = start + i;
                if (x < length)
                {
                    const auto offset = static_cast<std::size_t>(x) * substrates + substrate;
                    const auto value = tile[lane][i];
                    previous = thomas_forward(value, previous, scale, denominator[offset]);
                    tile[lane][i] = previous;
                }
            }
        }
        else if (lane < rows)
        {
            #pragma unroll
            for (unsigned int i = tile_width; i > 0; --i)
            {
                const auto x = start + i - 1;
                if (x < length - 1)
                {
                    const auto offset = static_cast<std::size_t>(x) * substrates + substrate;
                    previous = thomas_backward(tile[lane][i - 1], previous, coefficient[offset]);
                    tile[lane][i - 1] = previous;
                }
            }
        }
        __syncwarp();
        #pragma unroll
        for (unsigned int row = 0; row < tile_width; ++row)
            if (row < rows && column < length)
                plane[row * length + column] = tile[row][lane];
        __syncwarp();
    }
}

void enqueue_3D_LOD(gpu_field* g)
{
    const auto& grid = g->p;
    constexpr auto block = diffusion_block;
    if (g->nn)
    {
        g->devices.dispatch(g->transport, (grid.nv - 1) / block + 1, [&](auto first, auto blocks) {
            k_decay<<<blocks, block>>>(
                first, g->concentrations.data(), grid.nv, g->non_diffusing.data(), g->nn, g->decay.data());
        });
    }
    if (!g->nd)
        return;

    const auto sweep = [&](unsigned int length, unsigned int stride,
                           const real* denominator, const real* coefficient) {
        const auto lines = grid.nv / length;
        const auto work = static_cast<std::size_t>(lines) * g->nd;
        g->devices.dispatch(g->transport, (work + block - 1) / block, [&](auto first, auto blocks) {
            k_thomas_axis<<<blocks, block>>>(
                first, g->concentrations.data(), grid.nv, grid.ns, length, stride, lines, denominator,
                coefficient, g->diffusion_scale.data(), g->diffusing.data(), g->nd);
        });
    };
    if (grid.nx >= tile_width)
    {
        constexpr auto warps = block / tile_width;
        const auto lines = grid.nv / grid.nx;
        const auto groups = 1 + (lines - 1) / tile_width;
        const auto work = static_cast<std::size_t>(groups) * g->nd;
        g->devices.dispatch(g->transport, (work + warps - 1) / warps, [&](auto first, auto blocks) {
            k_thomas_x<<<blocks, block>>>(first, g->concentrations.data(),
                grid.nv, grid.ns, grid.nx, lines, groups, g->denom_x.data(), g->cx.data(),
                g->diffusion_scale.data(), g->diffusing.data(), g->nd);
        });
    }
    else
        sweep(grid.nx, 1, g->denom_x.data(), g->cx.data());
    sweep(grid.ny, grid.nx, g->denom_y.data(), g->cy.data());
    sweep(grid.nz, grid.nx * grid.ny, g->denom_z.data(), g->cz.data());
}
} // namespace BioFVM
