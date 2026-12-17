#include "storage.cuh"
#include "thomas.h"

#include <type_traits>

namespace BioFVM
{
static __global__ void set_fixed_faces(real* field, unsigned int nx, unsigned int ny,
    unsigned int nz, unsigned int voxels, const Fixed_Face_Work* work)
{
    const auto [boundary, later_faces] = work[blockIdx.y];
    const auto face = static_cast<unsigned int>(boundary.face);
    const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto axis = face / 2;
    const auto width = axis == 0 ? ny : nx;
    const auto height = axis == 2 ? ny : nz;
    if (index >= static_cast<std::size_t>(width) * height)
        return;

    const auto u = static_cast<unsigned int>(index) % width;
    const auto v = static_cast<unsigned int>(index) / width;
    const bool high = face & 1u;
    const auto x = axis == 0 ? (high ? nx - 1 : 0) : u;
    const auto y = axis == 1 ? (high ? ny - 1 : 0) : (axis == 0 ? u : v);
    const auto z = axis == 2 ? (high ? nz - 1 : 0) : v;
    // The reference sets X faces, then Y, then Z. Select one writer per edge
    // or corner, even when an axis is only one voxel wide.
    const auto touching = (x == 0 ? 1u : 0u) | (x == nx - 1 ? 2u : 0u) |
                          (y == 0 ? 4u : 0u) | (y == ny - 1 ? 8u : 0u) |
                          (z == 0 ? 16u : 0u) | (z == nz - 1 ? 32u : 0u);
    if (touching & later_faces)
        return;
    const auto voxel = x + nx * (y + ny * z);
    field[static_cast<std::size_t>(boundary.substrate) * voxels + voxel] = boundary.value;
}

void enqueue_fixed_field_faces(gpu_field& g)
{
    if (!g.fixed_face_blocks)
        return;
    const auto& grid = g.p;
    g.devices.dispatch(device_scope::primary, g.fixed_face_blocks, [&](auto, auto blocks) {
        const dim3 launch(blocks, static_cast<unsigned int>(g.fixed_faces.capacity()));
        set_fixed_faces<<<launch, fixed_face_threads>>>(g.concentrations.data(), grid.nx, grid.ny,
            grid.nz, grid.nv, g.fixed_faces.data());
    });
}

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
#ifndef PHYSICELL_SYCL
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

// A warp stages 32 complete lines and their two coefficient arrays. An odd
// stride assigns adjacent lanes to different banks in the two serial sweeps.
constexpr unsigned int max_cached_line = 128;

static constexpr std::size_t line_storage(unsigned int length)
{
    return (tile_width * (length | 1u) + 2 * length) * sizeof(real);
}

template<bool Load>
static __device__ void transpose_lines(real* plane, real* tile, unsigned int pitch,
                                        unsigned int length, unsigned int rows)
{
    // All lanes advance by the same chunk. A partial last chunk still needs
    // every active column to transfer every row, even in a short final warp.
    for (unsigned int base = 0; base < length; base += tile_width)
    {
        const auto x = base + threadIdx.x;
        if (x < length)
        {
            #pragma unroll 8
            for (unsigned int row = 0; row < rows; ++row)
            {
                if constexpr (Load)
                    tile[row * pitch + x] = plane[row * length + x];
                else
                    plane[row * length + x] = tile[row * pitch + x];
            }
        }
    }
}

template<bool Contiguous>
static __global__ void k_thomas_lines(unsigned int first_block, real* __restrict__ field, unsigned int voxels,
    unsigned int substrates, unsigned int length, unsigned int stride, unsigned int lines,
    const real* __restrict__ denominator, const real* __restrict__ coefficient,
    const real* __restrict__ diffusion, const unsigned int* diffusing, unsigned int groups)
{
    const auto group = first_block + blockIdx.x;
    const auto lane = threadIdx.x;
    const auto substrate = diffusing[group / groups];
    const auto first = (group % groups) * tile_width;
    const auto rows = min(tile_width, lines - first);
    auto* plane = field + static_cast<std::size_t>(substrate) * voxels;
    const auto scale = diffusion[substrate];
    extern __shared__ real tile[];
    const auto pitch = length | 1u;
    auto* values = tile + lane * pitch;
    auto* forward = tile + tile_width * pitch;
    auto* backward = forward + length;

    #pragma unroll
    for (unsigned int base = 0; base < max_cached_line; base += tile_width)
    {
        const auto i = base + lane;
        if (i < length)
        {
            const auto offset = i * substrates + substrate;
            forward[i] = denominator[offset];
            backward[i] = coefficient[offset];
        }
    }
    const auto line = first + lane;
    const auto origin = (line / stride) * (stride * length) + line % stride;
    if constexpr (Contiguous)
        transpose_lines<true>(plane + first * length, tile, pitch, length, rows);
    else if (lane < rows)
    {
        #pragma unroll 16
        for (unsigned int i = 0; i < length; ++i)
            values[i] = plane[origin + i * stride];
    }
    __syncwarp();

    if (lane < rows)
    {
        real previous = 0;
        #pragma unroll 8
        for (unsigned int i = 0; i < length; ++i)
        {
            previous = thomas_forward(values[i], previous, scale, forward[i]);
            values[i] = previous;
        }
        #pragma unroll 8
        for (unsigned int i = length - 1; i > 0; --i)
        {
            previous = thomas_backward(values[i - 1], previous, backward[i - 1]);
            values[i - 1] = previous;
        }
    }
    if constexpr (Contiguous)
    {
        __syncwarp();
        transpose_lines<false>(plane + first * length, tile, pitch, length, rows);
    }
    else if (lane < rows)
    {
        #pragma unroll 16
        for (unsigned int i = 0; i < length; ++i)
            plane[origin + i * stride] = values[i];
    }
}

#endif

template<bool Fixed_Boundaries>
static void enqueue_diffusion(gpu_field* g, bool final_reset)
{
    const auto& grid = g->p;
    constexpr auto block = diffusion_block;
    const auto reset_boundary = [&] {
        if constexpr (Fixed_Boundaries)
            enqueue_fixed_field_faces(*g);
    };
    if (g->nn)
    {
        g->devices.dispatch(g->transport, (grid.nv - 1) / block + 1, [&](auto first, auto blocks) {
            k_decay<<<blocks, block>>>(
                first, g->concentrations.data(), grid.nv, g->non_diffusing.data(), g->nn, g->decay.data());
        });
    }
    if (!g->nd)
    {
        if constexpr (Fixed_Boundaries)
            if (final_reset)
                reset_boundary();
        return;
    }

    reset_boundary();
    const auto sweep = [&](auto contiguous, unsigned int length, unsigned int stride,
                           const real* denominator, const real* coefficient) {
        constexpr bool x_axis = decltype(contiguous)::value;
        const auto lines = grid.nv / length;
#ifndef PHYSICELL_SYCL
        const auto groups = 1 + (lines - 1) / tile_width;
        // Short lines do too little work to amortize staging. Longer lines
        // keep the streaming kernels' bounded shared-memory footprint.
        if (sizeof(real) == 4 && length >= 16 && length <= max_cached_line)
        {
            g->devices.dispatch(g->transport, groups * g->nd, [&](auto first, auto blocks) {
                k_thomas_lines<x_axis><<<blocks, tile_width, line_storage(length)>>>(first, g->concentrations.data(),
                    grid.nv, grid.ns, length, stride, lines, denominator, coefficient,
                    g->diffusion_scale.data(), g->diffusing.data(), groups);
            });
            return;
        }
        if (x_axis && length >= tile_width)
        {
            constexpr auto warps = block / tile_width;
            const auto work = static_cast<std::size_t>(groups) * g->nd;
            g->devices.dispatch(g->transport, (work + warps - 1) / warps, [&](auto first, auto blocks) {
                k_thomas_x<<<blocks, block>>>(first, g->concentrations.data(), grid.nv, grid.ns, length, lines,
                    groups, denominator, coefficient, g->diffusion_scale.data(), g->diffusing.data(), g->nd);
            });
            return;
        }
#endif
        const auto work = static_cast<std::size_t>(lines) * g->nd;
        g->devices.dispatch(g->transport, (work + block - 1) / block, [&](auto first, auto blocks) {
            k_thomas_axis<<<blocks, block>>>(
                first, g->concentrations.data(), grid.nv, grid.ns, length, stride, lines, denominator,
                coefficient, g->diffusion_scale.data(), g->diffusing.data(), g->nd);
        });
    };
    sweep(std::true_type{}, grid.nx, 1, g->denom_x.data(), g->cx.data());
    reset_boundary();
    sweep(std::false_type{}, grid.ny, grid.nx, g->denom_y.data(), g->cy.data());
    if (!is_planar(g->dimension))
    {
        reset_boundary();
        sweep(std::false_type{}, grid.nz, grid.nx * grid.ny, g->denom_z.data(), g->cz.data());
    }
    if constexpr (Fixed_Boundaries)
        if (final_reset)
            reset_boundary();
}

void enqueue_LOD(gpu_field* g, fixed_face_finalization finalization)
{
    const auto enforce_after_lod = finalization == fixed_face_finalization::after_lod;
    if (g->fixed_face_blocks)
        enqueue_diffusion<true>(g, enforce_after_lod);
    else
        enqueue_diffusion<false>(g, true);
}
} // namespace BioFVM
