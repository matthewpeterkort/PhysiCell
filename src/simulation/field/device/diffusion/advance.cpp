#include "gpu/execution.h"
#include "simulation/field/device/storage.h"
#include "simulation/field/device/diffusion/thomas.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace BioFVM
{
static constexpr unsigned int diffusion_block = 128;

static void set_fixed_faces(const ExecutionSpace& space, std::size_t pitch, std::size_t faces, real* field,
                            unsigned int nx, unsigned int ny, unsigned int nz, unsigned int voxels,
                            const Fixed_Face_Work* work)
{
    Kokkos::parallel_for("set_fixed_faces", RowRange(space, 0, pitch * faces), KOKKOS_LAMBDA(std::size_t flat) {
        const auto [boundary, later_faces] = work[flat / pitch];
        const auto face = static_cast<unsigned int>(boundary.face);
        const auto index = flat % pitch;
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
    });
}

void advance_boundary_schedule(gpu_field& field, double step)
{
    const auto& schedule = field.boundary_schedule;
    auto& next = field.next_boundary_change;
    const auto first = next;
    while (next < schedule.size() && schedule[next].step <= step)
    {
        field.scheduled_faces[schedule[next].face_index].boundary.value = schedule[next].value;
        ++next;
    }
    if (next != first)
    {
        field.fixed_faces.upload(field.scheduled_faces);
        enqueue_fixed_field_faces(field);
    }
}

static void k_medium_replace(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                             real* density, unsigned int voxels, real fraction, real fresh)
{
    Kokkos::parallel_for("medium_replace", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto voxel = static_cast<std::size_t>(first) * diffusion_block + flat;
        if (voxel >= voxels)
            return;
        density[voxel] = (real(1) - fraction) * density[voxel] + fraction * fresh;
    });
}

static void k_medium_evaporate(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                               real* density, unsigned int voxels, real fraction)
{
    const auto scale = real(1) / (real(1) - fraction);
    Kokkos::parallel_for("medium_evaporate", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto voxel = static_cast<std::size_t>(first) * diffusion_block + flat;
        if (voxel >= voxels)
            return;
        density[voxel] *= scale;
    });
}

std::size_t medium_schedule_cursor(const gpu_field& field)
{
    return field.next_medium_change + field.liquid.capture().cursor * field.p.ns;
}

void restore_medium_schedule_cursor(gpu_field& field, std::size_t cursor)
{
    if (cursor > field.medium_schedule.size())
        throw std::out_of_range("Invalid medium schedule cursor");
    field.next_medium_change = cursor;
}

static double concentration_sum(bath_concentration density, unsigned int voxels)
{
    // Use a fixed summation order across backends. A host-result SYCL
    // reduction dropped lanes on short grids. Bound readback at 32 KiB.
    constexpr unsigned int lanes = 4096;
    if (voxels <= lanes && !density.residual)
    {
        std::vector<real> values(voxels);
        download_bytes(values.data(), density.value, voxels * sizeof(real));
        return std::accumulate(values.begin(), values.end(), 0.0);
    }
    device_buffer<double> partial;
    partial.reserve(lanes);
    auto* sums = partial.data();
    Kokkos::parallel_for("medium_receipt", RowRange(ExecutionSpace{}, 0, lanes), KOKKOS_LAMBDA(std::size_t lane) {
        double sum = 0;
        for (auto i = lane; i < voxels; i += lanes) sum += density.load(i);
        sums[lane] = sum;
    });
    std::vector<double> values(lanes);
    partial.download(values);
    return std::accumulate(values.begin(), values.end(), 0.0);
}

static void transfer_liquid(const ExecutionSpace& space, std::size_t start, std::size_t end,
                            bath_concentration density, double retained, double incoming)
{
    Kokkos::parallel_for("liquid_transfer", RowRange(space, start, end), KOKKOS_LAMBDA(std::size_t i) {
        if (density.residual)
            density.store(i, retained * density.load(i) + incoming);
        else
            density.value[i] = real(retained) * density.value[i] + real(incoming);
    });
}

static void advance_liquid(gpu_field& field, const liquid_event& event, std::vector<Medium_Receipt>* receipts)
{
    const auto update = field.liquid.next();
    if (field.liquid.definition().spatial())
    {
        deliver_locally(field, event, update, receipts);
        field.liquid.commit(update);
        return;
    }
    const auto count = field.p.nv;
    const auto blocks = (count - 1) / diffusion_block + 1;
    const auto sequence = medium_schedule_cursor(field);
    const auto rounding = field.chemistry.roundoff(field.liquid.definition().chemistry.species.data());
    for (unsigned int s = 0; s < field.p.ns; ++s)
    {
        const auto density = rounding.field(field.concentrations.data(), s);
        const double before = receipts ? concentration_sum(density, count) : 0;
        const double retained = update.retained_scale;
        const double incoming = update.added_scale * event.incoming[s];
        // The reaction scratch and its residuals live on the primary device.
        const auto scope = density.residual ? device_scope::primary : field.transport;
        if (retained != 1 || incoming != 0)
            field.devices.dispatch(scope, blocks, [&](const ExecutionSpace& space, auto first, auto length) {
                const auto start = static_cast<std::size_t>(first) * diffusion_block;
                const auto end = std::min<std::size_t>(count, start + std::size_t(length) * diffusion_block);
                transfer_liquid(space, start, end, density, retained, incoming);
            });
        if (receipts)
        {
            const Medium_Change change{event.step, s, event.return_sample ? Medium_Action::return_sample : Medium_Action::transfer,
                                       real(event.withdraw_ml / update.before_ml), event.incoming[s]};
            receipts->push_back({sequence + s + 1, change, count, before, concentration_sum(density, count), update});
        }
    }
    field.liquid.commit(update);
}

void advance_medium_schedule(gpu_field& field, double step, std::vector<Medium_Receipt>* receipts)
{
    while (const auto* event = field.liquid.due(step))
        advance_liquid(field, *event, receipts);
    const auto& schedule = field.medium_schedule;
    auto& next = field.next_medium_change;
    if (next >= schedule.size())
        return;
    const auto blocks = (field.p.nv - 1) / diffusion_block + 1;
    while (next < schedule.size() && schedule[next].step <= step)
    {
        const auto change = schedule[next];
        auto* density = field.concentrations.data() + static_cast<std::size_t>(change.substrate) * field.p.nv;
        const double before = receipts ? concentration_sum({density, nullptr}, field.p.nv) : 0;
        // Returning the sample to its original voxels leaves concentrations unchanged.
        if (change.action != Medium_Action::return_sample)
            field.devices.dispatch(field.transport, blocks, [&](const ExecutionSpace& space, auto first, auto count) {
                const auto work = static_cast<std::size_t>(count) * diffusion_block;
                if (change.action == Medium_Action::replace)
                    k_medium_replace(space, work, first, density, field.p.nv, change.fraction, change.fresh);
                else
                    k_medium_evaporate(space, work, first, density, field.p.nv, change.fraction);
            });
        ++next;
        if (receipts)
            receipts->push_back({next, change, field.p.nv, before, concentration_sum({density, nullptr}, field.p.nv)});
    }
}

void enqueue_vessel_exchange(gpu_field& field)
{
    const auto size = field.vessels.capacity();
    if (!size)
        return;
    auto* density = field.concentrations.data();
    const auto* work = field.vessels.data();
    Kokkos::parallel_for("vascular_supply", RowRange(ExecutionSpace{}, 0, size), KOKKOS_LAMBDA(std::size_t row) {
        const auto entry = work[row];
        auto& concentration = density[entry.index];
        concentration += (entry.blood - concentration) * entry.fraction;
    });
}

void enqueue_fixed_field_faces(gpu_field& g)
{
    if (!g.fixed_face_blocks)
        return;
    const auto& grid = g.p;
    g.devices.dispatch(device_scope::primary, g.fixed_face_blocks, [&](const ExecutionSpace& space, auto, auto blocks) {
        set_fixed_faces(space, blocks * fixed_face_threads, g.fixed_faces.capacity(), g.concentrations.data(), grid.nx, grid.ny,
            grid.nz, grid.nv, g.fixed_faces.data());
    });
}

static void k_decay(const ExecutionSpace& space, std::size_t work_items, unsigned int first, real* field,
                    unsigned int voxels, const unsigned int* non_diffusing, unsigned int count, const real* decay)
{
    Kokkos::parallel_for("k_decay", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto voxel = first * diffusion_block + flat;
        if (voxel >= voxels)
            return;
        for (unsigned int i = 0; i < count; ++i)
            field[static_cast<std::size_t>(non_diffusing[i]) * voxels + voxel] *= decay[i];
    });
}

// Each thread owns one line in one substrate plane. Keep the field in XYZ
// order through all three sweeps, so adjacent Y/Z lines share memory transactions.
static void k_thomas_axis(const ExecutionSpace& space, std::size_t work_items, unsigned int first_block,
                          real* __restrict__ field, unsigned int voxels, unsigned int substrates, unsigned int length,
                          unsigned int stride, unsigned int lines, const real* __restrict__ denominator,
                          const real* __restrict__ coefficient, const real* __restrict__ diffusion,
                          const unsigned int* diffusing, unsigned int count)
{
    Kokkos::parallel_for("k_thomas_axis", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread = static_cast<std::size_t>(first_block) * diffusion_block + flat;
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
    });
}

// X lines are contiguous. A team transfers a square tile one row at a time,
// then each lane solves one line in the original order. The extra column
// keeps lanes on different banks during the transposed access.
using LineTeams = Kokkos::TeamPolicy<ExecutionSpace>;
static constexpr unsigned int tile_width = 32;

static void k_thomas_x(const ExecutionSpace& space, unsigned int teams, unsigned int first_block,
                       real* __restrict__ field, unsigned int voxels, unsigned int substrates, unsigned int length,
                       unsigned int lines, unsigned int tiles_per_plane, const real* __restrict__ denominator,
                       const real* __restrict__ coefficient, const real* __restrict__ diffusion,
                       const unsigned int* diffusing)
{
    const auto bytes = tile_width * (tile_width + 1) * sizeof(real);
    LineTeams policy(space, teams, tile_width);
    policy.set_scratch_size(0, Kokkos::PerTeam(bytes));
    Kokkos::parallel_for("k_thomas_x", policy, KOKKOS_LAMBDA(const LineTeams::member_type& team) {
        const auto lane = static_cast<unsigned int>(team.team_rank());
        const auto group = first_block + team.league_rank();
        const auto substrate = diffusing[group / tiles_per_plane];
        const auto first = static_cast<unsigned int>(group % tiles_per_plane) * tile_width;
        const auto rows = lines - first < tile_width ? lines - first : tile_width;
        auto* plane = field + static_cast<std::size_t>(substrate) * voxels + first * length;
        auto* tile = static_cast<real (*)[tile_width + 1]>(team.team_shmem().get_shmem(bytes));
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
            team.team_barrier();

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
            team.team_barrier();
            #pragma unroll
            for (unsigned int row = 0; row < tile_width; ++row)
                if (row < rows && column < length)
                    plane[row * length + column] = tile[row][lane];
            team.team_barrier();
        }
    });
}

// A team stages 32 complete lines and their two coefficient arrays. An odd
// stride assigns adjacent lanes to different banks in the two serial sweeps.
constexpr unsigned int max_cached_line = 128;

static constexpr std::size_t line_storage(unsigned int length)
{
    return (tile_width * (length | 1u) + 2 * length) * sizeof(real);
}

template<bool Load>
static KOKKOS_FUNCTION void transpose_lines(unsigned int lane, real* plane, real* tile, unsigned int pitch,
                                        unsigned int length, unsigned int rows)
{
    // All lanes advance by the same chunk. A partial last chunk still needs
    // every active column to transfer every row, even in a short final team.
    for (unsigned int base = 0; base < length; base += tile_width)
    {
        const auto x = base + lane;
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

template <bool Contiguous>
static void k_thomas_lines(const ExecutionSpace& space, unsigned int teams, unsigned int first_block,
                           real* __restrict__ field, unsigned int voxels, unsigned int substrates, unsigned int length,
                           unsigned int stride, unsigned int lines, const real* __restrict__ denominator,
                           const real* __restrict__ coefficient, const real* __restrict__ diffusion,
                           const unsigned int* diffusing, unsigned int groups)
{
    const auto bytes = line_storage(length);
    LineTeams policy(space, teams, tile_width);
    policy.set_scratch_size(0, Kokkos::PerTeam(bytes));
    Kokkos::parallel_for("k_thomas_lines", policy, KOKKOS_LAMBDA(const LineTeams::member_type& team) {
        const auto group = first_block + team.league_rank();
        const auto lane = static_cast<unsigned int>(team.team_rank());
        const auto substrate = diffusing[group / groups];
        const auto first = (group % groups) * tile_width;
        const auto rows = lines - first < tile_width ? lines - first : tile_width;
        auto* plane = field + static_cast<std::size_t>(substrate) * voxels;
        const auto scale = diffusion[substrate];
        auto* tile = static_cast<real*>(team.team_shmem().get_shmem(bytes));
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
            transpose_lines<true>(lane, plane + first * length, tile, pitch, length, rows);
        else if (lane < rows)
        {
            #pragma unroll 16
            for (unsigned int i = 0; i < length; ++i)
                values[i] = plane[origin + i * stride];
        }
        team.team_barrier();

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
            team.team_barrier();
            transpose_lines<false>(lane, plane + first * length, tile, pitch, length, rows);
        }
        else if (lane < rows)
        {
            #pragma unroll 16
            for (unsigned int i = 0; i < length; ++i)
                plane[origin + i * stride] = values[i];
        }
    });
}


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
        g->devices.dispatch(g->transport, (grid.nv - 1) / block + 1, [&](const ExecutionSpace& space, auto first, auto blocks) {
            k_decay(space, static_cast<std::size_t>(blocks) * block,
                first, g->concentrations.data(), grid.nv, g->non_diffusing.data(), g->nn, g->decay.data());
        });
    }
    if (g->mesh.active())
    {
        g->mesh.diffuse(*g);
        return;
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
        const auto groups = 1 + (lines - 1) / tile_width;
        const auto team_count = static_cast<std::size_t>(groups) * g->nd;
        const bool tiled = ExecutionSpace{}.concurrency() >= tile_width &&
                           team_count <= static_cast<std::size_t>(std::numeric_limits<int>::max());
        // Short lines do too little work to amortize staging. Longer lines
        // keep the streaming kernels' bounded shared-memory footprint.
        if (tiled && sizeof(real) == 4 && length >= 16 && length <= max_cached_line)
        {
            g->devices.dispatch(g->transport, groups * g->nd, [&](const ExecutionSpace& space, auto first, auto blocks) {
                k_thomas_lines<x_axis>(space, blocks, first, g->concentrations.data(),
                    grid.nv, grid.ns, length, stride, lines, denominator, coefficient,
                    g->diffusion_scale.data(), g->diffusing.data(), groups);
            });
            return;
        }
        if (tiled && x_axis && length >= tile_width)
        {
            g->devices.dispatch(g->transport, team_count, [&](const ExecutionSpace& space, auto first, auto blocks) {
                k_thomas_x(space, blocks, first, g->concentrations.data(), grid.nv, grid.ns, length, lines,
                    groups, denominator, coefficient, g->diffusion_scale.data(), g->diffusing.data());
            });
            return;
        }
        const auto work = static_cast<std::size_t>(lines) * g->nd;
        g->devices.dispatch(g->transport, (work + block - 1) / block, [&](const ExecutionSpace& space, auto first, auto blocks) {
            k_thomas_axis(space, static_cast<std::size_t>(blocks) * block,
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
    if (g->circulation.active()) g->circulation.transport(g->concentrations.data(), g->liquid.capture());
    if (g->column.active()) g->column.advance_surface(g->concentrations.data(), g->liquid.capture(), g->mesh.section());
    const auto enforce_after_lod = finalization == fixed_face_finalization::after_lod;
    if (g->fixed_face_blocks)
        enqueue_diffusion<true>(g, enforce_after_lod);
    else
        enqueue_diffusion<false>(g, true);
    if (!g->mesh.active() && g->column.layered() && g->nd) g->column.diffuse(*g);
}
} // namespace BioFVM
