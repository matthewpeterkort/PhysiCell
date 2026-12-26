#include "simulation/population/state.h"
#include "simulation/mechanics/motion/directions.h"


#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace BioFVM
{
// Bounded readback for runs too large to export. A fingerprint is a useful
// regression signal but does not replace comparison of full observations.
struct state_observation
{
    std::uint64_t cells, field, volumes, invalid;
    cell_slot live, dead, outside, reassigned;
};

struct combine_observations
{
    KOKKOS_FUNCTION state_observation operator()(state_observation a, state_observation b) const
    {
        return {a.cells ^ b.cells, a.field ^ b.field, a.volumes ^ b.volumes, a.invalid + b.invalid, a.live + b.live,
                a.dead + b.dead, a.outside + b.outside, a.reassigned + b.reassigned};
    }
};

static void observe_state(const ExecutionSpace& space, std::size_t work_items, unsigned int first, unsigned int blocks,
                          resident_view view, const real* concentrations, std::size_t elements,
                          state_observation* partials)
{
    Kokkos::parallel_for("observe_state", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto block = first + flat;
        const auto row = block;
        const auto stride = blocks;
        state_observation result{};
        for (std::size_t i = row; i < view.control->count; i += stride)
        {
            const auto& cell = view.cells[i];
            const auto& location = view.locations[i];
            result.live += cell.death < 0;
            result.dead += cell.death >= 0;
            result.outside += cell.outside;
            result.reassigned += cell.id != i;
            auto hash = mix_random_bits((i << 32) | static_cast<std::uint32_t>(cell.id));
            if (const auto high_row = i >> 32)
                hash = mix_random_bits(hash ^ (high_row << 32));
            if (const auto high = cell.id >> 32)
                hash = mix_random_bits(hash ^ high);
            hash = mix_random_bits(hash ^ (static_cast<std::uint64_t>(cell.phase) << 32) ^ cell.type);
            hash = mix_random_bits(hash ^ static_cast<unsigned char>(cell.death));
            const auto observe = [&](double value) {
                result.invalid += !Kokkos::isfinite(value);
                hash = mix_random_bits(hash ^ Kokkos::bit_cast<std::uint64_t>(static_cast<double>(value)));
            };
            for (int axis = 0; axis < 3; ++axis)
                observe(view.kinematics.frame().world(location.position[axis], axis));
            for (const auto v : cell.kinematics.previous_velocity)
                observe(v);
            observe(cell.volume.total_volume);
            observe(cell.volume.radius);
            observe(cell.elapsed);
            result.cells ^= hash;
            const auto& volume = view.volume(i);
            observe(volume.nuclear);
            observe(volume.fluid);
            observe(volume.nuclear_solid);
            observe(volume.cytoplasmic_solid);
            result.volumes ^= hash;
        }
        for (std::size_t i = row; i < elements; i += stride)
        {
            const auto value = concentrations[i];
            result.invalid += !Kokkos::isfinite(value);
            result.field ^= mix_random_bits(mix_random_bits(i) ^
                Kokkos::bit_cast<std::uint64_t>(static_cast<double>(value)));
        }
        partials[block] = result;
    });
}

void report_resident_state(const gpu_resident_cells& p)
{
    constexpr unsigned int limit = 4096;
    const auto& values = p.field.concentrations;
    const auto blocks = std::min(limit, resident_blocks(std::max<std::size_t>(p.work_rows, values.capacity())));
    device_buffer<state_observation> partials;
    partials.reserve(blocks);
    p.field.devices.dispatch(blocks, [&](const ExecutionSpace& space, auto first, auto count) {
        observe_state(space, count, first, blocks, p.view, values.data(), values.capacity(), partials.data());
    });
    std::vector<state_observation> observations(blocks);
    partials.download(observations);
    state_observation result{};
    for (const auto& observation : observations)
        result = combine_observations{}(result, observation);
    std::clog << "CUDA state live " << result.live << " dead " << result.dead
              << " outside " << result.outside << " reassigned " << result.reassigned
              << " nonfinite " << result.invalid << " cells_hash " << result.cells
              << " volumes_hash " << result.volumes << " field_hash " << result.field << " diffusion_steps " << p.diffusion_epoch
              << " mechanics_steps " << p.mechanics_epoch << " phenotype_steps " << p.phenotype_epoch << '\n';
    if (p.hybrid_metabolism_stats.capacity())
    {
        hybrid_metabolism_diagnostics stats{};
        download_bytes(&stats, p.hybrid_metabolism_stats.data(), sizeof(stats));
        std::clog << "CUDA hybrid eligible " << stats.eligible << " leaders " << stats.leaders
                  << " comparisons " << stats.comparisons << " voxel_solves " << stats.voxel_solves
                  << " shared_saved " << (stats.eligible - stats.leaders) << '\n';
    }
    if (p.buffer_shared_stats.capacity())
    {
        buffer_shared_diagnostics stats{};
        download_bytes(&stats, p.buffer_shared_stats.data(), sizeof(stats));
        std::clog << "CUDA buffer_shared voxel_solves " << stats.voxel_solves << " cells " << stats.cells
                  << " cleared " << stats.cleared << '\n';
    }
    if (result.invalid)
        throw std::runtime_error("Non-finite value in final CUDA state");
}
} // namespace BioFVM
