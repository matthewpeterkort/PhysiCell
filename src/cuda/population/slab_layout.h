#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace BioFVM
{
struct resident_slab_rows
{
    unsigned int first, center, center_end, end;
};

struct slab_layout
{
    unsigned int geometry = 0, forces = 0;

    slab_layout include(resident_slab_rows rows) const
    {
        return {std::max(geometry, rows.end - rows.first),
                std::max(forces, rows.center_end - rows.center)};
    }
};

struct slab_storage
{
    std::size_t position_bytes, pair_bytes, force_bytes, alignment = 1;

    std::size_t required(slab_layout shape) const
    {
        const auto aligned = [&](std::size_t bytes) {
            return (bytes + alignment - 1) / alignment * alignment;
        };
        return 2 * aligned(shape.geometry * position_bytes) + aligned(shape.geometry * pair_bytes) +
               aligned(shape.forces * force_bytes);
    }
};

// All windows share one layout. Reserve room for the densest single layer
// and the largest halo before widening any earlier window.
inline slab_layout plan_slabs(std::span<const unsigned int> offsets, unsigned int halo,
    std::size_t available, slab_storage storage,
    std::vector<resident_slab_rows>& plan)
{
    constexpr unsigned int width = 16;
    const auto layers = static_cast<unsigned int>(offsets.size() - 1);
    const auto window = [&](unsigned int first, unsigned int end) {
        return resident_slab_rows{offsets[first > halo ? first - halo : 0u], offsets[first],
                                  offsets[end], offsets[std::min(end + halo, layers)]};
    };

    plan.clear();
    slab_layout shape;
    if (storage.force_bytes)
    {
        for (unsigned int z = 0; z < layers; ++z)
            shape = shape.include(window(z, z + 1));
        if (storage.required(shape) > available)
            throw std::runtime_error("Multi-GPU mechanics cannot fit one layer with its halo and forces. "
                "Required " + std::to_string(storage.required(shape)) + " bytes, available " +
                std::to_string(available) + ". Use more GPU memory or reduce the population.");
    }

    for (unsigned int start = 0; start < layers;)
    {
        auto end = std::min(start + width, layers);
        while (end > start + 1 && storage.required(shape.include(window(start, end))) > available)
            --end;
        const auto rows = window(start, end);
        shape = shape.include(rows);
        if (storage.required(shape) > available)
        {
            // Only layouts with a separate velocity buffer or one GPU
            // can switch to full geometry without a slow peer update.
            plan.clear();
            return shape;
        }
        plan.push_back(rows);
        start = end;
    }
    return shape;
}
} // namespace BioFVM
