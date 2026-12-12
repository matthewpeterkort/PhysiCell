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

// All windows share one layout. Reserve room for the densest single layer
// and the largest halo before widening any earlier window.
inline slab_layout plan_slabs(std::span<const unsigned int> offsets, unsigned int halo,
    std::size_t available, std::size_t geometry_bytes, std::size_t force_bytes,
    std::vector<resident_slab_rows>& plan)
{
    constexpr unsigned int width = 16;
    const auto layers = static_cast<unsigned int>(offsets.size() - 1);
    const auto window = [&](unsigned int first, unsigned int end) {
        return resident_slab_rows{offsets[first > halo ? first - halo : 0u], offsets[first],
                                  offsets[end], offsets[std::min(end + halo, layers)]};
    };
    const auto bytes = [&](slab_layout shape) {
        return shape.geometry * geometry_bytes + shape.forces * force_bytes;
    };

    plan.clear();
    slab_layout shape;
    if (force_bytes)
    {
        for (unsigned int z = 0; z < layers; ++z)
            shape = shape.include(window(z, z + 1));
        if (bytes(shape) > available)
            throw std::runtime_error("Multi-GPU mechanics cannot fit one layer with its halo and forces. "
                "Required " + std::to_string(bytes(shape)) + " bytes, available " +
                std::to_string(available) + ". Use more GPU memory or reduce the population.");
    }

    for (unsigned int start = 0; start < layers;)
    {
        auto end = std::min(start + width, layers);
        while (end > start + 1 && bytes(shape.include(window(start, end))) > available)
            --end;
        const auto rows = window(start, end);
        shape = shape.include(rows);
        if (bytes(shape) > available)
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
