#pragma once

#include "gpu/device_buffer.h"
#include "simulation/mechanics/voronoi/balance.h"

namespace BioFVM::voronoi
{
class dissipation_system
{
    device_buffer<dissipation_row> rows;
    device_buffer<dissipative_link> edges;

public:
    void reserve(std::size_t capacity);
    dissipation_row* nodes() { return rows.data(); }
    dissipative_link* links() { return edges.data(); }
    std::size_t link_capacity() const { return edges.capacity(); }
    void solve(std::size_t count);
};
} // namespace BioFVM::voronoi
