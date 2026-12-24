#include "simulation/mechanics/voronoi/dissipation.h"

#include <limits>
#include <stdexcept>

namespace BioFVM::voronoi
{
void dissipation_system::reserve(std::size_t capacity)
{
    // The graph of positive-length interfaces is planar. Store both
    // directions of every edge, allowing any individual cell degree.
    if (capacity > std::numeric_limits<std::size_t>::max() / 6)
        throw std::length_error("Sheet interface capacity overflows size_t");
    rows.reserve(capacity);
    edges.reserve(6 * capacity);
}

namespace
{
struct device_rows
{
    RowRange range;

    template<class Body>
    void reduce(const char* label, Body body, double& sum) const
    {
        Kokkos::parallel_reduce(label, range, body, sum);
    }

    template<class Body>
    void each(const char* label, Body body) const
    {
        Kokkos::parallel_for(label, range, body);
    }
};
}

void dissipation_system::solve(std::size_t count)
{
    solve_balance(count, rows.data(), edges.data(), device_rows{RowRange(ExecutionSpace{}, 0, count)});
}
} // namespace BioFVM::voronoi
