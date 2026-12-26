#include "initial_tissue.h"
#include "physicell_api/plate_generated.h"
#include "simulation/model/initial_tissue.h"
#include "simulation/precision.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>
#include <utility>

namespace PhysiCell
{
namespace
{
using Grid = physicell_api::CellLatticeT;
using Index = std::array<std::size_t, 3>;

std::size_t grid_size(const Grid& grid)
{
    if (grid.counts.size() != 3 || grid.origin_um.size() != 3 || grid.spacing_um.size() != 3)
        throw std::invalid_argument("Lattice counts, origin_um and spacing_um require three components");
    std::size_t size = 1;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto count = grid.counts[axis];
        if (count <= 0 || size > std::numeric_limits<int>::max() / count)
            throw std::invalid_argument("Lattice counts must be positive and fit the cell index range");
        size *= count;
        const double spacing = grid.spacing_um[axis];
        const double origin = grid.origin_um[axis];
        if (!(spacing > 0) || !std::isfinite(spacing) || !std::isfinite(origin) ||
            !std::isfinite(origin + (count - 1) * spacing))
            throw std::invalid_argument("Lattice requires finite coordinates and positive spacing_um");
    }
    return size;
}

std::size_t population_size(const Grid& grid, std::size_t capacity)
{
    if (grid.groups.empty() == grid.cell_type.empty())
        throw std::invalid_argument("Lattice requires exactly one of cell_type or groups");
    if (grid.groups.empty())
        return capacity;
    std::size_t size = 0;
    for (const auto& group : grid.groups)
    {
        const auto count = required(group->count, "count");
        required(group->cell_type, "cell_type");
        if (count <= 0 || std::cmp_greater(count, capacity - size))
            throw std::invalid_argument("Lattice group counts must be positive and fit the grid");
        size += count;
    }
    return size;
}

Index indices(const Grid& grid, std::size_t site)
{
    const auto nx = std::size_t(grid.counts[0]);
    const auto ny = std::size_t(grid.counts[1]);
    return {site % nx, site / nx % ny, site / nx / ny};
}

auto center_rank(const Grid& grid, std::size_t site)
{
    const auto index = indices(grid, site);
    double squared = 0;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const double delta = (index[axis] - (grid.counts[axis] - 1) * 0.5) * grid.spacing_um[axis];
        squared += delta * delta;
    }
    return std::pair{squared, index};
}

std::vector<double> samples(const physicell_api::LatticeDatumT& datum, std::size_t count, std::mt19937_64& rng)
{
    if (bool(datum.uniform_integer) == bool(datum.gaussian))
        throw std::invalid_argument("Lattice custom data requires exactly one of uniform_integer or gaussian");
    std::vector<double> values(count);
    if (const auto& range = datum.uniform_integer)
    {
        const auto low = checked_integer(required(range->min, "min"));
        const auto high = checked_integer(required(range->max, "max"));
        if (low > high)
            throw std::invalid_argument("Lattice uniform_integer requires min <= max");
        std::uniform_int_distribution<int> draw(low, high);
        std::ranges::generate(values, [&] { return draw(rng); });
    }
    else
    {
        const auto& normal = *datum.gaussian;
        const auto mean = required(normal.mean, "mean");
        const auto sigma = required(normal.sigma, "sigma");
        if (!std::isfinite(mean) || !std::isfinite(sigma) || sigma <= 0 ||
            (normal.floor && !std::isfinite(*normal.floor)))
            throw std::invalid_argument("Lattice gaussian requires finite parameters and positive sigma");
        std::normal_distribution<double> draw(mean, sigma);
        std::ranges::generate(values, [&] {
            const auto value = draw(rng);
            return normal.floor ? std::max(value, *normal.floor) : value;
        });
    }
    for (const auto value : values)
        if (!(std::abs(value) <= BioFVM::largest_real))
            throw std::invalid_argument("Lattice sample outside simulation precision");
    return values;
}
} // namespace

std::vector<Initial_Cell_Record> expand_lattice(const Grid& grid, bool planar)
{
    const auto capacity = grid_size(grid);
    if (planar && (grid.counts[2] != 1 || grid.origin_um[2] != 0))
        throw std::invalid_argument("A planar lattice requires one layer at z = 0");
    const auto count = population_size(grid, capacity);
    const bool shuffle = grid.shuffle.value_or(false);
    if ((shuffle || !grid.custom_data.empty()) && !grid.seed)
        throw std::invalid_argument("Random lattice placement requires a seed");
    std::mt19937_64 rng(grid.seed.value_or(0));
    const bool centered = grid.nearest_center.value_or(false);
    std::vector<std::size_t> sites(centered ? capacity : count);
    std::iota(sites.begin(), sites.end(), std::size_t{0});
    if (centered)
    {
        std::ranges::partial_sort(sites, sites.begin() + count, {}, [&](auto site) { return center_rank(grid, site); });
        sites.resize(count);
    }
    if (shuffle)
        std::ranges::shuffle(sites, rng);

    std::vector<Initial_Cell_Record> cells(count);
    std::size_t row = 0;
    const auto place = [&](const std::string& type, std::size_t number) {
        for (std::size_t i = 0; i < number; ++i, ++row)
        {
            auto& cell = cells[row];
            cell.cell_type = type;
            const auto index = indices(grid, sites[row]);
            for (std::size_t axis = 0; axis < 3; ++axis)
                cell.position[axis] = grid.origin_um[axis] + index[axis] * grid.spacing_um[axis];
        }
    };
    if (grid.groups.empty())
        place(grid.cell_type, count);
    for (const auto& group : grid.groups)
        place(group->cell_type, *group->count);

    std::set<std::string> names;
    for (const auto& datum : grid.custom_data)
    {
        if (datum->name.empty() || !names.insert(datum->name).second)
            throw std::invalid_argument("Lattice custom data requires unique nonempty names");
        const bool shared = datum->share_z.value_or(false);
        const auto values = samples(*datum, shared ? capacity / grid.counts[2] : count, rng);
        for (std::size_t i = 0; i < count; ++i)
            cells[i].overrides.emplace_back("custom:" + datum->name, values[shared ? sites[i] % values.size() : i]);
    }
    return cells;
}
} // namespace PhysiCell
