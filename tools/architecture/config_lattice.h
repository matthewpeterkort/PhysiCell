#pragma once
#include "config_source.h"
#include <array>
#include <numeric>
#include <limits>

namespace audit
{
struct PlacementRow
{
    string cell;
    std::array<double, 3> position{};
};

struct LatticeProof
{
    std::array<std::size_t, 3> counts{};
    std::array<double, 3> origin{}, spacing{};
    std::size_t groups = 0;
    bool centered = false;
};

inline bool same_coordinate(double a, double b)
{
    return a == b && std::signbit(a) == std::signbit(b);
}

inline constexpr std::size_t minimum_lattice_rows = 128;

inline std::optional<LatticeProof> prove_lattice(const std::vector<PlacementRow>& rows, double singleton_spacing, bool planar)
{
    if (rows.size() < minimum_lattice_rows || !(singleton_spacing > 0))
        return {};
    LatticeProof grid;
    for (std::size_t i = 0; i < rows.size(); ++i)
        if (i == 0 || rows[i].cell != rows[i - 1].cell)
            ++grid.groups;
    if (grid.groups > 16 || rows.size() < 8 * grid.groups)
        return {};

    std::size_t capacity = 1;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        std::set<double> coordinates;
        for (const auto& row : rows)
        {
            if (!std::isfinite(row.position[axis]))
                return {};
            coordinates.insert(row.position[axis]);
        }
        const auto count = coordinates.size();
        const auto origin = *coordinates.begin();
        const auto spacing = count > 1 ? *std::next(coordinates.begin()) - origin : singleton_spacing;
        if (!std::isfinite(spacing) || !(spacing > 0) ||
            capacity > static_cast<std::size_t>(std::numeric_limits<int>::max()) / count)
            return {};
        std::size_t index = 0;
        for (auto coordinate : coordinates)
            if (!same_coordinate(origin + index++ * spacing, coordinate))
                return {};
        grid.counts[axis] = count;
        grid.origin[axis] = origin;
        grid.spacing[axis] = spacing;
        capacity *= count;
    }
    if (capacity < rows.size() || (planar && (grid.counts[2] != 1 || grid.origin[2] != 0)))
        return {};

    const auto indices = [&](auto site) {
        const auto nx = grid.counts[0], ny = grid.counts[1];
        return std::array{site % nx, site / nx % ny, site / nx / ny};
    };
    const auto matches = [&](std::size_t row, std::size_t site) {
        const auto index = indices(site);
        for (std::size_t axis = 0; axis < 3; ++axis)
            if (!same_coordinate(grid.origin[axis] + index[axis] * grid.spacing[axis], rows[row].position[axis]))
                return false;
        return true;
    };
    std::vector<std::size_t> sites(rows.size());
    std::iota(sites.begin(), sites.end(), std::size_t{0});
    if (std::ranges::all_of(sites, [&](auto i) { return matches(i, i); }))
        return grid;

    // Only rank candidate grids inferred from the authored coordinates.
    // Oversized sparse envelopes cannot prove a compact, exact replacement.
    if (capacity / rows.size() > 8)
        return {};
    sites.resize(capacity);
    std::iota(sites.begin(), sites.end(), std::size_t{0});
    std::ranges::partial_sort(sites, sites.begin() + rows.size(), {}, [&](auto site) {
        const auto index = indices(site);
        double squared = 0;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const auto delta = (index[axis] - (grid.counts[axis] - 1) * 0.5) * grid.spacing[axis];
            squared += delta * delta;
        }
        return std::pair{squared, index};
    });
    for (std::size_t i = 0; i < rows.size(); ++i)
        if (!matches(i, sites[i]))
            return {};
    grid.centered = true;
    return grid;
}

inline Words split_csv(std::string_view row, char delimiter = ',')
{
    Words fields;
    for (;;)
    {
        const auto split = row.find(delimiter);
        fields.emplace_back(row.substr(0, split));
        if (split == row.npos)
            return fields;
        row.remove_prefix(split + 1);
    }
}

inline std::vector<PlacementRow> placement_csv(const string& csv, const Names& names,
                                               const std::map<string, string>& ids)
{
    std::istringstream stream(csv);
    std::vector<PlacementRow> rows;
    string line;
    if (!std::getline(stream, line))
        return {};
    if (line.ends_with('\r')) line.pop_back();
    const bool named = split_csv(line) == Words{"x", "y", "z", "type"};
    if (named && !std::getline(stream, line))
        return {};
    do
    {
        if (line.ends_with('\r')) line.pop_back();
        auto fields = split_csv(line);
        if (fields.size() != 4 || !(named ? names.contains(fields[3]) : ids.contains(fields[3])))
            return {};
        PlacementRow row{named ? fields[3] : ids.at(fields[3])};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const auto coordinate = ConfigNode(ConfigNode::number, 1, fields[axis]).numeric();
            if (!coordinate)
                return {};
            row.position[axis] = *coordinate;
        }
        rows.push_back(row);
    } while (std::getline(stream, line));
    return rows;
}
} // namespace audit
