#pragma once

#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace PhysiCell
{
// An absent list preserves the original matrix. An empty list keeps only well totals.
using Flux_Columns = std::optional<std::vector<std::string>>;

struct Flux_Projection
{
    struct Column
    {
        std::size_t index;
        bool rate;
        std::string label;
    };
    bool selected;
    std::vector<Column> columns;

    Flux_Projection(std::span<const std::string> names, const Flux_Columns& requested)
        : selected(requested.has_value())
    {
        if (!selected) return;
        std::unordered_set<std::string> pending(requested->begin(), requested->end());
        if (pending.size() != requested->size())
            throw std::invalid_argument("Duplicate save.full_data.flux_columns entry");
        for (std::size_t i = 0; i < names.size(); ++i)
            for (bool rate : {true, false})
            {
                auto label = (rate ? "chemical_rate_" : "chemical_extent_") + names[i];
                if (pending.erase(label))
                    columns.push_back({i, rate, std::move(label)});
            }
        if (!pending.empty())
            throw std::invalid_argument("Unknown or unrecorded flux column " + *pending.begin());
    }
};
}
