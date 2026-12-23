#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace PhysiCell::snapshot_paths
{
inline constexpr std::string_view initial = "initial";
inline constexpr std::string_view final = "final";
inline constexpr std::string_view numbered_prefix = "output";
inline constexpr std::string_view lineage_events = "lineage.csv";
inline constexpr std::string_view fate_events = "cell_fate.csv";
inline constexpr std::string_view medium_events = "medium_events.csv";
inline constexpr std::string_view wash_cells = "wash_cells.csv";
inline constexpr std::string_view wash_cargo = "wash_cargo.csv";
inline constexpr std::string_view run_summary = "run.json";

enum class File
{
    manifest, cells, mesh, legacy_field, concentrations, profiles, defaults, ids, attack_target_ids,
    neighbors, springs, legacy_neighbors, legacy_attached, legacy_springs, lineage, extracellular, well_columns, count
};

inline constexpr auto suffixes = std::to_array<std::string_view>({
    ".json", "_cells.mat", "_mesh0.mat", "_microenvironment0.mat", "_concentrations.bin",
    "_cell_profiles.bin", "_cell_defaults.bin", "_ids.bin", "_attack_target_ids.bin",
    "_neighbors.bin", "_springs.bin", "_cell_neighbor_graph.txt", "_attached_cells_graph.txt",
    "_spring_attached_cells_graph.txt", "_lineage.bin", "_extracellular.bin", "_well_columns.bin",
});
static_assert(suffixes.size() == static_cast<std::size_t>(File::count));

inline std::string path(std::string_view base, File file)
{
    return std::string(base).append(suffixes.at(static_cast<std::size_t>(file)));
}

inline bool is_snapshot_base(std::string_view base)
{
    return base == initial || base == final ||
        (base.starts_with(numbered_prefix) && base.size() > numbered_prefix.size() &&
         base.find_first_not_of("0123456789", numbered_prefix.size()) == std::string_view::npos);
}

inline bool matches_file(std::string_view name, std::string_view suffix)
{
    return name.ends_with(suffix) && is_snapshot_base(name.substr(0, name.size() - suffix.size()));
}

inline bool is_manifest(std::string_view name)
{
    return matches_file(name, suffixes[static_cast<std::size_t>(File::manifest)]);
}

inline bool is_snapshot_file(std::string_view name)
{
    return std::any_of(suffixes.begin(), suffixes.end(),
        [name](std::string_view suffix) { return matches_file(name, suffix); });
}
}
