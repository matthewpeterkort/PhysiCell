#include "io/snapshot/observations.h"
#include "io/snapshot/snapshot_cells.h"
#include "simulation/population/snapshot.h"
#include "io/snapshot/snapshot_projection.h"

#include <array>
#include <gtest/gtest.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <tuple>

TEST(SnapshotIds, TypedPayloadPreservesIdsBeyondFloatingPointPrecision)
{
    using namespace BioFVM;
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = std::filesystem::temp_directory_path() /
        ("physicell_snapshot_ids_" + std::to_string(suffix));
    std::filesystem::create_directories(directory);
    const auto base = (directory / "frame").string();

    resident_snapshot snapshot;
    resident_cell first{};
    resident_cell second{};
    resident_cell third{};
    first.id = 7;
    constexpr auto max_exact_id = std::uint64_t{1} << std::numeric_limits<real>::digits;
    second.id = max_exact_id + 1;
    third.id = (std::uint64_t{1} << 63) + 99;
    EXPECT_TRUE(PhysiCell::snapshot_id_matrix_value(max_exact_id) == static_cast<real>(max_exact_id));
    EXPECT_TRUE(std::isnan(PhysiCell::snapshot_id_matrix_value(second.id)));
    snapshot.cells = {first, second, third};
    snapshot.attacks = {{.target = 1}, {.target = 0}, {.target = gpu_no_contact}};

    const auto files = PhysiCell::write_snapshot_ids(base, snapshot);
    EXPECT_TRUE(files.cells == base + "_ids.bin");
    EXPECT_TRUE(files.attack_targets == base + "_attack_target_ids.bin");
    EXPECT_TRUE(files.attack_target_count == 1);

    std::array<gpu_cell_id, 3> ids{};
    std::ifstream id_input(files.cells, std::ios::binary);
    id_input.read(reinterpret_cast<char*>(ids.data()), sizeof(ids));
    EXPECT_TRUE(id_input && (ids == std::array<gpu_cell_id, 3>{7, second.id, third.id}));

    std::array<std::uint32_t, 3> target{};
    std::ifstream target_input(files.attack_targets, std::ios::binary);
    target_input.read(reinterpret_cast<char*>(target.data()), sizeof(target));
    EXPECT_TRUE(target_input && (target == std::array<std::uint32_t, 3>{0, static_cast<std::uint32_t>(second.id),
                                                                   static_cast<std::uint32_t>(second.id >> 32)}));

    resident_snapshot small;
    resident_cell cell{};
    cell.id = 42;
    small.cells.push_back(cell);
    small.attacks.push_back({.target = gpu_no_contact});
    const auto small_files = PhysiCell::write_snapshot_ids((directory / "small").string(), small);
    EXPECT_TRUE(small_files.attack_targets.empty() && small_files.attack_target_count == 0);

    std::filesystem::remove_all(directory);
}

TEST(SnapshotObservations, LabelsMatchDistinctSecondRowValues)
{
    using namespace BioFVM;
    resident_snapshot snapshot{};
    snapshot.metabolic_columns = {{1, 1, metabolic_direction::release}, {0, 1, metabolic_direction::uptake}};
    snapshot.metabolic_rates = {1, 2, 3, 4};
    snapshot.locus_names = {"site"};
    snapshot.chromatin = {{}, {.25, .125, .5}};
    snapshot.tracks_hypoxia = true;
    snapshot.hypoxia_memory = {0, .75};
    const PhysiCell::Snapshot_Observations observations{snapshot};
    const std::vector<std::string> fields{"A", "B"};
    using Column = std::tuple<std::string, std::string, real>;
    std::vector<Column> columns;
    const auto collect = [&](auto name, const char* units, auto read) {
        columns.emplace_back(name(fields), units, read(1));
    };
    observations.metabolic_fluxes(collect);
    observations.chromatin(collect);
    observations.hypoxia(collect);
    EXPECT_EQ(columns, (std::vector<Column>{{"metabolic_release_B", "fmol/min", 3},
        {"metabolic_uptake_A", "fmol/min", 4}, {"chromatin_accessible_site", "none", .625},
        {"chromatin_reversible_site", "none", .25}, {"chromatin_persistent_site", "none", .125},
        {"hypoxia_memory", "none", .75}}));
    columns.clear();
    snapshot.tracks_hypoxia = false;
    snapshot.metabolic_rates.clear();
    observations.hypoxia(collect);
    observations.metabolic_fluxes(collect);
    ASSERT_EQ(columns.size(), 2);
    EXPECT_EQ(std::get<2>(columns[0]), 0);
}
