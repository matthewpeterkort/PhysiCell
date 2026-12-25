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
#include <utility>
#include <vector>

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

namespace
{
using namespace BioFVM;
using PhysiCell::observation_group;
struct ExpectedColumn
{
    std::string label, units;
    real first, second;
};

template<class Family> struct Sentinels;

template<> struct Sentinels<PhysiCell::metabolic_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot)
    {
        snapshot.metabolic_columns = {{1, 1, metabolic_direction::release}, {0, 1, metabolic_direction::uptake},
                                      {2, 1, metabolic_direction::consumption}};
        snapshot.metabolic_rates = {1, 2, 3, 4, 5, 6};
        return {{"metabolic_release_B", "fmol/min", 1, 4}, {"metabolic_uptake_A", "fmol/min", 2, 5},
                {"metabolic_consumption_C", "fmol/min", 3, 6}};
    }
};

template<> struct Sentinels<PhysiCell::chromatin_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot)
    {
        snapshot.locus_names = {"X", "Y"};
        snapshot.chromatin = {{.25, .125}, {.0625, .5}, {.375, .5}, {.125, .25}};
        return {{"chromatin_accessible_X", "none", .625, .125}, {"chromatin_reversible_X", "none", .25, .375},
                {"chromatin_persistent_X", "none", .125, .5}, {"chromatin_accessible_Y", "none", .4375, .625},
                {"chromatin_reversible_Y", "none", .0625, .125}, {"chromatin_persistent_Y", "none", .5, .25}};
    }
};

template<> struct Sentinels<PhysiCell::hypoxia_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot)
    {
        snapshot.tracks_hypoxia = true;
        snapshot.hypoxia_memory = {.25, .75};
        return {{"hypoxia_memory", "none", .25, .75}};
    }
};

template<observation_group Group> void check_columns()
{
    resident_snapshot snapshot{};
    const PhysiCell::Snapshot_Observations observations{snapshot};
    observations.visit<Group>([](auto, auto, auto) { ADD_FAILURE() << "Disabled column"; });
    std::vector<ExpectedColumn> expected;
    observations.each<Group>([&]<class Family> {
        auto columns = Sentinels<Family>::setup(snapshot);
        ASSERT_FALSE(columns.empty());
        expected.insert(expected.end(), columns.begin(), columns.end());
    });
    ASSERT_FALSE(expected.empty());
    const std::vector<std::string> fields{"A", "B", "C"};
    std::size_t labels = 0;
    observations.visit<Group>([&](auto name, const char* units, auto) {
        const auto& column = expected.at(labels++);
        EXPECT_EQ(column.label, name(fields));
        EXPECT_EQ(column.units, units);
    });
    EXPECT_EQ(labels, expected.size());
    const auto check_row = [&](unsigned slot) {
        std::size_t values = 0;
        observations.visit<Group>([&](auto, auto, auto read) {
            const auto& column = expected.at(values++);
            EXPECT_EQ(slot ? column.second : column.first, read(slot)) << column.label;
        });
        EXPECT_EQ(values, labels);
    };
    snapshot.cells.resize(2);
    check_row(0);
    check_row(1);
    snapshot.projected.resize(2);
    snapshot.profile_indices = {0, 0};
    check_row(1);
    snapshot.projected.clear();
    snapshot.imports.types = {1, 0};
    snapshot.seed_types.resize(2);
    check_row(0);
    check_row(1);
    if constexpr (Group == observation_group::metabolism)
    {
        snapshot.metabolic_rates.clear();
        observations.visit<Group>([](auto, auto, auto read) { EXPECT_EQ(read(1), 0); });
    }
}
}

TEST(SnapshotObservations, EveryGroupHasIndependentLabelsUnitsAndRows)
{
    []<std::size_t... I>(std::index_sequence<I...>) {
        (check_columns<static_cast<observation_group>(I)>(), ...);
    }(std::make_index_sequence<static_cast<unsigned>(observation_group::count)>{});
}
