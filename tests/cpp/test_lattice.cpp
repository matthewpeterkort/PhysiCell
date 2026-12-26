#include "io/input/model_config.h"
#include "simulation/model/initial_tissue.h"
#include "simulation/population/input/initial_tissue.h"
#include "../../tools/architecture/config_lattice.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <numbers>
#include <cmath>
#include <set>

namespace
{
using namespace PhysiCell;
using Position = std::array<double, 3>;

TEST(Lattice, PlanarRowsAndInvalidDimensions)
{
    physicell_api::CellLatticeT grid;
    grid.cell_type = "A";
    grid.counts = {3, 2, 1};
    grid.origin_um = {-2, 1, 0};
    grid.spacing_um = {2, 3, 1};
    const auto cells = expand_lattice(grid, true);
    ASSERT_EQ(cells.size(), 6);
    EXPECT_EQ(cells[1].position, (Position{0, 1, 0}));
    EXPECT_EQ(cells[3].position, (Position{-2, 4, 0}));
    EXPECT_TRUE(cells[5].overrides.empty());
    grid.counts[2] = 2;
    EXPECT_THROW(expand_lattice(grid, true), std::invalid_argument);
    grid.counts = {2147483647, 2, 1};
    EXPECT_THROW(expand_lattice(grid, true), std::invalid_argument);
    grid.counts = {3, 2};
    EXPECT_THROW(expand_lattice(grid, true), std::invalid_argument);
}

TEST(Lattice, CompactnessProofMatchesEngineOrderAndCoordinates)
{
    for (const bool centered : {false, true})
    {
        physicell_api::CellLatticeT grid;
        grid.counts = {20, 20, 1};
        grid.origin_um = {-10, -5, 0};
        grid.spacing_um = {0.5, 0.25, 3};
        grid.nearest_center = centered;
        for (const auto* name : {"first", "second"})
        {
            auto group = std::make_unique<physicell_api::LatticeGroupT>();
            group->cell_type = name;
            group->count = 200;
            grid.groups.push_back(std::move(group));
        }
        const auto original = expand_lattice(grid, true);
        std::vector<audit::PlacementRow> authored;
        for (const auto& cell : original)
            authored.push_back({cell.cell_type, cell.position});
        const auto proof = audit::prove_lattice(authored, 20, true);
        ASSERT_TRUE(proof);
        EXPECT_EQ(proof->groups, 2u);
        EXPECT_EQ(proof->centered, centered);

        grid.counts.assign(proof->counts.begin(), proof->counts.end());
        grid.origin_um.assign(proof->origin.begin(), proof->origin.end());
        grid.spacing_um.assign(proof->spacing.begin(), proof->spacing.end());
        const auto reconstructed = expand_lattice(grid, true);
        ASSERT_EQ(reconstructed.size(), original.size());
        for (std::size_t row = 0; row < reconstructed.size(); ++row)
        {
            EXPECT_EQ(reconstructed[row].cell_type, original[row].cell_type);
            EXPECT_EQ(reconstructed[row].position, original[row].position);
        }
    }
}

TEST(Lattice, SlabProfiles)
{
    const Model_Config model("examples/glioblastoma/model.yaml");
    auto grid = *model.object().initial->lattice;
    const auto cells = expand_lattice(grid, false);
    ASSERT_EQ(cells.size(), 80000);
    const double spacing = 1.5 * std::cbrt(3 * 2494 / (4 * std::numbers::pi));
    std::set<double> levels;
    double sum = 0;
    double squares = 0;
    for (std::size_t i = 0; i < cells.size(); ++i)
    {
        const auto& cell = cells[i];
        ASSERT_EQ(cell.cell_type, "cancer_cell");
        ASSERT_NEAR(cell.position[0], (i % 100 - 49.5) * spacing, 5e-9);
        ASSERT_NEAR(cell.position[1], (i / 100 % 80 - 39.5) * spacing, 5e-9);
        ASSERT_NEAR(cell.position[2], (i / 8000 - 4.5) * spacing, 5e-9);
        ASSERT_EQ(cell.overrides.size(), 4);
        for (int j = 0; j < 3; ++j)
        {
            const double value = cell.overrides[j].second;
            ASSERT_TRUE(value >= 0 && value <= 100 && std::trunc(value) == value);
            levels.insert(value);
            ASSERT_EQ(value, cells[i % 8000].overrides[j].second);
        }
        ASSERT_EQ(cell.overrides.back().first, "custom:oncoprotein");
        const double value = cell.overrides.back().second;
        ASSERT_GE(value, 0);
        sum += value;
        squares += value * value;
    }
    EXPECT_EQ(levels.size(), 101);
    const auto mean = sum / cells.size();
    EXPECT_NEAR(mean, 1, 0.01);
    EXPECT_NEAR(std::sqrt(squares / cells.size() - mean * mean), 0.25, 0.01);
    EXPECT_NE(cells[0].overrides.back(), cells[8000].overrides.back());
    grid.counts = {2, 2, 2};
    const auto first = expand_lattice(grid, false);
    EXPECT_EQ(first.back().overrides, expand_lattice(grid, false).back().overrides);
    grid.seed = 18;
    EXPECT_NE(first.back().overrides, expand_lattice(grid, false).back().overrides);
}

TEST(Lattice, ShuffledDoseUsesNearestSitesWithLexicographicTies)
{
    const Model_Config model("examples/glioblastoma/model.yaml");
    auto grid = *model.object().insertions.at(0)->lattice;
    const auto cells = expand_lattice(grid, false);
    const auto repeat = expand_lattice(grid, false);
    ASSERT_EQ(cells.size(), 300);
    grid.seed = 18;
    const auto changed = expand_lattice(grid, false);
    EXPECT_FALSE(std::ranges::equal(cells, changed, {}, &Initial_Cell_Record::position, &Initial_Cell_Record::position));
    std::set<std::pair<int, Position>> expected;
    for (int x = -5; x <= 5; ++x)
        for (int y = -5; y <= 5; ++y)
            for (int z = -5; z <= 5; ++z)
                expected.emplace(x*x + y*y + z*z, Position{9.0*x, 9.0*y, 9.0*z});
    std::set<Position> sites;
    for (std::size_t i = 0; i < cells.size(); ++i)
    {
        EXPECT_EQ(cells[i].cell_type, grid.groups.at(i / 100)->cell_type);
        EXPECT_EQ(cells[i].position, repeat[i].position);
        sites.insert(cells[i].position);
    }
    ASSERT_EQ(sites.size(), 300);
    for (const auto& entry : expected)
    {
        ASSERT_EQ(sites.erase(entry.second), 1);
        if (sites.empty())
            break;
    }
}
} // namespace
