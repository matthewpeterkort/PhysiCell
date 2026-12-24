#include "gpu/multi_gpu/stripes.h"
#include "simulation/population/snapshot.h"
#include "simulation/population/api.h"
#include "simulation/population/storage/control.h"
#include "simulation/mechanics/population/attacks/graph.h"

#include <array>
#include <gtest/gtest.h>
#include <cstdint>
#include <limits>
#include <vector>

TEST(Population, EachByteBelongsToTheExpectedMemoryStripe)
{
    using namespace BioFVM;
    EXPECT_TRUE(memory_stripes(0, 0).empty());
    EXPECT_TRUE(memory_stripes(12, 0) == std::vector<std::size_t>{12});
    EXPECT_TRUE(memory_stripes(12, 12) == std::vector<std::size_t>{12});
    const auto widths = memory_stripes(12, 7);
    // The partial last stripe models a column rounded to one device page.
    constexpr std::array<std::size_t, 6> sizes{7, 7, 7, 5, 5, 3};
    for (std::size_t offset = 0, i = 0; i < sizes.size(); ++i)
    {
        for (std::size_t j = 0; j < sizes[i]; ++j)
        {
            const auto [owner, bytes] = locate_stripe(widths, 3, offset++, 34);
            EXPECT_TRUE(owner == i % 3 && bytes == sizes[i] - j);
        }
    }
    EXPECT_TRUE(locate_stripe(widths, 3, 20, 21).bytes == 1);
}

TEST(Population, AttacksFollowRelocatedCells)
{
    using namespace BioFVM;
    std::array<resident_attack_state, 6> attacks{};
    std::array<attack_links, 6> links{};
    const resident_attack_graph graph{attacks.data(), links.data()};
    for (cell_slot slot = 0; slot < attacks.size(); ++slot)
        graph.seed(slot);

    graph.start(0, 4);
    graph.start(5, 4);
    graph.start(2, 4);
    graph.start(4, 3);
    graph.start(3, 5);
    graph.disconnect(1);
    graph.relocate(5, 1);
    EXPECT_TRUE(graph[3].target == 1 && graph[1].target == 4);
    graph.seed(5);
    graph.relocate(4, 5);
    EXPECT_TRUE(graph[0].target == 5 && graph[1].target == 5 && graph[2].target == 5);
    const auto previous_target = graph.stop(1);
    EXPECT_TRUE(previous_target == 5 && graph[1].target == gpu_no_contact);
    graph.disconnect(5);
    EXPECT_TRUE(graph[0].target == gpu_no_contact && graph[2].target == gpu_no_contact);
    EXPECT_TRUE(graph[3].target == 1 && graph[5].target == gpu_no_contact);
}
TEST(Population, SlotAndIdLimitsAreIndependent)
{
    static_assert(BioFVM::spring_row_offset(268'435'456, 16) == 4'294'967'296ULL);
    constexpr auto first_step = BioFVM::adams_bashforth_weights(0.25, 0);
    constexpr auto longer_step = BioFVM::adams_bashforth_weights(0.5, 0.25);
    static_assert(first_step.current == 0.375 && first_step.previous == -0.125);
    static_assert(longer_step.current == 1.0 && longer_step.previous == -0.5);
#if PHYSICELL_FP32
    static_assert(sizeof(BioFVM::real) == 4);
#else
    static_assert(sizeof(BioFVM::real) == 8);
#endif
    using BioFVM::cell_slot;
    using BioFVM::gpu_no_cell;
    using BioFVM::resident_control;
    constexpr auto signed_end = static_cast<unsigned int>(std::numeric_limits<std::int32_t>::max());

    resident_control large{.count = signed_end, .next_id = signed_end};
    EXPECT_TRUE(large.reserve_daughters(signed_end + 2, 2));
    EXPECT_TRUE(large.count == signed_end + 2 && large.next_id == large.count);

    if constexpr (sizeof(cell_slot) == 8)
    {
        constexpr auto previous_end = std::numeric_limits<std::uint32_t>::max();
        resident_control wide{.count = previous_end, .next_id = previous_end};
        const auto capacity = static_cast<cell_slot>(previous_end) + 2;
        ASSERT_TRUE(wide.reserve_daughters(capacity, 2));
        EXPECT_TRUE(wide.count == 4'294'967'297ULL && wide.next_id == wide.count);
        EXPECT_TRUE(!wide.reserve_daughters(capacity, 1) && wide.count == capacity);
    }

    // A compacted population can have very few occupied slots but very old IDs.
    resident_control crossing{.count = 1, .next_id = std::numeric_limits<std::uint32_t>::max() - 1};
    EXPECT_TRUE(crossing.reserve_daughters(5, 3));
    EXPECT_TRUE(crossing.count == 4 && crossing.next_id == (std::uint64_t{1} << 32) + 1);

    BioFVM::resident_snapshot snapshot;
    constexpr auto wide_id = (std::uint64_t{1} << 53) + 1;
    snapshot.projected.push_back({.id = wide_id});
    EXPECT_TRUE(snapshot.id(0) == wide_id);
    snapshot.projected.clear();
    BioFVM::resident_cell row{};
    row.id = wide_id;
    snapshot.cells.push_back(row);
    EXPECT_TRUE(snapshot.id(0) == wide_id);
    snapshot.streamed_ids = {crossing.next_id};
    EXPECT_TRUE(snapshot.id(0) == crossing.next_id);

    resident_control reused{.count = 1, .next_id = gpu_no_cell - 2};
    EXPECT_TRUE(reused.reserve_daughters(10, 2));
    EXPECT_TRUE(reused.count == 3 && reused.next_id == gpu_no_cell);
    EXPECT_TRUE(reused.reserve_daughters(10, 0));
    EXPECT_TRUE(!reused.reserve_daughters(10, 1));
    EXPECT_TRUE(reused.exhausted && reused.ids_exhausted);
    EXPECT_TRUE(reused.count == 3 && reused.next_id == gpu_no_cell);

    resident_control no_room{.count = 8, .next_id = 15};
    EXPECT_TRUE(!no_room.reserve_daughters(9, 2));
    EXPECT_TRUE(!no_room.ids_exhausted && no_room.exhausted);
    EXPECT_TRUE(!no_room.reserve_daughters(9, 1));
    EXPECT_TRUE(no_room.count == 8 && no_room.next_id == 15);

    resident_control too_many{.count = 0, .next_id = gpu_no_cell - 1};
    EXPECT_TRUE(!too_many.reserve_daughters(2, 2));
    EXPECT_TRUE(too_many.ids_exhausted && too_many.count == 0 && too_many.next_id == gpu_no_cell - 1);
}
