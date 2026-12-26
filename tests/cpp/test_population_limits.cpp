#include "gpu/multi_gpu/cleanup.h"
#include "gpu/multi_gpu/stripes.h"
#include "simulation/population/storage/schedule.h"
#include "simulation/population/snapshot.h"
#include "simulation/population/api.h"
#include "simulation/population/storage/control.h"
#include "simulation/mechanics/population/attacks/graph.h"
#include "simulation/mechanics/population/contacts/interaction_mode.h"
#include "simulation/mechanics/population/springs/graph.h"
#include "simulation/mechanics/population/contacts/history.h"
#include "population_rows.h"
#include <utility>

#include <array>
#include <gtest/gtest.h>
#include <cstdint>
#include <limits>
#include <vector>

TEST(Population, FailedPrimaryFencePreservesOriginalError)
{
    struct Allocation
    {
        ~Allocation() { BioFVM::cleanup_device(0, [] { throw std::runtime_error("failed fence"); }); }
    };
    EXPECT_THROW(
        {
            Allocation allocation;
            throw std::logic_error("launch failed");
        },
        std::logic_error);
}

TEST(Population, CleanupReachesPrimaryAfterPeerFailure)
{
    struct Device { int ordinal; };
    std::array<Device, 3> devices{{{4}, {2}, {7}}};
    std::vector<int> visited;
    BioFVM::cleanup_devices(devices, [&](const Device& device) {
        visited.push_back(device.ordinal);
        if (device.ordinal == 7)
            throw std::runtime_error("simulated peer fence failure");
    });
    EXPECT_EQ(visited, (std::vector<int>{7, 2, 4}));
}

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
    EXPECT_TRUE(graph.target(3) == 1 && graph.target(1) == 4);
    graph.seed(5);
    graph.relocate(4, 5);
    EXPECT_TRUE(graph.target(0) == 5 && graph.target(1) == 5 && graph.target(2) == 5);
    const auto previous_target = graph.stop(1);
    EXPECT_TRUE(previous_target == 5 && graph.target(1) == gpu_no_contact);
    graph.disconnect(5);
    EXPECT_TRUE(graph.target(0) == gpu_no_contact && graph.target(2) == gpu_no_contact);
    EXPECT_TRUE(graph.target(3) == 1 && graph.target(5) == gpu_no_contact);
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
    snapshot.projection.rows.push_back({.id = wide_id});
    EXPECT_TRUE(snapshot.id(0) == wide_id);
    snapshot.projection.rows.clear();
    BioFVM::resident_cell row{};
    row.id = wide_id;
    snapshot.records.cells.push_back(row);
    EXPECT_TRUE(snapshot.id(0) == wide_id);
    snapshot.projection.streamed_ids = {crossing.next_id};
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

namespace
{
using namespace BioFVM;

// Same archive operations as resident restart, with host-resident columns.
struct RelationshipArchive
{
    std::vector<std::byte> bytes;
    std::size_t cursor{};
    bool restore{};
    bool loading() const { return restore; }

    void transfer(std::span<std::byte> block)
    {
        if (!restore) bytes.insert(bytes.end(), block.begin(), block.end());
        else
        {
            ASSERT_LE(cursor + block.size(), bytes.size());
            std::copy_n(bytes.begin() + cursor, block.size(), block.begin());
            cursor += block.size();
        }
    }
    template<class T> void value(T& v) { transfer(std::as_writable_bytes(std::span(&v, 1))); }
    template<class T> void expect(T expected, const char*)
    {
        auto actual = expected;
        value(actual);
        EXPECT_EQ(actual, expected);
    }
    template<class T> void column(T* data, std::size_t count)
    {
        if (data) transfer(std::as_writable_bytes(std::span(data, count)));
    }
    template<class T> void range(const T* source, T* destination, std::size_t count)
    {
        if (restore) column(destination, count);
        else
        {
            const auto block = std::as_bytes(std::span(source, count));
            bytes.insert(bytes.end(), block.begin(), block.end());
        }
    }
};

TEST(Population, ActiveSpringMasksAndReconstructedIncomingAttacks)
{
    std::array<unsigned int, 5> counts{};
    std::array<cell_slot, 15> targets{};
    std::array<unsigned char, 15> masks{};
    std::array<resident_attack_state, 5> records{};
    std::array<attack_links, 5> links{};
    const resident_attack_graph attacks{records.data(), links.data()};
    const resident_spring_graph springs{counts.data(), targets.data(), masks.data(), 3};
    for (cell_slot i = 0; i < 5; ++i) attacks.seed(i);
    attacks.start(0, 4);
    attacks.start(2, 4);
    attacks.start(4, 3);
    attacks.deliver(4, 7);
    attacks.set_time(4, 11);
    ASSERT_TRUE(springs.attach(0, 4, spring_owner::attack));
    ASSERT_TRUE(springs.attach(2, 4, spring_owner::attack));
    ASSERT_TRUE(springs.attach(4, 3, spring_owner::attack));
    ASSERT_TRUE(springs.attach(4, 0, spring_owner::adhesion));
    ASSERT_TRUE(springs.attach(1, 2, spring_owner::adhesion));
    attacks.disconnect(1);
    springs.disconnect(1);
    springs.relocate(4, 1);
    attacks.relocate(4, 1);
    spring_snapshot snapshot;
    springs.capture(snapshot, 4, std::memcpy);
    EXPECT_EQ(snapshot.offsets, (std::vector<unsigned int>{0, 1, 4, 5, 6}));
    EXPECT_EQ(snapshot.targets, (std::vector<unsigned int>{1, 0, 2, 3, 1, 1}));

    RelationshipArchive file;
    attacks.checkpoint(file, 4);
    springs.checkpoint(file, file, 4, std::memcpy, std::memcpy);
    EXPECT_EQ(file.bytes.size(), 4 * sizeof(resident_attack_state) + 4 * sizeof(unsigned int) +
                                6 * sizeof(cell_slot) + sizeof(std::uint32_t) + 6);
    counts.fill(0);
    masks.fill(0);
    targets.fill(0);
    records.fill({});
    file.restore = true;
    attacks.checkpoint(file, 4);
    springs.checkpoint(file, file, 4, std::memcpy, std::memcpy);
    EXPECT_EQ(file.cursor, file.bytes.size());
    attacks.clear_index(4, std::memset);
    for (cell_slot slot = 0; slot < 4; ++slot)
        ASSERT_TRUE(attacks.reconstruct(slot, 4, [](auto* head, auto source) { return std::exchange(*head, source); }));
    EXPECT_EQ(attacks.time(1), 11);
    EXPECT_EQ(attacks.delivered(1), 7);
    EXPECT_EQ(attacks.target(1), 3u);
    EXPECT_EQ(targets[1], gpu_no_contact);
    EXPECT_EQ(masks[1], 0);
    EXPECT_EQ(masks[0], 3);
    EXPECT_EQ(masks[3], 3);
    springs.detach(0, 1, spring_owner::attack);
    EXPECT_EQ(springs.count(0), 1u);
    EXPECT_TRUE(springs.owned_by(1, 0, spring_owner::adhesion));
    EXPECT_FALSE(springs.owned_by(1, 0, spring_owner::attack));
    attacks.disconnect(1);
    springs.disconnect(1);
    EXPECT_EQ(attacks.target(0), gpu_no_contact);
    EXPECT_EQ(attacks.target(2), gpu_no_contact);
    EXPECT_EQ(links[3].first_attacker, gpu_no_contact);
    for (cell_slot i = 0; i < 4; ++i) EXPECT_EQ(springs.count(i), 0u);
    file.bytes.back() = std::byte{4};
    file.cursor = 0;
    attacks.checkpoint(file, 4);
    EXPECT_THROW(springs.checkpoint(file, file, 4, std::memcpy, std::memcpy), std::runtime_error);
}

template<class T> struct HistoryBuffer
{
    std::unique_ptr<T[]> rows;
    void reserve(std::size_t n) { rows = std::make_unique<T[]>(n); }
    T* data() const { return rows.get(); }
};

struct HistoryIndex
{
    enum class Layout { occupied, offsets } layout = Layout::occupied;
    std::array<cell_slot, 4> sorted{}, ranges_buffer{};
    std::array<cell_slot*, 2> slots{sorted.data(), ranges_buffer.data()};
    std::vector<cell_slot> offsets;
    std::vector<unsigned int> masks{5}, prefixes{0};
    const cell_slot* sorted_slots = sorted.data();
    const cell_slot* ranges = ranges_buffer.data();
};

TEST(Population, PreviousMechanicsPopulationSurvivesCompactionAndRestart)
{
    for (bool linked : {true, false})
    {
        using Binding = history_binding<HistoryBuffer>;
        static_assert(HistoryBinding<Binding, PopulationRows, cell_slot>);
        PopulationRows columns;
        Binding::storage_type history;
        Binding::bind({true, false, !linked, linked, true, true, 3}, history, columns, 4);
        auto saved = history.begin(4);
        *saved.population = 3;
        std::array<resident_pair_cell, 3> pairs{};
        HistoryIndex index;
        index.sorted = {2, 0, 1};
        index.ranges_buffer = {0, 1, 3};
        for (unsigned int i = 0; i < 3; ++i)
        {
            history.counts()[i] = 2;
            saved.ids[i] = 50 + i;
            saved.axial[i] = {real(12 + i), 4};
            saved.reach[i] = 7 + i;
            pairs[i].radius = 5 + i;
            if (linked)
            {
                saved.locations[i].mechanics_voxel = 2 - i;
                saved.heads[i] = 2 - i;
                saved.members[i] = {gpu_no_contact, gpu_no_contact, int(2 - i)};
            }
        }
        RelationshipArchive file;
        const auto checkpoint = [&] {
            history.checkpoint_rows(file);
            history.checkpoint(file, file, 1, 4, {pairs.data(), nullptr, nullptr}, index, std::memcpy, std::memcpy);
        };
        const auto capture = [&] {
            contact_snapshot snapshot;
            std::array<unsigned int, 5> offsets{};
            std::array<unsigned int, 4> targets{};
            history.capture(snapshot, 2, 1, 4, offsets.data(), targets.data(), std::memcpy, std::memcpy,
                [&](auto old, unsigned int count, auto* starts, auto* output, auto first, auto end) {
                    EXPECT_EQ(count, 3u);
                    EXPECT_EQ(old.axial[2].center, 14);
                    EXPECT_EQ(old.reach[2], 9);
                    EXPECT_EQ(pairs[2].radius, 7);
                    if (linked)
                    {
                        EXPECT_EQ(old.locations[2].mechanics_voxel, 0);
                        EXPECT_EQ(old.heads[0], 2u);
                        EXPECT_EQ(old.members[0].voxel, 2);
                    }
                    else
                    {
                        EXPECT_EQ(index.sorted_slots[0], 2u);
                        EXPECT_EQ(index.ranges[2], 3u);
                    }
                    for (auto row = first; row < end; ++row)
                        for (unsigned j = 0; j < 2; ++j)
                            output[starts[row] - starts[first] + j] = (row + j + 1) % count;
                });
            EXPECT_EQ(snapshot.ids, (std::vector<gpu_cell_id>{50, 51, 52}));
            EXPECT_EQ(snapshot.offsets, (std::vector<unsigned int>{0, 2, 4, 6}));
            EXPECT_EQ(snapshot.targets, (std::vector<unsigned int>{1, 2, 2, 0, 0, 1}));
        };
        capture();
        checkpoint();
        history.begin(2);
        *saved.population = 2;
        saved.ids[2] = 0;
        saved.axial[2] = {};
        saved.reach[2] = 0;
        pairs[2] = {};
        if (linked)
        {
            saved.locations[2].mechanics_voxel = 1;
            saved.heads[0] = 1;
            saved.members[0] = {};
        }
        index.sorted.fill(0);
        index.ranges_buffer.fill(0);
        file.restore = true;
        checkpoint();
        EXPECT_EQ(history.rows(), 4u);
        EXPECT_EQ(file.cursor, file.bytes.size());
        capture();
        file.cursor = 0;
        history.checkpoint_rows(file);
        EXPECT_THROW(history.checkpoint(file, file, 1, 2, {}, index, std::memcpy, std::memcpy), std::runtime_error);
    }
}
}

TEST(Population, ArbitrationRequiresDisjointActorsAndTargets)
{
    using namespace BioFVM;
    std::array<resident_type, 2> types{};
    std::array<gpu_interaction_rates, 4> rates{};
    interaction_requirements plan{types, rates, 0, false, false};
    rates[1].fusion = 1;
    EXPECT_EQ(classify_interactions(plan), interaction_mode::independent);
    rates[2].phagocytosis = 1;
    EXPECT_EQ(classify_interactions(plan), interaction_mode::ordered);
    rates = {};
    plan.attacks_enabled = true;
    plan.spring_degree = 4;
    EXPECT_EQ(classify_interactions(plan), interaction_mode::batched_attacks);
    plan.changes_consumption = true;
    EXPECT_EQ(classify_interactions(plan), interaction_mode::ordered);
}

TEST(Population, ScheduledPrefixTracksBackingAndProtectedHistory)
{
    using BioFVM::population_schedule;
    constexpr auto capacity = 4096u;
    const auto initial = population_schedule::backing(1, capacity, 0, 0, 256);
    EXPECT_EQ(initial, 512u);
    EXPECT_EQ(population_schedule::resolve(0, capacity, initial, 2).rows, 128u);
    EXPECT_THROW(population_schedule::resolve(513, capacity, initial, 2), std::logic_error);
    const auto grown = population_schedule::backing(2300, capacity, 0, initial, 256);
    EXPECT_EQ(grown, 2560u);
    EXPECT_FALSE(population_schedule::resolve(2300, capacity, grown, 2).primary);
    EXPECT_EQ(population_schedule::backing(100, capacity, 2300, grown, 256), grown);
    EXPECT_EQ(population_schedule::backing(100, capacity, 1024, grown, 256), 1024u);
    EXPECT_EQ(population_schedule::backing(100, capacity, 0, grown, 256), initial);
    EXPECT_TRUE(population_schedule::resolve(100, capacity, initial, 2).primary);
    EXPECT_FALSE(population_schedule::resolve(100, capacity, initial, 1).primary);
    EXPECT_EQ(population_schedule::resolve(99, 99, 99, 1).rows, 99u);
    EXPECT_THROW(population_schedule::backing(4097, capacity, 0, grown, 256), std::length_error);
    EXPECT_THROW(population_schedule::backing(100, capacity, 2561, grown, 256), std::length_error);
}
