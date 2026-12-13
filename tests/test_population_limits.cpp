#include "cuda/parallel/stripes.h"
#include "cuda/population.h"
#include "cuda/population/control.h"
#include "cuda/population/slab_layout.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void check_stripe_owners()
{
    using namespace BioFVM;
    assert(memory_stripes(0, 0).empty());
    assert(memory_stripes(12, 0) == std::vector<std::size_t>{12});
    assert(memory_stripes(12, 12) == std::vector<std::size_t>{12});
    const auto widths = memory_stripes(12, 7);
    // The partial last stripe models a column rounded to one device page.
    constexpr std::array<std::size_t, 6> sizes{7, 7, 7, 5, 5, 3};
    for (std::size_t offset = 0, i = 0; i < sizes.size(); ++i)
    {
        for (std::size_t j = 0; j < sizes[i]; ++j)
        {
            const auto [owner, bytes] = locate_stripe(widths, 3, offset++, 34);
            assert(owner == i % 3 && bytes == sizes[i] - j);
        }
    }
    assert(locate_stripe(widths, 3, 20, 21).bytes == 1);
}

static void check_slab_layout()
{
    using namespace BioFVM;
    std::vector<resident_slab_rows> plan;
    constexpr std::array offsets{0u, 2u, 4u, 6u, 8u};
    // Geometry for all eight rows fits. Forces only fit after narrowing.
    const auto shape = plan_slabs(offsets, 1, 512, {24, 16, 24}, plan);
    assert(shape.geometry == 6 && shape.forces == 4 && plan.size() == 2);
    assert(plan[0].first == 0 && plan[0].center == 0 && plan[0].center_end == 4 && plan[0].end == 6);
    assert(plan[1].first == 2 && plan[1].center == 4 && plan[1].center_end == 8 && plan[1].end == 8);

    // A sparse start must leave room for a denser layer later in the pass.
    constexpr std::array uneven{0u, 2u, 4u, 5u, 6u, 10u, 10u};
    const auto exact = plan_slabs(uneven, 1, 480, {24, 16, 24}, plan);
    assert(exact.geometry == 6 && exact.forces == 4 && plan.back().center_end == 10);
    try
    {
        plan_slabs(uneven, 1, 479, {24, 16, 24}, plan);
        assert(false);
    }
    catch (const std::runtime_error& error)
    {
        assert(std::string(error.what()).find("Required 480 bytes, available 479") != std::string::npos);
        assert(plan.empty());
    }
    // Per-device pages round each array separately. At 576 bytes each
    // center can span two rows. At 640 bytes it can span four.
    const slab_storage striped{24, 16, 24, 64};
    assert(plan_slabs(offsets, 1, 576, striped, plan).forces == 2 && plan.size() == 4);
    assert(plan_slabs(offsets, 1, 640, striped, plan).forces == 4 && plan.size() == 2);

    // Single-GPU fusion and full velocity storage have no window force cost.
    assert(plan_slabs(offsets, 1, 512, {24, 16, 0}, plan).geometry == 8 && plan.size() == 1);
    assert(plan_slabs(offsets, 1, 320, {24, 16, 0}, plan).geometry == 6 && plan.empty());
}

int main()
{
    check_stripe_owners();
    check_slab_layout();
    using BioFVM::gpu_no_contact;
    using BioFVM::gpu_no_cell;
    using BioFVM::resident_control;
    constexpr auto signed_end = static_cast<unsigned int>(std::numeric_limits<std::int32_t>::max());

    resident_control large{.count = signed_end, .next_id = signed_end};
    assert(large.reserve_daughters(signed_end + 2, 2));
    assert(large.count == signed_end + 2 && large.next_id == large.count);

    // A compacted population can have very few occupied slots but very old IDs.
    resident_control crossing{.count = 1, .next_id = gpu_no_contact - 1};
    assert(crossing.reserve_daughters(5, 3));
    assert(crossing.count == 4 && crossing.next_id == (std::uint64_t{1} << 32) + 1);

    BioFVM::resident_snapshot snapshot;
    snapshot.projected.push_back({.id = 4294967296.0});
    assert(snapshot.id(0) == (std::uint64_t{1} << 32));
    snapshot.streamed_ids = {crossing.next_id};
    assert(snapshot.id(0) == crossing.next_id);

    resident_control reused{.count = 1, .next_id = gpu_no_cell - 2};
    assert(reused.reserve_daughters(10, 2));
    assert(reused.count == 3 && reused.next_id == gpu_no_cell);
    assert(reused.reserve_daughters(10, 0));
    assert(!reused.reserve_daughters(10, 1));
    assert(reused.exhausted && reused.ids_exhausted);
    assert(reused.count == 3 && reused.next_id == gpu_no_cell);

    resident_control no_room{.count = 8, .next_id = 15};
    assert(!no_room.reserve_daughters(9, 2));
    assert(!no_room.ids_exhausted && no_room.exhausted);
    assert(!no_room.reserve_daughters(9, 1));
    assert(no_room.count == 8 && no_room.next_id == 15);

    resident_control too_many{.count = 0, .next_id = gpu_no_cell - 1};
    assert(!too_many.reserve_daughters(2, 2));
    assert(too_many.ids_exhausted && too_many.count == 0 && too_many.next_id == gpu_no_cell - 1);
    std::cout << "Population capacity and ID exhaustion checks passed\n";
}
