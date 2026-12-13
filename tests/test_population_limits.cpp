#include "cuda/multi_gpu/stripes.h"
#include "cuda/population.h"
#include "cuda/population/control.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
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

int main()
{
    check_stripe_owners();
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
    assert(large.reserve_daughters(signed_end + 2, 2));
    assert(large.count == signed_end + 2 && large.next_id == large.count);

    if constexpr (sizeof(cell_slot) == 8)
    {
        constexpr auto previous_end = std::numeric_limits<std::uint32_t>::max();
        resident_control wide{.count = previous_end, .next_id = previous_end};
        const auto capacity = static_cast<cell_slot>(previous_end) + 2;
        assert(wide.reserve_daughters(capacity, 2));
        assert(wide.count == 4'294'967'297ULL && wide.next_id == wide.count);
        assert(!wide.reserve_daughters(capacity, 1) && wide.count == capacity);
    }

    // A compacted population can have very few occupied slots but very old IDs.
    resident_control crossing{.count = 1, .next_id = std::numeric_limits<std::uint32_t>::max() - 1};
    assert(crossing.reserve_daughters(5, 3));
    assert(crossing.count == 4 && crossing.next_id == (std::uint64_t{1} << 32) + 1);

    BioFVM::resident_snapshot snapshot;
    constexpr auto wide_id = (std::uint64_t{1} << 53) + 1;
    snapshot.projected.push_back({.id = wide_id});
    assert(snapshot.id(0) == wide_id);
    snapshot.projected.clear();
    BioFVM::resident_cell row{};
    row.id = wide_id;
    snapshot.cells.push_back(row);
    assert(snapshot.id(0) == wide_id);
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
