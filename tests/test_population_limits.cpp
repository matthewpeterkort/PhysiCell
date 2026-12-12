#include "cuda/population/control.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>

int main()
{
    using BioFVM::gpu_no_contact;
    using BioFVM::resident_control;
    constexpr auto signed_end = static_cast<unsigned int>(std::numeric_limits<std::int32_t>::max());

    resident_control large{.count = signed_end, .next_id = signed_end};
    assert(large.reserve_daughters(signed_end + 2, 2));
    assert(large.count == signed_end + 2 && large.next_id == large.count);

    // A compacted population can have very few occupied slots but very old IDs.
    resident_control reused{.count = 1, .next_id = gpu_no_contact - 2};
    assert(reused.reserve_daughters(10, 2));
    assert(reused.count == 3 && reused.next_id == gpu_no_contact);
    assert(reused.reserve_daughters(10, 0));
    assert(!reused.reserve_daughters(10, 1));
    assert(reused.exhausted && reused.ids_exhausted);
    assert(reused.count == 3 && reused.next_id == gpu_no_contact);

    resident_control no_room{.count = 8, .next_id = 15};
    assert(!no_room.reserve_daughters(9, 2));
    assert(!no_room.ids_exhausted && no_room.exhausted);
    assert(!no_room.reserve_daughters(9, 1));
    assert(no_room.count == 8 && no_room.next_id == 15);

    resident_control too_many{.count = 0, .next_id = gpu_no_contact - 1};
    assert(!too_many.reserve_daughters(2, 2));
    assert(too_many.ids_exhausted && too_many.count == 0 && too_many.next_id == gpu_no_contact - 1);
    std::cout << "Population capacity and ID exhaustion checks passed\n";
}
