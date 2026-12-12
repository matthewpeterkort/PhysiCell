#include "cuda/population/control.h"
#include "cuda/population/volume_equilibrium.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

static void check_volume_sharing()
{
    BioFVM::resident_population model{};
    model.types.resize(1);
    model.phases.resize(1);
    auto& seed = model.seed_types.emplace_back();
    seed.death = -1;
    auto& state = seed.phenotype;
    state = {.total = 150, .nuclear = 50, .fluid = 112.5, .nuclear_solid = 12.5,
             .cytoplasmic_solid = 25, .target_fluid = 0.75, .target_nuclear = 12.5,
             .target_ratio = 2, .fluid_rate = 0.05, .nuclear_rate = 0.0055, .cytoplasmic_rate = 0.0045};
    assert(BioFVM::share_seed_volumes(model, false));
    assert(!BioFVM::share_seed_volumes(model, true));
    for (auto* flag : {&model.interactions_enabled, &model.transformations_enabled,
                       &model.asymmetric_enabled, &model.attacks_enabled})
    {
        *flag = true;
        assert(!BioFVM::share_seed_volumes(model, false));
        *flag = false;
    }
    for (auto* value : {&state.total, &state.nuclear_solid, &state.fluid, &state.cytoplasmic_solid,
                        &state.target_nuclear, &state.target_fluid, &state.target_ratio})
    {
        const auto original = *value;
        *value = std::nextafter(original, 0.0);
        assert(!BioFVM::share_seed_volumes(model, false));
        *value = original;
    }
    model.phases.front().cycle.end_link = 1;
    model.links.push_back({.rate = 0.01});
    assert(!BioFVM::share_seed_volumes(model, false));
    model.links.front().rate = 0.0;
    assert(BioFVM::share_seed_volumes(model, false));
    model.cells.push_back(seed);
    assert(!BioFVM::share_seed_volumes(model, false));
}

int main()
{
    check_volume_sharing();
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
