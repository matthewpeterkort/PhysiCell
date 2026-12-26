// Run the host side of the actual Kokkos lifecycle functions with borrowed host rows.
#include "simulation/intracellular/storage/protein_synthesis.h"
#include "simulation/population/lifecycle/division/daughter.h"
#include "simulation/population/lifecycle/removal/relocate.h"
#include "simulation/population/phenotype/phenotype.h"
#include "simulation/mechanics/population/contacts/interactions.h"

#include "population_rows.h"

#include <array>
#include <cstring>
#include <gtest/gtest.h>

namespace
{
using namespace BioFVM;

struct ProteinColumns
{
    std::array<protein_growth_state, 3> solid{};
    std::array<maintenance_history, 3> history{};

    template<class T> T* allocate(cell_slot count)
    {
        EXPECT_EQ(count, solid.size());
        if constexpr (std::same_as<T, protein_growth_state>) return solid.data();
        else return history.data();
    }
};

TEST(ResidentProtein, StableIdsAcrossFailedDivisionBirthRemovalInsertionAndDeath)
{
    resident_view view{};
    std::array<resident_cell_state, 3> cells{};
    std::array<volume_components, 3> volumes{};
    std::array<gpu_cell_location, 3> locations{};
    std::array<resident_profile_ids, 3> ids{};
    std::array<replication_state, 3> replication{};
    std::array<chemical_profile, 2> profiles{};
    std::array<resident_type, 2> types{};
    resident_phase phase{};
    resident_volume_profile volume{};
    resident_phenotype_profile phenotype{};
    view.cells = cells.data();
    view.locations = locations.data();
    view.volumes.tail = volumes.data();
    view.types = types.data();
    view.phases = &phase;
    view.slot_profiles = ids.data();
    view.volume_profiles = &volume;
    view.phenotype_profiles = &phenotype;
    view.chemistry.profiles = profiles.data();
    view.chemistry.replication = replication.data();
    auto& program = profiles[0].synthesis;
    program.solid_yield = 2;
    program.nuclear_fraction = .25;
    program.memory_min = 1;
    profiles[1].synthesis = program;
    ProteinColumns columns;
    auto& protein = view.chemistry.persistent.protein_synthesis;
    protein = protein_synthesis_binding::bind(protein_synthesis_requirements::resolve(profiles), columns, 3);
    PopulationRows rows;
    view.custom_data = rows.bind_custom();
    view.rule_state = rows.bind_rules();
    view.lineage = rows.bind_lineage();
    const auto insert = [&](cell_slot slot, gpu_cell_id id) {
        cells[slot] = {};
        cells[slot].death = -1;
        cells[slot].id = id;
        cells[slot].total_volume = 20;
        volumes[slot] = {4, 0, 4, 16};
        resident_seed_columns(view, slot, {}, custom_seed::defaults);
    };
    const auto check = [&](gpu_cell_id id, real pending, real history) {
        resident_protein_synthesis_snapshot captured;
        protein.capture(captured, 3, [](void* dst, const void* src, std::size_t n) { std::memcpy(dst, src, n); });
        const auto found = std::ranges::find(cells, id, &resident_cell_state::id);
        ASSERT_NE(found, cells.end());
        const auto slot = found - cells.begin();
        EXPECT_EQ(captured.pending_solid.at(slot), pending);
        EXPECT_EQ(captured.maintenance_history.at(slot), history);
    };

    insert(0, 7);
    insert(1, 41);
    ASSERT_TRUE(protein.advance(1, program, 4, {.paid = 1, .unmet = 3}, std::log(real(2))));
    view.chemistry.retain_genome(1, 0, 0, 41, 1);
    check(41, 8, .375);
    resident_change_type(view, 1, 1);
    check(41, 8, .375);
    resident_change_type(view, 1, 0);
    gpu_motion_grid grid{};
    for (int i = 0; i < 3; ++i)
    {
        grid.extent[i] = 1;
        grid.minimum[i] = -50;
        grid.maximum[i] = 50;
        grid.spacing[i] = 100;
    }
    EXPECT_TRUE(rows.events.drain().empty());
    view.rule_state.apply(1, 0, 13);
    types[0].asymmetric = true;
    const std::array<real, 2> probabilities{0, 1};
    view.types_count = 2;
    view.asymmetric_probabilities = probabilities.data();
    resident_divide_cell(view, {grid, grid}, 2, 1, 2, 53);
    EXPECT_EQ(cells[2].type, 1u);
    EXPECT_EQ(view.rule_state.rates_at(2)[0], no_rule_result);
    EXPECT_EQ(view.custom_data.read(1, 0), 6);
    EXPECT_EQ(view.custom_data.read(2, 0), 6);
    EXPECT_EQ(view.custom_data.read(2, 1), 8);
    check(41, 4, .375);
    check(53, 4, .375);
    resident_move_tail(view, 2, 0);
    insert(2, 99);
    const auto events = rows.events.drain();
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].cell, 41u);
    EXPECT_EQ(events[0].daughter, 53u);
    EXPECT_EQ(view.lineage.generation(0), 1u);
    EXPECT_EQ(view.lineage.generation(2), 0u);
    EXPECT_EQ(view.custom_data.read(2, 0), 12);
    EXPECT_EQ(view.custom_data.read(0, 0), 6);
    check(99, 0, 0);
    check(53, 4, .375);
    update_cell_volume(view, 1, 0);
    update_cell_volume(view, 1, 0);
    check(41, 0, .375);
    EXPECT_EQ(cells[1].total_volume, 14);
    resident_start_death(view, 0, types[1], 0, nullptr);
    check(53, 0, .375);
    EXPECT_EQ(cells[0].total_volume, 14);
    EXPECT_EQ(volumes[0].nuclear_solid, 3);
    EXPECT_EQ(volumes[0].cytoplasmic_solid, 11);
    ASSERT_TRUE(resident_absorb(view, 1, 0, false));
    EXPECT_EQ(view.custom_data.read(1, 0), 12);
    EXPECT_EQ(view.custom_data.read(1, 1), 4);
    EXPECT_FALSE(resident_absorb(view, 1, 0, false));
}
}
