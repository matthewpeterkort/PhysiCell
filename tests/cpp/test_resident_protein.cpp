// Run the host side of the actual Kokkos lifecycle functions with borrowed host rows.
#include "simulation/intracellular/storage/protein_synthesis.h"
#include "simulation/population/lifecycle/division/daughter.h"
#include "simulation/population/lifecycle/removal/relocate.h"
#include "simulation/population/phenotype/phenotype.h"
#include "simulation/mechanics/population/contacts/interactions.h"

#include "simulation/population/transport/membrane/hybrid.h"
#include "population_rows.h"

#include <array>
#include <cstring>
#include <gtest/gtest.h>

namespace
{
using namespace BioFVM;

TEST(ResidentExchange, SharedFieldLimitsTwoMembraneRowsWithAndWithoutGrouping)
{
    for (bool grouped : {false, true})
    {
        PopulationRows rows;
        intracellular_storage<HostBuffer> storage;
        const std::vector<resident_membrane> layout{{.inward = 10, .storage_only = true}};
        const auto pools = intracellular_binding<HostBuffer>::bind({layout, {}, 1, 1}, storage, rows, 2);
        const auto stock = internalized_binding::bind(1, rows, 2);
        resident_metabolic_fluxes fluxes{rows.allocate<real>(2, false, 2), 2};
        std::array<resident_cell_state, 2> cells{};
        for (cell_slot slot = 0; slot < 2; ++slot)
        {
            cells[slot].death = -1;
            cells[slot].total_volume = 1000;
            pools.seed(slot, 0, 1000);
            stock.seed(slot);
        }
        resident_type type{};
        type.share_voxel_response = true;
        constexpr std::array<cell_slot, 2> slots{1, 0};
        const michaelis_menten kinetics{0, 0, 0};
        transport_workspace_storage<HostBuffer> workspace;
        transport_diagnostics_storage<HostBuffer> diagnostics;
        workspace.reserve(grouped ? 2 : 0, 0);
        diagnostics.reserve(grouped, false);
        hybrid_membrane_solver solver{cells.data(), &type, slots.data(), &kinetics, {}, pools, fluxes,
            workspace.groups(diagnostics.metabolism_counters()), 0, 1, 0, 1, 1, 1, 1, stock, 0, 2};
        // Each cell has unit inward conductance. Remaining + two identical gains = 1.
        const auto remaining = solver.solve(1);
        solver.apply(remaining);
        EXPECT_NEAR(remaining, 1.0 / 3, 1e-6);
        EXPECT_NEAR(remaining + pools.available(0, 0) + pools.available(1, 0), 1, 1e-6);
        for (cell_slot slot = 0; slot < 2; ++slot)
        {
            EXPECT_NEAR(stock.read(slot, 0), 1.0 / 3, 1e-6);
            EXPECT_EQ(stock.read(slot, 0), fluxes.at(slot, 0));
            EXPECT_EQ(fluxes.at(slot, 1), 0);
        }
        removal_ledger_storage<HostBuffer> removed;
        resident_chemistry ledger{};
        ledger.persistent.removal_ledger = removal_ledger_binding<HostBuffer>::bind({0, 1}, removed);
        ledger.record_removal(0, 0, pools);
        EXPECT_DOUBLE_EQ(removed.totals.rows[0], pools.available(0, 0));
        EXPECT_EQ(diagnostics.metabolism_totals().has_value(), grouped);
        if (grouped)
        {
            EXPECT_EQ(diagnostics.metabolism_totals()->leaders, 1u);
            diagnostics.reset();
            EXPECT_EQ(diagnostics.metabolism_totals()->leaders, 0u);
        }
    }
}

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
    PopulationRows rows;
    view.chemistry.persistent.replication = replication_binding::bind({true, false}, rows, 3);
    auto& program = profiles[0].synthesis;
    program.solid_yield = 2;
    program.nuclear_fraction = .25;
    program.memory_min = 1;
    profiles[1].synthesis = program;
    chemistry_program parameters;
    parameters.profiles.assign(profiles.begin(), profiles.end());
    reaction_tables_storage<HostBuffer> tables;
    view.chemistry.persistent.reaction_tables = reaction_tables_binding<HostBuffer>::bind(parameters, tables);
    ProteinColumns columns;
    auto& protein = view.chemistry.persistent.protein_synthesis;
    protein = protein_synthesis_binding::bind(protein_synthesis_requirements::resolve(profiles), columns, 3);
    types[0].hypoxia.initial = real(.25);
    types[1].hypoxia.initial = real(.75);
    view.hypoxia = hypoxia_binding::bind(true, rows, 3);
    view.internalized = internalized_binding::bind(1, rows, 3);
    view.metabolism = {rows.allocate<real>(3), 1};
    substrates_storage<HostBuffer> fields;
    secretion_storage<HostBuffer> rates;
    view.substrates = substrates_binding<HostBuffer>::bind(
        {{{.secretion = 2}, {.secretion = 4}}, {}, 2, 3, 1, false}, fields, rows, 3);
    view.secretion = secretion_binding<HostBuffer>::bind({{1}, 1}, rates, rows, 3);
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
    view.internalized.add(1, 0, 18);
    view.metabolism.set(1, 0, 5);
    view.secretion.set_secretion(1, 0, 7);
    resident_divide_cell(view, {grid, grid}, 2, 1, 2, 53);
    EXPECT_EQ(view.hypoxia.value(1), .25);
    EXPECT_EQ(view.hypoxia.value(2), .75);
    EXPECT_EQ(view.internalized.read(1, 0), 9);
    EXPECT_EQ(view.internalized.read(2, 0), 9);
    EXPECT_EQ(view.metabolism.at(1, 0), 5);
    EXPECT_EQ(view.metabolism.at(2, 0), 0);
    EXPECT_EQ(resident_secretion_rate(view, 1, 0), 7);
    EXPECT_EQ(resident_secretion_rate(view, 2, 0), 4);
    EXPECT_EQ(cells[2].type, 1u);
    EXPECT_EQ(view.rule_state.rates_at(2)[0], no_rule_result);
    EXPECT_EQ(view.custom_data.read(1, 0), 6);
    EXPECT_EQ(view.custom_data.read(2, 0), 6);
    EXPECT_EQ(view.custom_data.read(2, 1), 8);
    check(41, 4, .375);
    check(53, 4, .375);
    resident_move_tail(view, 2, 0);
    insert(2, 99);
    EXPECT_EQ(view.internalized.read(0, 0), 9);
    EXPECT_EQ(view.internalized.read(2, 0), 0);
    EXPECT_EQ(view.hypoxia.value(0), .75);
    EXPECT_EQ(view.hypoxia.value(2), .25);
    EXPECT_EQ(resident_secretion_rate(view, 2, 0), 2);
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
    EXPECT_EQ(view.internalized.read(1, 0), 18);
    EXPECT_EQ(view.internalized.read(0, 0), 0);
    EXPECT_EQ(view.custom_data.read(1, 0), 12);
    EXPECT_EQ(view.custom_data.read(1, 1), 4);
    EXPECT_FALSE(resident_absorb(view, 1, 0, false));
}

TEST(ResidentChemistry, ForkResidualsFollowUnloadedPoolsAcrossBirthAndReuse)
{
    chemistry_program program;
    auto& profile = program.profiles.emplace_back();
    profile.partitions = true;
    profile.species_count = 3;
    profile.replication.target = 8;
    auto& f = profile.forks;
    f.entry = 1;
    f.loading = {0, 1};
    f.recovery.free_column = 0;
    f.recovery.product_column = 2;
    f.auxiliary[0] = 2;
    program.species = {{0, false, 2, {1, .25}}, {1, false, 6}, {2, false, 8, {2, .125}}};
    program.tracks_forks = program.tracks_labels = program.tracks_dormant_origins = true;
    program.tracks_response = program.tracks_handoff = program.tracks_fork_recovery = true;
    reaction_tables_storage<HostBuffer> tables;
    pools_storage pools;
    replication_forks_storage storage;
    PopulationRows columns;
    resident_chemistry chemistry{};
    auto& state = chemistry.persistent;
    state.reaction_tables = reaction_tables_binding<HostBuffer>::bind(program, tables);
    state.pools = pools_binding::bind({{"free", "loaded", "product"}}, pools, columns, 3);
    state.replication = replication_binding::bind({true, false}, columns, 3);
    state.replication_forks = replication_forks_binding::bind(program, storage, columns, 3);
    state.fork_labels = fork_labels_binding::bind(true, columns, 3);
    state.fork_response = fork_response_binding::bind(true, columns, 3);
    state.fork_handoff = fork_handoff_binding::bind(true, columns, 3);
    state.dormant_origins = dormant_origins_binding::bind(true, columns, 3);
    state.fork_recovery = fork_recovery_binding::bind(true, columns, 3);
    chemistry.seed(0, 0, 0, 1000, 17, 41, 250);
    state.fork_response.at(0).gaps = 12;
    state.fork_response.at(0).residual[0] = 4;
    state.fork_recovery.at(0).residual = {2, 1, 6, 10};
    state.fork_labels.at(0).pulse(3);
    state.fork_handoff.at(0).waiting = 4;
    state.dormant_origins.at(0) = 5;
    chemistry.divide(0, 1, 0, 17, 42);
    EXPECT_EQ(chemistry.internal(0, 0) + chemistry.internal(1, 0), 8);
    for (cell_slot slot : {0, 1})
    {
        EXPECT_EQ(chemistry.internal(slot, 1), 0);
        EXPECT_EQ(state.fork_recovery.at(slot).residual.nucleotide, chemistry.internal(slot, 0) / 4);
        EXPECT_EQ(state.fork_recovery.at(slot).residual.product, chemistry.internal(slot, 2) / 8);
        EXPECT_EQ(state.fork_response.at(slot).residual[0], chemistry.internal(slot, 2) / 2);
        EXPECT_EQ(state.fork_response.at(slot).inherited, 6);
        EXPECT_EQ(state.fork_labels.at(slot).labeled, 0);
        EXPECT_EQ(state.fork_handoff.at(slot).waiting, 0);
        EXPECT_EQ(state.dormant_origins.at(slot), 0);
    }
    chemistry.relocate(1, 2);
    chemistry.seed(1, 0, 0, 1000, 17, 43, 250);
    EXPECT_EQ(state.fork_response.at(1).inherited, 0);
    EXPECT_EQ(state.fork_response.at(2).inherited, 6);
    EXPECT_EQ(state.fork_recovery.at(2).residual.analog, 5);
    EXPECT_EQ(state.fork_recovery.at(1).residual.analog, 0);
}

TEST(ResidentChemistry, FailedDivisionThenAsymmetricBirthWashAndRemoval)
{
    chemistry_program program;
    program.profiles.resize(1);
    auto& profile = program.profiles.front();
    profile.species_count = 1;
    profile.replication.target = 8;
    profile.mitosis.reference_units = 2;
    profile.mitosis.nondisjunction = 1;
    profile.damage = {.initial = 16, .daughter_fraction = .25};
    profile.forks.entry = 1;
    profile.forks.daughter_fraction = .25;
    profile.apoptosis.death_model = 0;
    profile.apoptosis.sites = 2;
    program.species = {{0, false, 10}};
    reaction_tables_storage<HostBuffer> tables;
    pools_storage pools;
    fluxes_storage fluxes;
    removal_ledger_storage<HostBuffer> ledger;
    PopulationRows columns;
    resident_chemistry chemistry{};
    auto& state = chemistry.persistent;
    program.tracks_forks = true;
    replication_forks_storage storage;
    state.replication_forks = replication_forks_binding::bind(program, storage, columns, 3);
    state.reaction_tables = reaction_tables_binding<HostBuffer>::bind(program, tables);
    state.pools = pools_binding::bind({{"X"}}, pools, columns, 3);
    state.fluxes = fluxes_binding::bind({{"R"}}, fluxes, columns, 3);
    state.replication = replication_binding::bind({true, false}, columns, 3);
    state.mitosis = mitosis_binding::bind(true, columns, 3);
    state.dna_damage = dna_damage_binding::bind(true, columns, 3);
    state.apoptosis = apoptosis_binding::bind(true, columns, 3);
    state.removal_ledger = removal_ledger_binding<HostBuffer>::bind({1, 1, 1, true}, ledger);
    chemistry.seed(0, 0, 0, 1000, 17, 41, 250);
    state.replication.at(0).incorporated = 12;
    state.replication.at(0).analog_incorporated = 4;
    state.apoptosis.at(0).commitment_time = 13;
    ASSERT_TRUE(state.fluxes.record_extent(0, 0, 6, 2));
    state.mitosis.at(0).failure = 1;
    unsigned nuclei[3]{1};
    gpu_lifecycle_result decision{};
    decision.divide = true;
    const auto lineage = columns.bind_lineage();
    ASSERT_TRUE(resolve_mitotic_exit(chemistry, lineage, nuclei, 0, 0, 41, 17, 2, decision));
    EXPECT_FALSE(decision.divide);
    EXPECT_EQ(nuclei[0], 2u);
    EXPECT_EQ(state.mitosis.at(0).units, 4u);
    const auto events = columns.events.drain();
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].kind, lineage_event_kind::cytokinesis_failure);
    EXPECT_EQ(chemistry.internal(0, 0), 10);
    EXPECT_EQ(state.fluxes.flux(0, 0).extent, 6);
    EXPECT_EQ(state.replication.at(0).incorporated, 12);
    EXPECT_EQ(state.apoptosis.at(0).commitment_time, 13);

    state.replication_forks.at(0).inherited_bp = 16;
    state.mitosis.at(0).failure = 0;
    state.mitosis.at(0).merotelic = 2;
    decision.divide = true;
    ASSERT_TRUE(resolve_mitotic_exit(chemistry, lineage, nuclei, 0, 0, 41, 17, 3, decision));
    ASSERT_TRUE(decision.divide);
    chemistry.divide(0, 1, 0, 17, 42);
    EXPECT_EQ(state.dna_damage.at(1).lesions, state.replication_forks.at(1).inherited_bp);
    EXPECT_EQ(state.dna_damage.at(1).lesions, cell_random(17, 0, 42, 43, 0) < .5 ? 12 : 4);
    EXPECT_EQ(state.mitosis.at(1).units, 2u);
    EXPECT_EQ(state.replication.at(1).incorporated, 3);
    EXPECT_EQ(state.replication.at(0).incorporated, 9);
    EXPECT_FALSE(state.apoptosis.at(0).pending());
    EXPECT_EQ(state.fluxes.flux(0, 0).rate, 12);
    EXPECT_EQ(state.fluxes.flux(1, 0).rate, 0);
    chemistry.relocate(1, 2);
    chemistry.seed(1, 0, 0, 1000, 17, 43, 250);
    real amounts[] = {4, 0, 4};
    const resident_intracellular_pools membrane{amounts, nullptr, 1, nullptr};
    std::array<double, 5> wash{};
    chemistry.record_removal(2, 0, membrane, {wash.data(), false});
    EXPECT_EQ(wash, (std::array<double, 5>{5, 4, 3, 1, 3}));
    EXPECT_EQ(ledger.totals.rows, std::vector<double>(5));
    chemistry.record_removal(2, 0, membrane);
    chemistry.record_removal(0, 0, membrane);
    EXPECT_EQ(ledger.totals.rows, (std::vector<double>{10, 8, 12, 4, 6}));
}
}
