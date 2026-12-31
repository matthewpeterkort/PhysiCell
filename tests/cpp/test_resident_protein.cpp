// Run the host side of the actual Kokkos lifecycle functions with borrowed host rows.
#include "simulation/intracellular/storage/protein_synthesis.h"
#include "simulation/population/lifecycle/division/daughter.h"
#include "simulation/population/lifecycle/removal/relocate.h"
#include "simulation/population/phenotype/phenotype.h"
#include "simulation/mechanics/population/contacts/interactions.h"

#include "simulation/population/lifecycle/seeding/position.h"
#include "simulation/population/transport/membrane/hybrid.h"
#include "population_rows.h"

#include <array>
#include <cstring>
#include <gtest/gtest.h>

namespace
{
using namespace BioFVM;

TEST(ResidentPackedRows, FlagsAndStableIdentitySurviveTransfers)
{
    resident_cell_state source{};
    source.active = source.remove = source.attack_stop_pending = true;
    source.elapsed = 17;
    std::array<unsigned char, 16> bytes{};
    std::memcpy(bytes.data(), static_cast<const resident_cell_attributes*>(&source), bytes.size());
    EXPECT_EQ(bytes.back() & 0x9f, 0x91);
    std::array<resident_cell_state, 3> storage{};
    resident_cell_rows rows(storage.data());
    constexpr gpu_cell_id id = (gpu_cell_id{1} << 53) + 1;
    rows.seed(0, source, id);
    rows.inherit(0, 1, id + 1);
    rows.relocate(1, 2);
    EXPECT_EQ(rows[0].id, id);
    EXPECT_TRUE(rows[0].remove);
    EXPECT_EQ(rows[2].id, id + 1);
    EXPECT_FALSE(rows[2].remove);
    EXPECT_TRUE(rows[2].attack_stop_pending);
    EXPECT_EQ(rows[2].elapsed, 17);
}

struct HostVolumes
{
    struct Tail
    {
        std::vector<volume_components> rows;
        volume_components* allocate(cell_slot n) { rows.resize(n); return rows.data(); }
    } staging;
};

struct MotionTables
{
    HostBuffer<real> chemotaxis;
};

struct PlacedColumns : PopulationRows
{
    std::vector<bool> host;
    template<class T> T* allocate(cell_slot count, bool pinned = false)
    {
        host.push_back(pinned);
        return PopulationRows::allocate<T>(count);
    }
};

struct ArchiveRows
{
    std::vector<std::byte> bytes;
    std::vector<std::size_t> sizes;
    std::size_t cursor{};
    bool restoring{};

    template<class T> void column(T* rows, cell_slot count)
    {
        const auto n = sizeof(T) * count;
        if (restoring)
        {
            ASSERT_LE(cursor + n, bytes.size());
            if (n) std::memcpy(rows, bytes.data() + cursor, n);
            cursor += n;
            return;
        }
        sizes.push_back(n);
        const auto* first = reinterpret_cast<const std::byte*>(rows);
        if (n) bytes.insert(bytes.end(), first, first + n);
    }
};

TEST(ResidentGeometry, SplitPlacementLifecycleAndSegments)
{
    HostVolumes storage;
    PopulationRows rows;
    EXPECT_THROW(volume_binding::bind({.host_slots = 4}, storage, rows, 3), std::invalid_argument);
    EXPECT_TRUE(rows.columns.empty());
    auto v = volume_binding::bind({1, true, true, true, true, true, true}, storage, rows, 3);
    EXPECT_EQ(v.split(), 2u);
    volume_state parent{1, 20};
    volume_seed seed{{4, 2, 3, 15}, 6, 12, .25, 80, 7, 2};
    seed.resize(parent, 40);
    v.seed(0, {});
    v.seed(1, seed);
    v.scale_targets(1, 2);
    v.partition(1, parent);
    v.inherit(1, 2);
    v.finish_division(1, 2, resident_mitosis{}, static_cast<const chemical_profile*>(nullptr), 0);
    EXPECT_EQ(parent.total_volume, 20);
    EXPECT_NEAR(parent.radius, std::cbrt(15 / std::acos(-1.0)), 1e-6);
    EXPECT_EQ(&v(2), storage.staging.rows.data());
    EXPECT_EQ(v(1).nuclear, 4);
    EXPECT_EQ(v(2).cytoplasmic_solid, 15);
    EXPECT_EQ(v.nuclear(2, 0), 12);
    EXPECT_EQ(v.capture(2, parent, 0, {}).cytoplasmic_target, 24);
    EXPECT_EQ(v.rupture(2), 80);
    EXPECT_EQ(v.capture(1, parent, 0, {}).nuclei, 2u);
    EXPECT_EQ(v.capture(2, parent, 0, {}).nuclei, 1u);
    v.change_type(2, 99);
    v.relocate(2, 0);
    EXPECT_EQ(v.nuclear(0, 0), 99);
    EXPECT_EQ(v.geometry(0, 0), 7u);
    EXPECT_EQ(v.fraction(0), .25);
    EXPECT_TRUE(v.matches(0, 2));
    ArchiveRows archive;
    const auto transfer = [&] {
        v.checkpoint_components(archive, 3);
        v.checkpoint_targets(archive, 3);
        v.checkpoint_geometry(archive, 3);
    };
    transfer();
    EXPECT_EQ(archive.sizes, (std::vector<std::size_t>{2 * sizeof(volume_components), sizeof(volume_components),
        3 * sizeof(real), 3 * sizeof(real), 3 * sizeof(real), 3 * sizeof(real), 3 * sizeof(unsigned), 3 * sizeof(unsigned)}));
    v.seed(2, {});
    v.death(0, 3);
    EXPECT_EQ(v.nuclear(0, 1), 0);
    archive.restoring = true;
    transfer();
    EXPECT_EQ(archive.cursor, archive.bytes.size());
    EXPECT_EQ(v.nuclear(0, 0), 99);
    EXPECT_EQ(v(2).nuclear_solid, 3);
    EXPECT_TRUE(v.matches(0, 2));
    v.absorb(0, 2, true, 40, parent);
    EXPECT_EQ(v.capture(0, parent, 0, {}).nuclei, 2u);
    EXPECT_EQ(v(0).nuclear_solid, 6);
    EXPECT_EQ(v.nuclear(0, 0), 198);
    v.absorb(0, 1, false, 60, parent);
    EXPECT_EQ(v(0).nuclear_solid, 6);
    EXPECT_EQ(v(0).cytoplasmic_solid, 48);
    for (cell_slot count = 0; count <= 3; ++count)
    {
        ArchiveRows range;
        v.checkpoint_components(range, count);
        EXPECT_EQ(range.bytes.size(), count * sizeof(volume_components));
        EXPECT_EQ(range.sizes[0], std::min<cell_slot>(count, 2) * sizeof(volume_components));
    }
}

TEST(ResidentKinematics, PlacementDefaultsDrawsMotionAndRestart)
{
    MotionTables tables;
    PlacedColumns rows;
    auto off = kinematics_binding::bind({}, tables, rows, 3);
    EXPECT_FALSE(off.enabled());
    ASSERT_NE(off.locations(), nullptr);
    rows.host.clear();
    gpu_motility_input base{};
    base.speed = 7;
    base.bias_direction[2] = 9;
    EXPECT_EQ(off.capture(0, {}, base).speed, 7);
    EXPECT_EQ(off.capture(0, {}, base).bias_direction[2], 9);
    EXPECT_EQ(off.pressure(0), 0);
    auto k = kinematics_binding::bind({{}, {}, true, true, true, true, true, true, true}, tables, rows, 3);
    EXPECT_EQ(rows.host, (std::vector<bool>{false, false, false, true, true, false}));
    std::array<resident_direction, 3> directions{{{{1, 2, 3}}, {}, {}}};
    EXPECT_THROW(k.import(directions, 2, std::memcpy), std::invalid_argument);
    k.import(directions, 3, std::memcpy);
    k.seed(0, {8, 12, {}, {{2, 3, 4}}, {{4, 5, 6}}});
    EXPECT_EQ(k.orientation(0).axes[2], 3);
    k.inherit(0, 2);
    EXPECT_EQ(k.pressure(2), 0);
    EXPECT_EQ(k.pressure(0), 8);
    EXPECT_EQ(k.motility(2).axes[1], 5);
    kinematics_state state{{2, 4, 6}};
    k.birth(2, state, 17, 9, 42, false);
    resident_direction expected{};
    random_unit_direction(cell_random(17, 9, 42, 12, 0), cell_random(17, 9, 42, 12, 1), false, expected.axes);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(state.previous_velocity[i], 0);
        EXPECT_EQ(k.orientation(2).axes[i], expected.axes[i]);
    }
    k.generate(1, 17, 52, true);
    random_unit_direction(cell_random(17, 0, 52, 15, 3), cell_random(17, 0, 52, 15, 4), true, expected.axes);
    EXPECT_EQ(k.orientation(1).axes[0], expected.axes[0]);
    EXPECT_EQ(k.orientation(1).axes[2], 0);
    const auto* locations = k.locations();
    gpu_motion_step step{};
    step.current_scale = 1.5;
    step.previous_scale = -.5;
    state = {{2, 4, 6}};
    const real force[]{2, 1, 3};
    ASSERT_TRUE(k.integrate(2, state, k.location(2), force, step, false, spatial_dimension::plane_xy, well_boundary{}));
    EXPECT_EQ(local_um(locations[2].position[0]), 8);
    EXPECT_EQ(local_um(locations[2].position[1]), 7);
    EXPECT_EQ(state.previous_velocity[1], 6);
    EXPECT_EQ(state.previous_velocity[2], 0);
    gpu_cell_location parent{}, daughter{};
    k.separate(parent, daughter, {{2, 0, 0}}, division_offsets{}, well_boundary{});
    EXPECT_EQ(local_um(parent.position[0]), -1);
    EXPECT_EQ(local_um(daughter.position[0]), 2);
    k.merge(parent, daughter, 2, 1, 3, well_boundary{});
    EXPECT_EQ(local_um(parent.position[0]), 0);
    k.record_pressure(2, 13);
    k.relocate(2, 1);
    EXPECT_EQ(local_um(locations[1].position[0]), 8);
    EXPECT_EQ(k.pressure(1), 13);
    k.change_type(1, base);
    EXPECT_EQ(k.motility(1).axes[0], 0);
    EXPECT_EQ(k.capture(1, state, {}).speed, 7);
    EXPECT_EQ(k.capture(1, state, {}).bias_direction[2], 9);
    ArchiveRows archive;
    const auto transfer = [&] {
        k.checkpoint_locations(archive, 3);
        k.checkpoint_motion(archive, 3);
        k.checkpoint_speed(archive, 3);
    };
    transfer();
    k.seed(1, {});
    archive.restoring = true;
    transfer();
    EXPECT_EQ(archive.cursor, archive.bytes.size());
    EXPECT_EQ(k.pressure(1), 13);
    EXPECT_EQ(k.capture(1, state, {}).speed, 7);
}

TEST(ResidentKinematics, CoordinatePrecisionAndInsertion)
{
    gpu_motion_grid bounds{};
    bounds.dimension = spatial_dimension::plane_xy;
    for (int i = 0; i < 3; ++i)
    {
        bounds.minimum[i] = -10;
        bounds.maximum[i] = 10;
        bounds.first_tick[i] = -1000000;
        bounds.last_tick[i] = 1000000;
    }
    const auto point = generated_location(bounds, {}, {}, 17, 52);
    for (int i = 0; i < 2; ++i)
    {
#if PHYSICELL_FP32
        const auto draw = cell_random_bits(17, 0, 52, 15, i) >> 32;
        EXPECT_EQ(point.position[i].ticks(), std::lround(2000000.0 * draw / 4294967296.0) - 1000000);
#else
        EXPECT_EQ(point.position[i], -10 + 20 * cell_random(17, 0, 52, 15, i));
#endif
    }
    EXPECT_EQ(local_um(point.position[2]), 0);
    const coordinate input[]{1.23456, -2.12345, 3.45678};
    const auto inserted = inserted_location(input);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(local_um(input[i]), local_um(inserted.position[i]));
}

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
            cells[slot].volume.total_volume = 1000;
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

        resident_chemistry ledger{};
        removal_ledger_storage<HostBuffer> totals;
        ledger.persistent.removal_ledger = removal_ledger_binding<HostBuffer>::bind({0, 1}, totals);
        ledger.record_removal(0, 0, pools);
        EXPECT_DOUBLE_EQ(ledger.persistent.removal_ledger.cumulative().totals[0], pools.available(0, 0));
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
    PopulationRows rows;
    std::array<chemical_profile, 2> profiles{};
    std::array<resident_type, 2> types{};
    resident_phase phase{};
    resident_volume_profile volume{};
    resident_phenotype_profile phenotype{};
    view.cells = resident_cell_rows(cells.data());
    view.kinematics = resident_kinematics(locations.data());
    view.volume = resident_volume({nullptr, volumes.data(), 0});
    view.cycle.types = types.data();
    view.cycle.phases = &phase;
    view.cycle.slots.bind(rows, 3);
    view.volume.bind_profiles(&volume, nullptr);
    view.cycle.phenotype_profiles = &phenotype;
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
    view.adhesion = resident_adhesion(rows.allocate<unsigned int>(3));
    view.attachment_limits = attachment_limits_binding::bind(true, rows, 3);
    view.cell_damage = cell_damage_binding::bind(true, rows, 3);
    types[1].attachment_limit = 12;
    types[1].damage = 4;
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
        cells[slot].volume.total_volume = 20;

        resident_seed seed{};
        seed.volume.components = {4, 0, 4, 16};
        seed.adhesion = {3, 5};
        seed.cell_damage = {2};
        resident_seed_columns(view, slot, seed, custom_seed::defaults);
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
    EXPECT_EQ(view.adhesion.profile(1), 3u);
    EXPECT_EQ(view.attachment_limit(1), 5u);
    EXPECT_EQ(view.cell_damage.value(1), 2);
    resident_change_type(view, 1, 1);
    EXPECT_EQ(view.adhesion.profile(1), 0u);
    EXPECT_EQ(view.attachment_limit(1), 12u);
    EXPECT_EQ(view.cell_damage.value(1), 4);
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
    view.cycle.types_count = 2;
    view.cycle.asymmetric_probabilities = probabilities.data();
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
    EXPECT_EQ(view.attachment_limit(0), 12u);
    EXPECT_EQ(view.cell_damage.value(0), 4);
    EXPECT_EQ(view.adhesion.profile(2), 3u);
    EXPECT_EQ(view.attachment_limit(2), 5u);
    EXPECT_EQ(view.cell_damage.value(2), 2);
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
    EXPECT_EQ(cells[1].volume.total_volume, 14);
    resident_start_death(view, 0, types[1], 0);
    check(53, 0, .375);
    EXPECT_EQ(cells[0].volume.total_volume, 14);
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
    HostVolumes volume_storage_fixture;
    auto volume = volume_binding::bind({.nuclei = true}, volume_storage_fixture, columns, 3);
    gpu_lifecycle_result decision{};
    decision.divide = true;
    const auto lineage = columns.bind_lineage();
    ASSERT_TRUE(resolve_mitotic_exit(chemistry, lineage, volume, 0, 0, 41, 17, 2, decision));
    EXPECT_FALSE(decision.divide);
    EXPECT_EQ(volume.capture(0, {}, 0, {}).nuclei, 2u);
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
    ASSERT_TRUE(resolve_mitotic_exit(chemistry, lineage, volume, 0, 0, 41, 17, 3, decision));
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

namespace
{
using namespace BioFVM;

struct RemovalRows
{
    resident_view view{};
    resident_control control{.count = 5};
    std::array<resident_cell_state, 5> cells{};
    std::array<gpu_cell_location, 5> locations{};
    std::array<volume_components, 5> volumes{};
    std::array<cell_slot, 5> slots{}, indices{};
    resident_removals pending{slots.data(), indices.data()};
    PopulationRows columns;

    RemovalRows()
    {
        view.cells = resident_cell_rows(cells.data());
        view.runtime.control = &control;
        view.kinematics = resident_kinematics(locations.data());
        view.volume = resident_volume({nullptr, volumes.data(), 0});
        view.attachment_limits = attachment_limits_binding::bind(true, columns, 5);
        view.cell_damage = cell_damage_binding::bind(true, columns, 5);
        for (cell_slot slot = 0; slot < 5; ++slot)
        {
            cells[slot].id = 101 + slot;
            view.cell_damage.seed(slot, {real(11 + slot)});
            view.attachment_limits.seed(slot, 21 + slot);
        }
    }
};

TEST(ResidentRemoval, LinkedTailIsBothAttackerAndTarget)
{
    RemovalRows rows;
    auto& view = rows.view;
    std::array<unsigned int, 5> counts{};
    std::array<cell_slot, 15> targets{};
    std::array<unsigned char, 15> masks{};
    std::array<resident_attack_state, 5> records{};
    std::array<attack_links, 5> links{};
    std::array<mechanics_membership_link, 5> members{};
    cell_slot head = gpu_no_contact, tail = gpu_no_contact;
    view.spatial.members = members.data();
    view.spatial.heads = &head;
    view.spatial.tails = &tail;
    view.attacks = {records.data(), links.data()};
    view.springs = {counts.data(), targets.data(), masks.data(), 3};
    for (cell_slot i = 0; i < 5; ++i)
    {
        view.attacks.seed(i);
        view.spatial.append_to_bin(i, 0);
    }
    const auto attack = [&](cell_slot source, cell_slot target) {
        view.attacks.start(source, target);
        ASSERT_TRUE(view.springs.attach(source, target, spring_owner::attack));
    };
    attack(0, 1);
    attack(1, 4);
    attack(4, 2);
    attack(3, 4);
    ASSERT_TRUE(view.springs.attach(3, 4, spring_owner::adhesion));
    resident_remove_linked(view, rows.pending, 1);
    EXPECT_EQ(rows.control.count, 4u);
    EXPECT_EQ(view.cells[1].id, 105u);
    EXPECT_EQ(view.cell_damage.value(1), 15);
    EXPECT_EQ(view.attachment_limits.base(1, 0), 25u);
    EXPECT_EQ(view.attacks.target(0), gpu_no_contact);
    EXPECT_EQ(view.cells[view.attacks.target(1)].id, 103u);
    EXPECT_EQ(view.cells[view.attacks.target(3)].id, 105u);
    EXPECT_EQ(view.springs.count(0), 0u);
    EXPECT_EQ(view.springs.count(1), 2u);
    EXPECT_EQ(view.springs.neighbors(3)[0], 1u);
    EXPECT_EQ(view.springs.neighbors(2)[0], 1u);
    EXPECT_TRUE(view.springs.owned_by(3, 0, spring_owner::adhesion));
    EXPECT_EQ(members[head].next, 1u);
    EXPECT_EQ(members[2].previous, 1u);
    resident_remove_linked(view, rows.pending, 1);
    EXPECT_EQ(view.cells[1].id, 104u);
    EXPECT_EQ(view.attacks.target(1), gpu_no_contact);
    EXPECT_EQ(view.springs.count(1), 0u);
    EXPECT_EQ(view.springs.count(2), 0u);
}

TEST(ResidentRemoval, IndependentVacanciesFollowRemovedTailWithoutMechanics)
{
    RemovalRows rows;
    auto& view = rows.view;
    ASSERT_FALSE(view.spatial.members || view.attacks || view.springs.enabled());
    rows.control.count = 3;
    rows.slots[0] = 1;
    rows.slots[1] = 4;
    rows.indices[4] = 1;
    rows.cells[1].remove = rows.cells[4].remove = true;
    resident_fill_vacancy(view, rows.pending, 2, 0);
    resident_fill_vacancy(view, rows.pending, 2, 1);
    EXPECT_EQ(rows.cells[0].id, 101u);
    EXPECT_EQ(rows.cells[1].id, 104u);
    EXPECT_EQ(rows.cells[2].id, 103u);
    EXPECT_EQ(view.cell_damage.value(1), 14);
    EXPECT_EQ(view.attachment_limits.base(1, 0), 24u);
}
}
