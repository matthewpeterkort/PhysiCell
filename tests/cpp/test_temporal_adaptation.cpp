// Run the host side of the resident temporal-adaptation lifecycle with borrowed host rows.
#include "simulation/intracellular/storage/protein_synthesis.h"
#include "simulation/mechanics/storage/temporal.h"
#include "simulation/mechanics/population/mechanics.h"
#include "simulation/population/lifecycle/division/daughter.h"
#include "simulation/population/lifecycle/removal/relocate.h"
#include "simulation/population/phenotype/phenotype.h"
#include "simulation/mechanics/population/contacts/interactions.h"

#include "simulation/population/lifecycle/seeding/position.h"
#include "simulation/population/transport/membrane/hybrid.h"
#include "population_rows.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <gtest/gtest.h>
#include <type_traits>
#include <vector>

namespace
{
using namespace BioFVM;

struct TemporalProteinColumns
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

struct TemporalFixture
{
    resident_view view{};
    resident_control control{};
    std::array<resident_cell_state, 3> cells{};
    std::array<volume_components, 3> volumes{};
    std::array<gpu_cell_location, 3> locations{};
    PopulationRows rows;
    std::array<chemical_profile, 2> profiles{};
    std::array<resident_type, 2> types{};
    resident_phase phase{};
    resident_volume_profile volume{};
    resident_phenotype_profile phenotype{};
    TemporalProteinColumns protein_columns;
    reaction_tables_storage<HostBuffer> tables;
    substrates_storage<HostBuffer> fields;
    secretion_storage<HostBuffer> rates;
    std::array<real, 2> probabilities{0, 1};

    TemporalFixture()
    {
        types[0].motility.temporal = true;
        types[0].motility.initial_adaptation = real(.25);
        types[1].motility.temporal = true;
        types[1].motility.initial_adaptation = real(.75);

        view.cells = resident_cell_rows(cells.data());
        control.count = 3;
        view.runtime.control = &control;
        view.kinematics = resident_kinematics(locations.data());
        view.volume = resident_volume({nullptr, volumes.data(), 0});
        view.cycle.types = types.data();
        view.cycle.types_count = 2;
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
        view.chemistry.persistent.reaction_tables = reaction_tables_binding<HostBuffer>::bind(parameters, tables);
        view.chemistry.persistent.protein_synthesis =
            protein_synthesis_binding::bind(protein_synthesis_requirements::resolve(profiles), protein_columns, 3);
        view.adhesion = resident_adhesion(rows.allocate<unsigned int>(3));
        view.attachment_limits = attachment_limits_binding::bind(true, rows, 3);
        view.cell_damage = cell_damage_binding::bind(true, rows, 3);
        types[1].attachment_limit = 12;
        types[1].damage = 4;
        types[0].hypoxia.initial = real(.25);
        types[1].hypoxia.initial = real(.75);
        view.hypoxia = hypoxia_binding::bind(true, rows, 3);
        view.temporal_adaptation = temporal_adaptation_binding::bind(true, rows, 3);
        view.internalized = internalized_binding::bind(1, rows, 3);
        view.metabolism = {rows.allocate<real>(3), 1};
        view.substrates = substrates_binding<HostBuffer>::bind(
            {{{.secretion = 2}, {.secretion = 4}}, {}, 2, 3, 1, false}, fields, rows, 3);
        view.secretion = secretion_binding<HostBuffer>::bind({{1}, 1}, rates, rows, 3);
        view.custom_data = rows.bind_custom();
        view.rule_state = rows.bind_rules();
        view.lineage = rows.bind_lineage();
    }

    void insert(cell_slot slot, gpu_cell_id id, unsigned int type = 0)
    {
        cells[slot] = {};
        cells[slot].death = -1;
        cells[slot].id = id;
        cells[slot].type = static_cast<resident_type_index>(type);
        cells[slot].volume.total_volume = 20;

        resident_seed seed{};
        seed.state.type = static_cast<resident_type_index>(type);
        seed.volume.components = {4, 0, 4, 16};
        seed.adhesion = {3, 5};
        seed.cell_damage = {2};
        resident_seed_columns(view, slot, seed, custom_seed::defaults);
    }
};

struct KinematicsTables
{
    HostBuffer<real> chemotaxis;
};

struct VolumeTail
{
    struct Storage
    {
        std::vector<volume_components> rows;
        volume_components* allocate(cell_slot count)
        {
            rows.resize(count);
            return rows.data();
        }
    } staging;
};

TEST(TemporalAdaptation, SeedsInitialValueAndResetsStaleSlots)
{
    TemporalFixture fixture;
    fixture.insert(0, 7, 0);
    fixture.insert(1, 41, 1);
    EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.25));
    EXPECT_EQ(fixture.view.temporal_adaptation.value(1), real(.75));

    fixture.view.temporal_adaptation.assign(0, real(.9));
    EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.9));
    fixture.insert(0, 9);
    EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.25));
}

TEST(TemporalAdaptation, TypeChangeResetsToDestinationInitial)
{
    TemporalFixture fixture;
    fixture.insert(0, 7, 0);
    fixture.insert(1, 41, 1);
    fixture.view.temporal_adaptation.assign(1, real(.4));
    resident_change_type(fixture.view, 1, 0);
    EXPECT_EQ(fixture.cells[1].type, 0u);
    EXPECT_EQ(fixture.view.temporal_adaptation.value(1), real(.25));
    resident_change_type(fixture.view, 1, 1);
    EXPECT_EQ(fixture.cells[1].type, 1u);
    EXPECT_EQ(fixture.view.temporal_adaptation.value(1), real(.75));
}

TEST(TemporalAdaptation, DivisionInheritsForSymmetricAndResetsForAsymmetric)
{
    gpu_motion_grid grid{};
    for (int i = 0; i < 3; ++i)
    {
        grid.extent[i] = 1;
        grid.minimum[i] = -50;
        grid.maximum[i] = 50;
        grid.spacing[i] = 100;
    }

    {
        TemporalFixture fixture;
        fixture.insert(0, 7);
        fixture.insert(2, 41);
        fixture.view.temporal_adaptation.assign(0, real(.6));
        fixture.types[0].asymmetric = false;
        resident_divide_cell(fixture.view, {grid, grid}, 2, 0, 1, 53);
        EXPECT_EQ(fixture.cells[1].type, 0u);
        EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.6));
        EXPECT_EQ(fixture.view.temporal_adaptation.value(1), real(.6));
    }

    {
        TemporalFixture fixture;
        fixture.insert(1, 41);
        fixture.insert(2, 99);
        fixture.view.temporal_adaptation.assign(1, real(.6));
        fixture.types[0].asymmetric = true;
        fixture.view.cycle.types_count = 2;
        fixture.view.cycle.asymmetric_probabilities = fixture.probabilities.data();
        resident_divide_cell(fixture.view, {grid, grid}, 2, 1, 2, 53);
        EXPECT_EQ(fixture.cells[2].type, 1u);
        EXPECT_EQ(fixture.view.temporal_adaptation.value(1), real(.6));
        EXPECT_EQ(fixture.view.temporal_adaptation.value(2), real(.75));
    }
}

TEST(TemporalAdaptation, RelocationPreservesPackedAdaptation)
{
    TemporalFixture fixture;
    fixture.insert(0, 7);
    fixture.view.temporal_adaptation.assign(0, real(.37));
    resident_move_tail(fixture.view, 0, 2);
    EXPECT_EQ(fixture.view.temporal_adaptation.value(2), real(.37));
    fixture.insert(2, 17);
    EXPECT_EQ(fixture.view.temporal_adaptation.value(2), real(.25));
}

TEST(TemporalAdaptation, CheckpointRoundTripsExactStoredValues)
{
    TemporalFixture fixture;
    fixture.insert(0, 7);
    fixture.insert(1, 41);
    fixture.insert(2, 17);
    fixture.view.temporal_adaptation.assign(0, real(.125));
    fixture.view.temporal_adaptation.assign(1, real(.5));
    fixture.view.temporal_adaptation.assign(2, real(.875));

    metabolic_readout captured;
    fixture.view.temporal_adaptation.capture(captured, 3,
        [](void* dst, const void* src, std::size_t n) { std::memcpy(dst, src, n); });
    ASSERT_TRUE(captured.enabled);
    ASSERT_EQ(captured.values.size(), 3u);
    EXPECT_EQ(captured.values[0], real(.125));
    EXPECT_EQ(captured.values[1], real(.5));
    EXPECT_EQ(captured.values[2], real(.875));

    ArchiveRows archive;
    fixture.view.temporal_adaptation.checkpoint(archive, 3);
    ASSERT_EQ(archive.sizes.size(), 1u);
    EXPECT_EQ(archive.sizes[0], 3 * sizeof(real));

    fixture.view.temporal_adaptation.assign(0, real(.2));
    fixture.view.temporal_adaptation.assign(1, real(.3));
    fixture.view.temporal_adaptation.assign(2, real(.4));
    archive.restoring = true;
    fixture.view.temporal_adaptation.checkpoint(archive, 3);
    EXPECT_EQ(archive.cursor, archive.bytes.size());
    EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.125));
    EXPECT_EQ(fixture.view.temporal_adaptation.value(1), real(.5));
    EXPECT_EQ(fixture.view.temporal_adaptation.value(2), real(.875));
}

struct CountingColumns
{
    std::array<real, 4> storage{};
    unsigned int allocations{};

    template<class T> T* allocate(cell_slot count)
    {
        static_assert(std::is_same_v<T, real>);
        ++allocations;
        EXPECT_EQ(count, 3u);
        return storage.data();
    }
};

TEST(TemporalAdaptation, DisabledOwnerAllocatesNothingAndWritesNothing)
{
    CountingColumns columns;
    auto view = temporal_adaptation_binding::bind(false, columns, 3);
    EXPECT_EQ(columns.allocations, 0u);
    EXPECT_FALSE(view.enabled());
    EXPECT_EQ(view.value(0), 0);
    gpu_motility_input seed{};
    seed.initial_adaptation = real(.6);
    gpu_motility_input change{};
    change.initial_adaptation = real(.7);
    view.seed(0, seed);
    view.change_type(0, change);
    view.assign(0, real(.8));
    view.inherit(0, 1);
    EXPECT_EQ(view.value(0), 0);
    EXPECT_EQ(view.value(1), 0);

    ArchiveRows archive;
    view.checkpoint(archive, 3);
    EXPECT_TRUE(archive.sizes.empty());
    EXPECT_TRUE(archive.bytes.empty());

    metabolic_readout captured;
    captured.enabled = true;
    captured.values.push_back(real(1));
    view.capture(captured, 3, [](void*, const void*, std::size_t) {});
    EXPECT_FALSE(captured.enabled);
    EXPECT_TRUE(captured.values.empty());

    auto enabled = temporal_adaptation_binding::bind(true, columns, 3);
    EXPECT_EQ(columns.allocations, 1u);
    EXPECT_TRUE(enabled.enabled());
    gpu_motility_input initial{};
    initial.initial_adaptation = real(.5);
    enabled.seed(2, initial);
    EXPECT_EQ(enabled.value(2), real(.5));
}

TEST(TemporalAdaptation, DeathFreezesAdaptation)
{
    TemporalFixture fixture;
    KinematicsTables tables;
    kinematics_requirements kinematics{};
    kinematics.motility = true;
    fixture.view.kinematics = kinematics_binding::bind(kinematics, tables, fixture.rows, 3);
    fixture.insert(0, 7);
    fixture.insert(1, 41);

    auto& motility = fixture.types[0].motility;
    fixture.types[0].motile = true;
    motility.temporal = true;
    motility.half_saturation = real(1);
    motility.adaptation_time = real(2);
    motility.tumble_response = real(2);
    motility.speed = real(12);
    motility.draw.persistence_time = real(1);
    fixture.view.temporal_adaptation.assign(0, real(.37));
    fixture.view.temporal_adaptation.assign(1, real(.25));

    resident_start_death(fixture.view, 0, fixture.types[0], 0);
    ASSERT_EQ(fixture.cells[0].death, 0);
    EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.37));

    const std::array<real, 1> density{real(1)};
    const gpu_gradient_spacing spacing{real(2), real(2), real(2)};
    resident_update_motility(fixture.view, 0, density.data(), 1, 1, 1, 1, spacing, real(.5), 0);
    EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.37));

    resident_update_motility(fixture.view, 1, density.data(), 1, 1, 1, 1, spacing, real(.5), 0);
    const double expected = .5 + (.25 - .5) * std::exp(-.5 / 2.0);
    const double tolerance = sizeof(real) == sizeof(float) ? 1e-6 : 1e-12;
    EXPECT_NEAR(double(fixture.view.temporal_adaptation.value(1)), expected, tolerance);
}

TEST(TemporalAdaptation, RemovalCompactionDropsAdaptation)
{
    TemporalFixture fixture;
    fixture.insert(0, 7);
    fixture.insert(1, 41);
    fixture.insert(2, 17);
    fixture.view.temporal_adaptation.assign(0, real(.2));
    fixture.view.temporal_adaptation.assign(1, real(.6));
    fixture.view.temporal_adaptation.assign(2, real(.9));

    std::array<cell_slot, 3> slots{};
    std::array<cell_slot, 3> indices{};
    const resident_removals pending{slots.data(), indices.data()};
    resident_remove_linked(fixture.view, pending, 1);

    EXPECT_EQ(fixture.control.count, 2u);
    EXPECT_EQ(fixture.cells[0].id, 7u);
    EXPECT_EQ(fixture.cells[1].id, 17u);
    EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.2));
    EXPECT_EQ(fixture.view.temporal_adaptation.value(1), real(.9));
}

TEST(TemporalAdaptation, IngestionDoesNotTransferAdaptation)
{
    TemporalFixture fixture;
    fixture.insert(0, 7);
    fixture.insert(1, 41);
    fixture.view.temporal_adaptation.assign(0, real(.37));
    fixture.view.temporal_adaptation.assign(1, real(.81));

    ASSERT_TRUE(resident_absorb(fixture.view, 0, 1, false));
    EXPECT_FALSE(fixture.cells[1].active);
    EXPECT_EQ(fixture.cells[1].volume.total_volume, real(0));
    EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.37));
    EXPECT_EQ(fixture.view.temporal_adaptation.value(1), real(.81));
}

TEST(TemporalAdaptation, FusionDoesNotTransferAdaptation)
{
    TemporalFixture fixture;
    VolumeTail tail;
    volume_requirements volume{};
    volume.nuclear = true;
    fixture.view.volume = volume_binding::bind(volume, tail, fixture.rows, 3);
    fixture.insert(0, 7);
    fixture.insert(1, 41);
    fixture.view.temporal_adaptation.assign(0, real(.37));
    fixture.view.temporal_adaptation.assign(1, real(.81));

    ASSERT_TRUE(resident_absorb(fixture.view, 0, 1, true));
    EXPECT_FALSE(fixture.cells[1].active);
    EXPECT_EQ(fixture.cells[1].volume.total_volume, real(0));
    EXPECT_EQ(fixture.view.temporal_adaptation.value(0), real(.37));
    EXPECT_EQ(fixture.view.temporal_adaptation.value(1), real(.81));
}
}
