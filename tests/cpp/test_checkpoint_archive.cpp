#include "simulation/population/storage/exchange.h"
#include "simulation/population/storage/metabolism.h"
#include "simulation/population/setup_data.h"
#include "population_rows.h"
#include "simulation/intracellular/storage/protein_synthesis.h"
#include "simulation/intracellular/storage/chromatin.h"
#include "simulation/intracellular/state/owners.h"
#include "io/checkpoint/archive.h"
#include "io/checkpoint/input_fingerprint.h"
#include "io/input/model_config.h"

#include <array>
#include <algorithm>
#include <cstring>
#include <vector>
#include <gtest/gtest.h>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

#include <unistd.h>

namespace
{
using namespace PhysiCell::checkpoint;
namespace fs = std::filesystem;

struct Directory
{
    fs::path path;

    Directory()
    {
        auto pattern = (fs::temp_directory_path() / "physicell-check-XXXXXX").string();
        if (!::mkdtemp(pattern.data()))
            throw std::runtime_error("Cannot create temporary checkpoint directory");
        path = pattern;
    }

    ~Directory()
    {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void save(const fs::path& file, std::uint64_t id, bool complete = true)
{
    Archive archive(file, Archive::Mode::write);
    archive.expect(1u, "schema");
    archive.value(id);
    std::array<std::byte, 17> unaligned{};
    archive.transfer(unaligned);
    if (complete)
        archive.finish();
}

std::uint64_t load(const fs::path& file, unsigned int schema = 1)
{
    Archive archive(file, Archive::Mode::read);
    archive.expect(schema, "schema");
    std::uint64_t id = 0;
    archive.value(id);
    std::array<std::byte, 17> unaligned;
    archive.transfer(unaligned);
    archive.finish();
    return id;
}
} // namespace

TEST(CheckpointArchive, AtomicallyReplacesCompleteArchives)
{
    const Directory dir;
    const auto target = dir.path / "state";
    constexpr auto first = (std::uint64_t{1} << 53) + 1;
    save(target, first);
    EXPECT_TRUE(load(target) == first);
    save(target, 13, false);
    EXPECT_TRUE(load(target) == first);
    EXPECT_TRUE(std::distance(fs::directory_iterator(dir.path), fs::directory_iterator{}) == 1);
    save(target, 23);
    EXPECT_EQ(load(target), 23);
}

TEST(CheckpointArchive, RejectsInvalidArchives)
{
    const Directory dir;
    const auto target = dir.path / "state";
    save(target, 23);
    EXPECT_THROW(load(target, 2), std::runtime_error);
    const auto size = fs::file_size(target);
    std::ofstream(target, std::ios::app | std::ios::binary).put('x');
    EXPECT_THROW(load(target), std::runtime_error);
    fs::resize_file(target, size);
    std::fstream(target, std::ios::in | std::ios::out | std::ios::binary).seekp(15).put('x');
    EXPECT_THROW(load(target), std::runtime_error);
    fs::resize_file(target, size - 12);
    EXPECT_THROW(load(target), std::runtime_error);

}

TEST(CheckpointArchive, ProtectsInputsAndDetectsModifications)
{
    const Directory dir;
    const auto unrelated = dir.path / "model.yaml";
    std::ofstream(unrelated) << "domain: {}\n";
    Digest before, after;
    before.include(unrelated);
    EXPECT_THROW(save(unrelated, 19), std::runtime_error);
    after.include(unrelated);
    EXPECT_TRUE(before.value() == after.value());
    Inputs observed;
    observed.add(unrelated);
    const auto read_time = fs::last_write_time(unrelated);
    std::ofstream(unrelated, std::ios::app) << "overall: {}\n";
    fs::last_write_time(unrelated, read_time + std::chrono::seconds(2));
    EXPECT_THROW(observed.fingerprint(), std::runtime_error);

}

TEST(CheckpointArchive, PackedModelFingerprintIncludesEmbeddedZeros)
{
    Inputs first, repeated, changed;
    std::array<std::uint8_t, 3> bytes{1, 0, 2};
    first.add_model(bytes);
    repeated.add_model(bytes);
    bytes.back() = 3;
    changed.add_model(bytes);
    EXPECT_EQ(first.fingerprint(), repeated.fingerprint());
    EXPECT_NE(first.fingerprint(), changed.fingerprint());
}

TEST(CheckpointArchive, NamedModelsShareAFileButHaveDistinctInputs)
{
    const Directory dir;
    const auto path = (dir.path / "experiment.yaml").string();
    std::ofstream(path) << "records:\n  baseline: {overall: {max_time: 17}}\n  control: {overall: {max_time: 29}}\n  invalid: 3\n";
    const auto [file, name] = PhysiCell::model_location(path + "#control");
    ASSERT_EQ(file, path);
    EXPECT_EQ(PhysiCell::Model_Config(file, name).object().overall->max_time, 29);
    EXPECT_EQ(PhysiCell::Model_Config(file, "baseline").object().overall->max_time, 17);
    EXPECT_THROW(PhysiCell::Model_Config(file, "missing"), std::invalid_argument);
    EXPECT_THROW(PhysiCell::Model_Config(file, "invalid"), std::invalid_argument);
    EXPECT_THROW(PhysiCell::model_location(path + "#"), std::invalid_argument);
    Inputs baseline, control;
    baseline.add(file, "baseline");
    control.add(file, name);
    EXPECT_NE(baseline.fingerprint(), control.fingerprint());
    std::ofstream(path + "#control") << "seed: 42\n";
    EXPECT_TRUE(PhysiCell::model_location(path + "#control").second.empty());
}

namespace
{
using namespace BioFVM;

struct HostStream
{
    Archive archive;
    std::size_t elements{};

    template<class T> void column(T* data, std::size_t count)
    {
        elements += count;
        archive.expect<std::uint64_t>(count * sizeof(T), "column size");
        archive.transfer(std::as_writable_bytes(std::span(data, count)));
    }
};

template<class T> concept WritableRates = requires(T t) { t.rates_at(0)[0] = 1; };
template<class T> concept PublicRuleContacts = requires(T t) { t.contacts_at(0); };
template<class T> concept PublicObserverCounts = requires(T t) { t.counts[0]; };
template<class T> concept PublicCustomValues = requires(T t) { t.values[0]; };
template<class T> concept PublicCustomRow = requires(T t) { t.row(0); };
template<class T> concept PublicAncestry = requires(T t) { t.ancestry[0]; };
template<class T> concept PublicEvents = requires(T t) { t.events.data(); };
static_assert(!WritableRates<resident_rule_state> && !PublicRuleContacts<resident_rule_state>);
static_assert(!PublicObserverCounts<rule_contact_observation>);
static_assert(!PublicCustomValues<resident_custom_data> && !PublicCustomRow<resident_custom_data>);
static_assert(!PublicAncestry<resident_lineage> && !PublicEvents<lineage_event_storage<HostBuffer>>);
static_assert(PersistentBinding<custom_data_binding<HostBuffer>, PopulationRows, cell_slot>);
static_assert(PersistentBinding<rule_state_binding<HostBuffer>, PopulationRows, cell_slot>);
static_assert(PersistentBinding<lineage_binding<HostBuffer>, PopulationRows, cell_slot>);
static_assert(ParameterBinding<rule_program_binding<HostBuffer>>);
static_assert(PersistentBinding<intracellular_binding<HostBuffer>, PopulationRows, cell_slot>);
static_assert(PersistentBinding<secretion_binding<HostBuffer>, PopulationRows, cell_slot>);
static_assert(ColumnBinding<internalized_binding, PopulationRows, cell_slot>);
static_assert(!PublicCustomValues<resident_metabolic_fluxes> && !PublicCustomValues<resident_biosynthesis_view>);
static_assert(!PublicCustomValues<resident_hypoxia_memory>);
static_assert(std::same_as<decltype(resident_secretion_rates{}.column(0)), const real*>);

TEST(PopulationRows, OptionalTablesValidateBeforeAllocation)
{
    PopulationRows rows;
    intracellular_storage<HostBuffer> storage;
    std::vector<resident_membrane> layout(2);
    std::vector<primitives::membrane_carrier> carriers;
    const auto bind = [&] { return intracellular_binding<HostBuffer>::bind({layout, carriers, 1, 2}, storage, rows, 2); };
    layout[0].carrier_count = 1;
    EXPECT_THROW(bind(), std::invalid_argument);
    EXPECT_TRUE(storage.layout().empty());
    EXPECT_TRUE(rows.columns.empty());
    carriers.push_back({.capacity = 3});
    EXPECT_EQ(bind().carrier_range(0)->capacity, 3);
    layout[0].carrier_count = 0;
    carriers.clear();
    EXPECT_TRUE(bind().enabled());
    layout.clear();
    EXPECT_FALSE(bind().enabled());
    EXPECT_EQ(rows.columns.size(), 2u);

    chemistry_program program;
    program.profiles.resize(1);
    EXPECT_NO_THROW(program.validate_regulators());
    program.profiles[0].synthesis.capacity_regulators = {0, 1};
    EXPECT_THROW(program.validate_regulators(), std::invalid_argument);
    program.regulators.resize(1);
    EXPECT_NO_THROW(program.validate_regulators());
    program.profiles[0].forks.restart_regulators = {1, 0};
    EXPECT_THROW(program.validate_regulators(), std::invalid_argument);

    const std::vector<resident_biosynthesis_type> types(1);
    const std::vector<resident_biosynthesis_term> terms;
    EXPECT_THROW((void)tables_enabled(types, terms), std::logic_error);
    const std::vector<metabolic_column> columns{{0, 1, metabolic_direction::uptake}};
    const std::vector<michaelis_menten> kinetics{{0, 0, 0}};
    const std::vector<product_release> yields;
    EXPECT_TRUE((flux_program{columns, kinetics, yields, 1, 1}.enabled()));
    EXPECT_THROW((flux_program{columns, kinetics, yields, 2, 1}.enabled()), std::invalid_argument);
}

struct ExchangeArchive
{
    std::vector<real*> positions;
    void column(real* values, cell_slot rows)
    {
        EXPECT_EQ(rows, 2u);
        positions.push_back(values);
    }
};

TEST(PopulationRows, SparseExchangeProfilesAndArchivePositions)
{
    PopulationRows rows;
    substrates_storage<HostBuffer> profiles;
    secretion_storage<HostBuffer> rates;
    const std::vector<resident_substrate> table{{.secretion = 1}, {.secretion = 2},
        {.secretion = 3}, {.secretion = 4}, {.uptake = 5}, {.uptake = 6}};
    const std::vector<unsigned int> input{3, 0};
    EXPECT_THROW(substrates_binding<HostBuffer>::bind({table, input, 3, 2, 2, true}, profiles, rows, 2),
                 std::invalid_argument);
    EXPECT_TRUE(rows.columns.empty());
    const auto fields = substrates_binding<HostBuffer>::bind({table, input, 2, 2, 2, true}, profiles, rows, 2);
    const auto source = fields.initialize(input, 2, std::memcpy);
    fields.seed(0, source);
    fields.inherit(0, 1);
    EXPECT_EQ(fields.exchange(1, 1, 1).uptake, 6);
    fields.change_type(1);
    EXPECT_EQ(fields.exchange(1, 1, 1).secretion, 4);
    substrate_snapshot output;
    fields.capture(output, 2, profiles.layout(), std::memcpy);
    EXPECT_EQ(output.exchange(0, 2)[0].uptake, 5);
    EXPECT_EQ(output.exchange(1, 2), nullptr);
    fields.relocate(0, 1);
    fields.seed(0, substrate_seed::defaults);
    EXPECT_EQ(fields.exchange(0, 0, 1).secretion, 2);
    EXPECT_EQ(fields.exchange(1, 0, 0).uptake, 5);

    EXPECT_THROW(secretion_binding<HostBuffer>::bind({{1}, 2}, rates, rows, 2), std::invalid_argument);
    const auto secretion = secretion_binding<HostBuffer>::bind({{0, 1}, 2}, rates, rows, 2);
    EXPECT_EQ(rows.columns.size(), 2u);
    secretion.seed(0, 0, fields);
    EXPECT_EQ(secretion.rate(0, 0, 0, true, fields), 1);
    EXPECT_EQ(secretion.rate(0, 0, 0, false, fields), 0);
    secretion.set_secretion(0, 1, 17);
    secretion.inherit(0, 1);
    secretion.stop(0);
    EXPECT_EQ(secretion.rate(0, 0, 1, false, fields), 0);
    EXPECT_EQ(secretion.rate(1, 0, 1, true, fields), 17);
    secretion.change_type(1, 1, fields);
    EXPECT_EQ(secretion.rate(1, 1, 1, true, fields), 4);
    secretion_snapshot selected;
    secretion.capture(selected, 1, rates, [](const real* data, std::span<real> out) { out[0] = data[1]; });
    EXPECT_TRUE(selected.columns[0].empty());
    EXPECT_EQ(selected.columns[1], std::vector<real>{4});
    const auto death = rates_binding::bind({{true, false}, false}, rows, 2);
    death.set_death(1, 0, 9);
    ExchangeArchive archive;
    secretion.checkpoint(archive, 2, rates, 2);
    death.checkpoint([&](auto* data) { archive.column(data, 2); });
    ASSERT_EQ(archive.positions.size(), 8 + resident_death_models);
    for (unsigned int s = 0; s < 8; ++s)
        EXPECT_EQ(archive.positions[s], secretion.column(s));
    ASSERT_NE(archive.positions[8], nullptr);
    EXPECT_EQ(archive.positions[8][1], 9);
    EXPECT_EQ(archive.positions[9], nullptr);
    ExchangeArchive wide;
    resident_secretion_rates{}.checkpoint(wide, 2, rates, 12);
    EXPECT_EQ(wide.positions.size(), 12u);
}

TEST(PopulationRows, MembraneAndInternalizedAmountsRoundTripIndependently)
{
    Directory dir;
    const auto path = dir.path / "exchange";
    for (auto mode : {Archive::Mode::write, Archive::Mode::read})
    {
        PopulationRows rows;
        intracellular_storage<HostBuffer> storage;
        const std::vector<resident_membrane> layout{{.initial = 8, .release = .25, .transfer = .5}};
        const auto pools = intracellular_binding<HostBuffer>::bind({layout, {}, 1, 1}, storage, rows, 3);
        const auto stock = internalized_binding::bind(1, rows, 3);
        if (mode == Archive::Mode::write)
        {
            pools.seed(0, 0, 1000);
            stock.seed(0);
            stock.add(0, 0, 20);
            pools.divide(0, 2);
            stock.divide(0, 2);
            pools.relocate(2, 1);
            stock.relocate(2, 1);
        }
        HostStream stream{{path, mode}};
        stock.checkpoint(stream, 2);
        pools.checkpoint(stream, 2);
        stream.archive.finish();
        EXPECT_EQ(stream.elements, 4u);
        EXPECT_EQ(stock.read(1, 0), 10);
        EXPECT_NEAR(pools.concentration(1, 0, 500), 8, 1e-5);
        stock.ingest(0, 1);
        pools.absorb(0, 1, 0);
        EXPECT_EQ(stock.read(0, 0), 20);
        EXPECT_EQ(stock.read(1, 0), 0);
        EXPECT_NEAR(pools.release(0, 0, 0), 1.5, 1e-5);
        EXPECT_EQ(pools.release(0, 0, 0), 0);
        EXPECT_EQ(pools.available(1, 0), 0);
    }
}

TEST(PopulationRows, ProjectedAtpValidityAndDisabledReadouts)
{
    PopulationRows rows;
    atp_rates_storage<HostBuffer> storage;
    const std::vector<resident_atp> parameters{{0, 1, 4, .5, .5, .25, 2}, {}};
    const auto atp = atp_rates_binding<HostBuffer>::bind({parameters, 2, 2}, storage, rows, 2);
    const real rates[]{8, 3};
    const metabolic_flux_row fluxes{rates};
    atp.seed(0);
    atp.update(0, {.type = 0, .death = -1, .active = true}, fluxes);
    atp.inherit(0, 1);
    EXPECT_FALSE(atp.isValid(1));
    atp_snapshot output;
    atp.capture(output, 2, [&](const auto& owner, std::span<real> out) {
        for (unsigned int slot = 0; slot < 2; ++slot)
            owner.materialize(slot, 0, fluxes, out.data() + slot * resident_atp_columns);
    });
    EXPECT_EQ(output.values, (std::vector<real>{20, 6, 26, 4, 2, 2, 0, 0, 0, 0, 0, 0}));
    atp.restore(0, output.values.data() + resident_atp_columns);
    atp.restore(1, output.values.data());
    EXPECT_FALSE(atp.isValid(0));
    EXPECT_EQ(atp.read(1, 2, 0, fluxes), 26);
    EXPECT_EQ(atp.read(1, 2, 1, fluxes), 0);
    atp.relocate(1, 0);
    atp.change_type(1);
    EXPECT_TRUE(atp.isValid(0));
    EXPECT_FALSE(atp.isValid(1));
    resident_atp_fluxes{}.capture(output, 2, [](auto, auto) { FAIL(); });
    EXPECT_FALSE(output.enabled);
    EXPECT_TRUE(output.values.empty());
}

TEST(PopulationRows, SeedingConservationAndReuse)
{
    PopulationRows storage;
    auto data = storage.bind_custom();
    const std::array<real, 4> input{16, 5, 20, 6};
    EXPECT_THROW(data.initialize(input, 1, std::memcpy), std::invalid_argument);
    const auto source = data.initialize(input, 2, std::memcpy);
    data.seed(0, 0, source);
    data.seed(1, 1, source);
    data.divide(0, 2);
    data.change_type(2, 1);
    resident_custom_data_snapshot snapshot;
    data.capture(snapshot, 3, std::memcpy);
    EXPECT_EQ(snapshot.values, (std::vector<real>{8, 5, 20, 6, 8, 8}));
    data.ingest(1, 2);
    data.relocate(1, 2);
    EXPECT_EQ(data.read(0, 0) + data.read(2, 0), 36);
    EXPECT_EQ(data.read(2, 1), 6);
    data.seed(1, 0, data.initialize({}, 1, std::memcpy));
    data.apply_rule(1, 1, 7);
    data.seed(0, 1, custom_seed::defaults);
    data.capture(snapshot, 3, std::memcpy);
    EXPECT_EQ(snapshot.values, (std::vector<real>{100, 8, 12, 7, 28, 6}));
}

TEST(PopulationRows, ImportedRatesWithoutInstructions)
{
    PopulationRows storage;
    resident_rule_program program;
    program.rate_width = 1;
    const rule_target target{resident_behavior::attack, 0};
    program.rates = {{0, 1}, {{target.key(), 0}}};
    auto view = rule_program_binding<HostBuffer>::bind(program, storage.instructions);
    ASSERT_TRUE(view.enabled());
    auto state = storage.bind_rules();
    state.seed(0);
    state.overlay(std::array<real, 1>{17}, 1, std::memcpy);
    EXPECT_EQ(view.rates.resolve(0, target, state.rates_at(0), real(3)), 17);
    state.observe(0).add(0, false, false);
    state.inherit(0, 1);
    EXPECT_EQ(state.contact(1, 0), 0);
    EXPECT_EQ(state.contact(1, 1), 0);
    state.relocate(0, 2);
    state.change_type(0);
    snapshot_rule_rates snapshot;
    state.capture(snapshot, 3, storage.rules.snapshot_layout(), std::memcpy);
    EXPECT_EQ(snapshot.resolve(0, 0, target, 3), 3);
    EXPECT_EQ(snapshot.resolve(1, 0, target, 3), 17);
    EXPECT_EQ(snapshot.resolve(2, 0, target, 3), 17);
    EXPECT_FALSE(state.pair_rates(view).enabled());
    view.changes_pair_strengths = true;
    EXPECT_EQ(state.pair_rates(view).resolve(2, 0, target, real(3)), snapshot.rows().resolve(2, 0, target, real(3)));
    EXPECT_EQ(state.contact(2, 0), 1);
    EXPECT_EQ(state.contact(2, 1), 1);
}

std::string archive_bytes(const fs::path& file)
{
    std::ifstream input(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
}

TEST(PopulationRows, RestartAfterCompactionDoesNotReplayEvents)
{
    Directory dir;
    const auto file = dir.path / "rows";
    constexpr gpu_cell_id founder = (1ULL << 54) + 3;
    const auto legacy = dir.path / "baseline";
    // Independent Wave 1 payloads, omitting the unrelated segments between custom and ancestry.
    {
        HostStream stream{{legacy, Archive::Mode::write}};
        real rates[]{0, 19}, values[]{100, 8, 0, 0};
        unsigned int contacts[]{1, 1, 0, 0};
        lineage_entry ancestry[]{{founder, founder, 1}, {founder, gpu_no_cell, 1}};
        stream.column(rates, 2);
        stream.column(contacts, 4);
        stream.column(values, 4);
        stream.column(ancestry, 2);
        stream.archive.finish();
    }
    for (auto mode : {Archive::Mode::write, Archive::Mode::read})
    {
        PopulationRows storage;
        auto data = storage.bind_custom();
        auto rules = storage.bind_rules();
        auto lineage = storage.bind_lineage();
        if (mode == Archive::Mode::write)
        {
            lineage.seed(1, founder);
            lineage.divide(1, 2, founder, founder + 1);
            lineage.relocate(2, 0);
            auto events = storage.events.drain();
            ASSERT_EQ(events.size(), 1u);
            EXPECT_EQ(events.front().kind, lineage_event_kind::division);
            EXPECT_EQ(events.front().cell, founder);
            EXPECT_EQ(events.front().daughter, founder + 1);
            data.seed(0, 1, custom_seed::defaults);
            rules.apply(1, 0, 19);
            rules.observe(0).add(0, false, false);
        }
        HostStream stream{{mode == Archive::Mode::write ? file : legacy, mode}};
        rules.checkpoint(stream, 2);
        data.checkpoint(stream, 2);
        lineage.checkpoint(stream, 2);
        stream.archive.finish();
        EXPECT_EQ(archive_bytes(file), archive_bytes(legacy));
        EXPECT_EQ(stream.elements, 12u);
        EXPECT_EQ(data.read(0, 0), 100);
        EXPECT_EQ(rules.rates_at(1)[0], 19);
        EXPECT_EQ(rules.contact(0, 0), 1);
        EXPECT_TRUE(storage.events.drain().empty());
        EXPECT_EQ(lineage.generation(1), 1u);
        lineage.divide(0, 2, founder + 1, founder + 2);
        resident_lineage_snapshot snapshot;
        lineage.capture(snapshot, 3, std::memcpy);
        EXPECT_EQ(snapshot.ancestry.at(2).founder, founder);
        EXPECT_EQ(snapshot.ancestry.at(2).parent, founder + 1);
        EXPECT_EQ(snapshot.ancestry.at(2).generation, 2u);
        EXPECT_EQ(storage.events.drain().size(), 1u);
    }
}

TEST(PopulationRows, DisabledOwnersAndQueueLimits)
{
    PopulationRows storage;
    resident_rule_program program;
    EXPECT_FALSE(rule_state_binding<HostBuffer>::bind({program, false}, storage.rules, storage, 3).enabled());
    EXPECT_FALSE(custom_data_binding<HostBuffer>::bind({}, storage.custom, storage, 3).enabled());
    EXPECT_FALSE(lineage_binding<HostBuffer>::bind({}, storage.events, storage, 3).enabled());
    EXPECT_THROW(custom_data_binding<HostBuffer>::bind({{1, 2, 3}, {0, 1}}, storage.custom, storage, 3),
                 std::invalid_argument);
    program.contacts.width = 1;
    EXPECT_THROW(rule_state_binding<HostBuffer>::bind({program, false}, storage.rules, storage, 3),
                 std::invalid_argument);
    EXPECT_TRUE(storage.columns.empty());
    EXPECT_TRUE(storage.events.drain().empty());
    auto lineage = storage.bind_lineage();
    lineage.record_loss(12);
    lineage.record_fate(14, lineage_event_kind::death_onset, 2);
    lineage.record_loss(9);
    const auto events = storage.events.drain();
    ASSERT_EQ(events.size(), 3u);
    EXPECT_EQ(events[0].cell, 9u);
    EXPECT_EQ(events[2].daughter, 2u);
    for (int i = 0; i < 16; ++i) lineage.record_loss(i);
    EXPECT_THROW(storage.events.drain(), std::runtime_error);
}

template<class Owner> struct Lifecycle;

template<> struct Lifecycle<resident_chromatin>
{
    static void exercise();
    using Value = chromatin_state;
    static constexpr unsigned width = 3;
    static constexpr std::uint32_t format = 0x43485201;
    using Binding = chromatin_binding<HostBuffer>;
    Binding::storage_type storage;
    chromatin_program program{{{0, .25, .5}, {1, .5, .25}, {2, .125, .25}, {0, .125, .125}},
                              {"shared", "old", "new"}};
    const chemical_profile profiles[3]{{.locus_first = 0, .locus_end = 2}, {.locus_first = 2, .locus_end = 4}, {}};
    std::vector<Value> rows;

    template<class T> T* allocate(cell_slot slots, bool, unsigned columns)
    {
        rows.resize(slots * columns);
        return rows.data();
    }

    resident_chromatin bind_incompatible()
    {
        program.names.push_back("extra");
        program.loci.push_back({width});
        return Binding::bind(program, storage, *this, 3);
    }

    void mutate(resident_chromatin& state)
    {
        state.row(2)[0] = {.375, .25, .75};
        state.row(2)[1] = {.125, .5, .625};
        state.row(0)[2] = {.5, .25, .25};
    }

    static void expect(const resident_chromatin& state, cell_slot slot, std::array<Value, width> expected)
    {
        for (unsigned i = 0; i < width; ++i)
        {
            EXPECT_EQ(state.row(slot)[i].reversible, expected[i].reversible);
            EXPECT_EQ(state.row(slot)[i].persistent, expected[i].persistent);
            EXPECT_EQ(state.row(slot)[i].covered, expected[i].covered);
        }
    }

    void before_save(resident_chromatin& state)
    {
        state.row(0)[0].covered = .875;
    }

    const std::array<Value, width> restored{{{.375, .25, .875}, {.125, .5}, {}}};
    const std::array<Value, width> seeded{{{.25, .5}, {.5, .25}, {}}};
    const std::array<Value, width> moved{{{.375, .25, .75}, {.125, .5, .625}, {}}};
    const std::array<Value, width> inherited{{{.375, .25}, {.125, .5}, {}}};
    const std::array<Value, width> changed{{{.375, .25}, {}, {.125, .25}}};
};

TEST(StateOwners, InitialAndBoundChromatinUseTheSameNamedColumns)
{
    Lifecycle<resident_chromatin> fixture;
    std::vector<chromatin_state> captured;
    const resident_chromatin initial{fixture.program, captured, 2};
    ASSERT_EQ(captured.size(), 2 * fixture.width);
    auto live = decltype(fixture)::Binding::bind(fixture.program, fixture.storage, fixture, 2);
    EXPECT_EQ(fixture.storage.names, fixture.program.names);
    EXPECT_EQ(live.parameters(), fixture.storage.loci.rows.data());
    for (cell_slot i = 0; i < 2; ++i)
    {
        initial.seed(i, fixture.profiles[i]);
        live.seed(i, fixture.profiles[i]);
    }
    fixture.expect(initial, 0, fixture.seeded);
    fixture.expect(initial, 1, {{{.125, .125}, {}, {.125, .25}}});
    ASSERT_EQ(captured.size(), fixture.rows.size());
    EXPECT_EQ(std::memcmp(captured.data(), fixture.rows.data(), captured.size() * sizeof(captured[0])), 0);
}

TEST(StateOwners, DisabledAndPartialChromatinSkipAllocation)
{
    Lifecycle<resident_chromatin> fixture;
    using Binding = decltype(fixture)::Binding;
    static_assert(!ParameterBinding<Binding>);
    const auto disabled = Binding::bind({}, fixture.storage, fixture, 3);
    EXPECT_FALSE(disabled.enabled());
    EXPECT_EQ(disabled.row(0), nullptr);
    EXPECT_EQ(disabled.parameters(), nullptr);
    disabled.seed(0, {});
    disabled.change_type(0, nullptr, 0, 1);
    disabled.divide(0, 1);
    disabled.relocate(1, 0);

    fixture.program.names.clear();
    EXPECT_THROW((void)Binding::bind(fixture.program, fixture.storage, fixture, 3), std::logic_error);
    EXPECT_TRUE(fixture.storage.loci.rows.empty());
    EXPECT_TRUE(fixture.rows.empty());
}

void Lifecycle<resident_chromatin>::exercise()
{
    Lifecycle fixture;
    auto state = Binding::bind(fixture.program, fixture.storage, fixture, 3);
    ASSERT_TRUE(state.enabled());
    ASSERT_EQ(fixture.rows.size(), 3 * fixture.width);
    state.seed(2, fixture.profiles[0]);
    fixture.expect(state, 2, fixture.seeded);
    fixture.mutate(state);
    state.relocate(2, 0);
    state.seed(2, fixture.profiles[0]);
    fixture.expect(state, 2, fixture.seeded);
    fixture.expect(state, 0, fixture.moved);
    state.seed(1, fixture.profiles[1]);
    state.divide(0, 1);
    fixture.expect(state, 0, fixture.inherited);
    fixture.expect(state, 1, fixture.inherited);
    state.change_type(1, fixture.profiles, 0, 1);
    fixture.expect(state, 1, fixture.changed);
    state.row(0)[0].covered = .75;
    state.retain_genome(0);
    fixture.expect(state, 0, fixture.inherited);
    fixture.before_save(state);
    const Directory dir;
    const auto path = dir.path / "owner";
    for (auto mode : {Archive::Mode::write, Archive::Mode::read})
    {
        if (mode == Archive::Mode::read) std::ranges::fill(fixture.rows, Value{});
        HostStream stream{{path, mode}};
        state.check_format(stream.archive);
        state.checkpoint(stream, 2);
        EXPECT_EQ(stream.elements, 2 * fixture.width);
        stream.archive.finish();
    }
    fixture.expect(state, 0, fixture.restored);
    fixture.expect(state, 1, fixture.changed);
    fixture.expect(state, 2, {});
    std::vector<Value> captured;
    state.capture(captured, 2, [](void* dst, const void* src, std::size_t n) { std::memcpy(dst, src, n); });
    ASSERT_EQ(captured.size(), 2 * fixture.width);
    EXPECT_EQ(std::memcmp(captured.data(), fixture.rows.data(), captured.size() * sizeof(captured[0])), 0);
    {
        Archive header{path, Archive::Mode::read};
        header.expect<std::uint32_t>(fixture.format, "owner format");
        header.expect<std::uint32_t>(fixture.width, "owner width");
    }
    const auto invalid = dir.path / "invalid";
    {
        Archive writer{invalid, Archive::Mode::write};
        writer.expect<std::uint32_t>(fixture.format + 1, "incompatible owner format");
        writer.finish();
    }
    Archive wrong_format{invalid, Archive::Mode::read};
    EXPECT_THROW(state.check_format(wrong_format), std::runtime_error);
    Archive reader{path, Archive::Mode::read};
    auto incompatible = fixture.bind_incompatible();
    EXPECT_THROW(incompatible.check_format(reader), std::runtime_error);
}

template<> struct Lifecycle<resident_protein_synthesis>
{
    using Binding = protein_synthesis_binding;
    std::vector<protein_growth_state> growth;
    std::vector<maintenance_history> memory;
    int allocations{};

    template<class T> T* allocate(cell_slot slots)
    {
        ++allocations;
        if constexpr (std::same_as<T, protein_growth_state>)
        {
            growth.resize(slots);
            return growth.data();
        }
        else
        {
            memory.resize(slots);
            return memory.data();
        }
    }

    static void exercise()
    {
        for (unsigned mask = 0; mask < 4; ++mask)
        {
            Lifecycle fixture;
            chemical_profile profiles[2]{};
            if (mask & 1) profiles[0].synthesis.solid_yield = 2;
            if (mask & 2) profiles[1].synthesis.memory_min = 1;
            const auto required = protein_synthesis_requirements::resolve(profiles);
            const auto state = Binding::bind(required, fixture, 3);
            EXPECT_EQ(fixture.allocations, int(bool(mask & 1)) + int(bool(mask & 2)));
            EXPECT_EQ(state.enabled(), mask != 0);
            resident_protein_synthesis_snapshot captured, initial;
            initial.resize(required, 3);
            const auto capture = [&] {
                state.capture(captured, 3, [](void* dst, const void* src, std::size_t n) { std::memcpy(dst, src, n); });
            };
            for (cell_slot slot = 0; slot < 3; ++slot) state.seed(slot);
            capture();
            EXPECT_EQ(captured.pending_solid, initial.pending_solid);
            EXPECT_EQ(captured.maintenance_history, initial.maintenance_history);
            EXPECT_EQ(captured.tracks.growth, bool(mask & 1));
            EXPECT_EQ(captured.tracks.maintenance, bool(mask & 2));
            const atp_budget budget{.paid = 1, .unmet = 3};
            ASSERT_TRUE(state.advance(2, profiles[0].synthesis, 4, budget, 1));
            EXPECT_EQ(state.shortfall(2), 0);
            ASSERT_TRUE(state.advance(2, profiles[1].synthesis, 4, budget, std::log(real(2))));
            ASSERT_TRUE(state.advance(2, {}, 4, {}, 1));
            capture();
            if (mask & 1) EXPECT_EQ(captured.pending_solid.at(2), 8);
            if (mask & 2) EXPECT_EQ(state.shortfall(2), .375);
            state.divide(2, 1);
            state.relocate(2, 0);
            state.seed(2);
            capture();
            if (mask & 1) EXPECT_EQ(captured.pending_solid, (std::vector<real>{4, 4, 0}));
            if (mask & 2) EXPECT_EQ(captured.maintenance_history, (std::vector<real>{.375, .375, 0}));

            const Directory dir;
            const auto path = dir.path / "protein";
            const auto legacy = dir.path / "baseline";
            {
                HostStream writer{{path, Archive::Mode::write}};
                state.check_format(writer.archive);
                state.checkpoint(writer, 2);
                writer.archive.finish();
            }
            // Independent de1a49a segment, including absence of the disabled header.
            {
                HostStream writer{{legacy, Archive::Mode::write}};
                if (mask)
                {
                    writer.archive.expect<std::uint32_t>(0x50524f31, "format");
                    writer.archive.expect<std::uint32_t>(mask, "columns");
                }
                real solid[]{4, 4}, history[]{.375, .375};
                if (mask & 1) writer.column(solid, 2);
                if (mask & 2) writer.column(history, 2);
                writer.archive.finish();
            }
            EXPECT_EQ(archive_bytes(path), archive_bytes(legacy));
            state.seed(0);
            state.seed(1);
            HostStream reader{{legacy, Archive::Mode::read}};
            state.check_format(reader.archive);
            state.checkpoint(reader, 2);
            reader.archive.finish();
            capture();
            if (mask & 1) EXPECT_EQ(captured.pending_solid, (std::vector<real>{4, 4, 0}));
            if (mask & 2) EXPECT_EQ(captured.maintenance_history, (std::vector<real>{.375, .375, 0}));
            if (mask)
            {
                Lifecycle other;
                auto incompatible = Binding::bind({mask != 1, mask == 1}, other, 3);
                Archive wrong{path, Archive::Mode::read};
                EXPECT_THROW(incompatible.check_format(wrong), std::runtime_error);
            }
            real nuclear = 1, cytoplasm = 2;
            EXPECT_TRUE(state.apply(0, nuclear, cytoplasm, .25));
            EXPECT_FALSE(state.has_pending(0));
            EXPECT_TRUE(state.apply(0, nuclear, cytoplasm, .25));
            EXPECT_EQ(nuclear, mask & 1 ? 2 : 1);
            EXPECT_EQ(cytoplasm, mask & 1 ? 5 : 2);
        }
    }
};

struct WrongColumns : protein_synthesis_binding
{
    static view_type bind(requirements_type, Lifecycle<resident_protein_synthesis>&, cell_slot);
};
static_assert(!ColumnBinding<WrongColumns, Lifecycle<resident_protein_synthesis>, cell_slot>);
struct MissingRetention : resident_protein_synthesis { static constexpr bool retains_genome = true; };
static_assert(!PersistentChemistryState<MissingRetention>);

TEST(StateOwners, BindingInheritanceCompactionCaptureAndRestart)
{
    chemistry_owners::each([]<class Owner> {
        using Fixture = Lifecycle<Owner>;
        using Binding = typename Fixture::Binding;
        static_assert(PersistentBinding<Binding, Fixture, cell_slot> || ColumnBinding<Binding, Fixture, cell_slot>);
        static_assert(std::same_as<typename Binding::view_type, Owner>);
        Fixture::exercise();
    });
}
}
