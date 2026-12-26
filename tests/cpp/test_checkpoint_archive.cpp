#include "simulation/mechanics/storage/plate.h"
#include "simulation/population/storage/exchange.h"
#include "simulation/population/storage/metabolism.h"
#include "simulation/population/setup_data.h"
#include "population_rows.h"
#include "simulation/intracellular/storage/protein_synthesis.h"
#include "simulation/intracellular/storage/chromatin.h"
#include "simulation/intracellular/storage/chemistry.h"
#include "simulation/intracellular/storage/replication_forks.h"
#include "simulation/intracellular/storage/workspace.h"
#include "io/checkpoint/archive.h"
#include "io/checkpoint/columns.h"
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

TEST(CheckpointArchive, ProtectsDanglingLinksAndRejectsClosedLookahead)
{
    const Directory dir;
    const auto link = dir.path / "link";
    fs::create_symlink("missing", link);
    EXPECT_THROW(save(link, 1), std::runtime_error);
    EXPECT_TRUE(fs::is_symlink(link));
    const auto target = dir.path / "state";
    Archive(target, Archive::Mode::write).finish();
    Archive reader(target, Archive::Mode::read);
    reader.finish();
    EXPECT_THROW((void)reader.next_is(1), std::logic_error);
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
    const Directory dir;
    const auto target = dir.path / "state";
    Archive writer(target, Archive::Mode::write);
    first.transfer(writer);
    writer.finish();
    Archive reader(target, Archive::Mode::read);
    try
    {
        changed.transfer(reader);
        FAIL() << "Accepted different packed bytes";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("identical FlatBuffer bytes"), std::string::npos);
        EXPECT_NE(std::string(error.what()).find("original package versions"), std::string::npos);
    }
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

    void replication_error(replication_roundoff* rows, cell_slot count)
    {
        resident_replication::replication_error(archive, *this, rows, count, std::memset);
    }

    void removals(double* totals, unsigned width)
    {
        resident_removal_ledger::transfer(archive, *this, totals, width, std::memcpy);
    }

    template<class T> void tagged_column(std::uint32_t tag, const char* label, T* data, cell_slot rows)
    {
        archive.expect(tag, label);
        column(data, rows);
    }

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
static_assert(std::same_as<decltype(std::declval<const resident_mitosis&>().at(0)), const mitotic_progression&>);
static_assert(std::same_as<decltype(std::declval<const resident_pools&>().row(0)), const real*>);
static_assert(std::same_as<decltype(std::declval<const resident_pools&>().internal(0, 0)), const real&>);
static_assert(std::same_as<decltype(std::declval<const resident_fluxes&>().flux(0, 0)), const chemical_flux&>);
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
    fields.capture(output, profiles.layout());
    EXPECT_EQ(output.exchange(fields.profile(0), 2)[0].uptake, 5);
    EXPECT_EQ(output.exchange(fields.profile(1), 2), nullptr);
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
    death.checkpoint(archive, 2);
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

TEST(StateOwners, DisabledChemistryAndBoundedWorkspace)
{
    PopulationRows rows;
    pools_storage pools;
    fluxes_storage fluxes;
    production_variation_storage variation;
    lesions_storage<HostBuffer> lesions;
    removal_ledger_storage<HostBuffer> removals;
    EXPECT_FALSE(pools_binding::bind({{}}, pools, rows, 3).enabled());
    EXPECT_FALSE(fluxes_binding::bind({{}}, fluxes, rows, 3).enabled());
    EXPECT_FALSE(production_variation_binding::bind({{}}, variation, rows, 3).enabled());
    EXPECT_FALSE(lesions_binding<HostBuffer>::bind({{}, {}, {}}, lesions, rows, 3).enabled());
    EXPECT_THROW(lesions_binding<HostBuffer>::bind({{}, {}, {"orphan"}}, lesions, rows, 3), std::logic_error);
    EXPECT_FALSE(removal_ledger_binding<HostBuffer>::bind({}, removals).enabled());
    EXPECT_TRUE(removals.totals.rows.empty());
    EXPECT_FALSE(membrane_contacts_binding::bind(false, rows, 3).enabled());
    EXPECT_FALSE(replication_binding::bind({false, false}, rows, 3).enabled());
    EXPECT_FALSE(mitosis_binding::bind(false, rows, 3).enabled());
    EXPECT_FALSE(dna_damage_binding::bind(false, rows, 3).enabled());
    EXPECT_FALSE(checkpoints_binding::bind(false, rows, 3).enabled());
    EXPECT_FALSE(apoptosis_binding::bind(false, rows, 3).enabled());
    EXPECT_TRUE(rows.columns.empty());

    chemistry_workspace_storage<HostBuffer> scratch;
    constexpr auto local = primitives::chemical_workspace::local_values;
    scratch.reserve(local, 10, 0);
    EXPECT_EQ(scratch.bytes(), 0u);
    EXPECT_THROW(scratch.reserve(local + 1, 10, 0), std::length_error);
    scratch.reserve(local + 1, 10, 32 * (local + 1) * sizeof(real));
    EXPECT_EQ(scratch.batch(10), 2u);
    scratch.reset();
    EXPECT_EQ(scratch.batch(10), 10u);
}

TEST(StateOwners, LegacyAndCurrentChemistryArchiveSegments)
{
    const Directory dir;
    PopulationRows columns;
    auto dna = replication_binding::bind({true, true}, columns, 1);
    removal_ledger_storage<HostBuffer> storage;
    auto ledger = removal_ledger_binding<HostBuffer>::bind({1, 1}, storage);
    const auto path = dir.path / "chemistry";
    {
        HostStream writer{{path, Archive::Mode::write}};
        // Older archives contain no roundoff segment and use native-precision totals.
        real previous[] = {4, 8};
        writer.column(previous, 2);
        writer.archive.finish();
    }
    dna.error(0)->analog.error = .5;
    {
        HostStream reader{{path, Archive::Mode::read}};
        dna.checkpoint_error(reader, 1);
        ledger.checkpoint(reader);
        reader.archive.finish();
    }
    EXPECT_EQ(dna.error(0)->analog.error, 0);
    EXPECT_EQ(storage.totals.rows, (std::vector<double>{4, 8}));
    storage.totals.rows[0] += 0x1p-40;
    {
        HostStream writer{{path, Archive::Mode::write}};
        ledger.checkpoint(writer);
        writer.archive.finish();
    }
    storage.totals.zero_bytes();
    {
        HostStream reader{{path, Archive::Mode::read}};
        ledger.checkpoint(reader);
        reader.archive.finish();
    }
    resident_removal_ledger_snapshot snapshot;
    ledger.capture(snapshot, std::memcpy);
    EXPECT_EQ(snapshot.values, (std::vector<double>{4 + 0x1p-40, 8}));
}

struct PlateColumns
{
    std::array<plate_attachment, 3> poses{};
    std::array<live_extrusion, 3> strokes{};
    std::array<cell_footprint, 3> disks{};

    template<class T> T* allocate(cell_slot count)
    {
        EXPECT_EQ(count, 3u);
        if constexpr (std::same_as<T, plate_attachment>) return poses.data();
        if constexpr (std::same_as<T, live_extrusion>) return strokes.data();
        if constexpr (std::same_as<T, cell_footprint>) return disks.data();
    }
};

TEST(PlateOwners, PlacementMeasurementsDivisionAndRestart)
{
    static_assert(ColumnBinding<plate_binding, PlateColumns, cell_slot>);
    static_assert(ColumnBinding<extrusion_binding, PlateColumns, cell_slot>);
    static_assert(ColumnBinding<footprints_binding, PlateColumns, cell_slot>);
    PlateColumns columns;
    plate_parameters p{0, 4, 1000, 0, true, true, false, true};
    p.vertical = true;
    p.extrusion = {1000, 1, 2, 6, 3};
    p.spreading = {.initial_area = 32, .target_area = 64, .relaxation_min = 1,
                   .minimum_height = 1, .maximum_height = 16, .traction_min = 1,
                   .initial_traction = initial_traction_mode::equilibrium, .traction_pN_per_um2 = 2};
    const auto needs = plate_requirements::resolve(std::span(&p, 1));
    const auto plate = plate_binding::bind(needs, columns, 3);
    const auto extrusion = extrusion_binding::bind(needs, columns, 3);
    const auto disks = footprints_binding::bind(needs, columns, 3);
    struct Environment { const plate_parameters* types; coating_disk coating; };
    const Environment env{&p, {0, 0, 10, .25}};
    struct Cell { unsigned type; struct { real total_volume, radius; } volume; int death; };
    Cell cell{0, 256, 4, -1};
    position_frame frame{};
    std::array<coordinate, 3> position{};
    for (cell_slot i = 0; i < 3; ++i)
    {
        plate.seed(i, &p, 0);
        extrusion.seed(i);
        // The generated position becomes available only after base seeding.
        position[0] = coordinate(20 * i);
        disks.place(i, cell, plate, env, frame, position.data());
    }
    EXPECT_EQ(disks.traction(0), 64);
    EXPECT_EQ(disks.traction(1), 16);
    plate.measure(1, 2, 0);
    disks.measure(1, cell, plate, env, frame, position.data(), 48, -1);
    EXPECT_EQ(disks.area(1), 48);
    EXPECT_EQ(disks.traction(1), 0);
    plate.measure(1, 0, 1);
    disks.measure(1, cell, plate, env, frame, position.data(), 48, -1);
    EXPECT_EQ(disks.traction(1), 24);
    disks.measure(1, cell, plate, env, frame, position.data(), 48, 14);
    EXPECT_EQ(disks.traction(1), 14);

    cell.volume.total_volume /= 2;
    plate.divide(1, 2, &p, 0);
    extrusion.inherit(1, 2);
    disks.divide(1, 2, cell, &p, plate.attached(1));
    EXPECT_EQ(disks.area(2), 24);
    EXPECT_EQ(disks.traction(1) + disks.traction(2), 14);
    const real pressure[] = {0, 0, 1};
    ASSERT_GE(plate.advance(2, p, extrusion, pressure, 1, 17, 1, 1), 0);
    ASSERT_FALSE(plate.attached(2));
    disks.adjust(2, cell, &p, plate.attached(2));
    plate.relocate(2, 0);
    extrusion.relocate(2, 0);
    disks.relocate(2, 0);

    Directory directory;
    const auto file = directory.path / "plate";
    for (const auto mode : {Archive::Mode::write, Archive::Mode::read})
    {
        if (mode == Archive::Mode::read) columns = {};
        HostStream stream{{file, mode}};
        plate.checkpoint(stream, 2);
        extrusion.checkpoint(stream, 2);
        disks.checkpoint(stream, 2);
        EXPECT_EQ(stream.elements, 6u);
        stream.archive.finish();
    }
    // Read independently of the owners so a symmetric tag or order change fails.
    {
        HostStream legacy{{file, Archive::Mode::read}};
        PlateColumns saved;
        legacy.tagged_column(0x504c5401u, "plate", saved.poses.data(), 2);
        legacy.tagged_column(0x45585401u, "extrusion", saved.strokes.data(), 2);
        legacy.tagged_column(0x41524501u, "footprints", saved.disks.data(), 2);
        legacy.archive.finish();
        EXPECT_FALSE(saved.poses[0].attached);
        EXPECT_GT(saved.strokes[0].remaining_um, 0);
        EXPECT_EQ(saved.disks[1].traction, 7);
    }
    attachment_snapshot attachment;
    extrusion_snapshot strokes;
    footprint_snapshot footprints;
    plate.capture(attachment, 2, std::memcpy);
    extrusion.capture(strokes, 2, std::memcpy);
    disks.capture(footprints, 2, env.coating, std::memcpy);
    EXPECT_TRUE(attachment.vertical);
    EXPECT_FALSE(attachment.rows[0].attached);
    EXPECT_TRUE(attachment.rows[1].attached);
    EXPECT_GT(strokes.rows[0].remaining_um, 0);
    EXPECT_NEAR(attachment.rows[0].gap_um + strokes.rows[0].remaining_um, 6, 1e-6);
    EXPECT_EQ(strokes.rows[1].remaining_um, 0);
    EXPECT_EQ(footprints.rows[0].area, 24);
    EXPECT_EQ(footprints.rows[0].traction, 0);
    EXPECT_EQ(footprints.rows[1].traction, 7);
    EXPECT_EQ(footprints.coating.radius_um, 10);
    plate.on_death(1, &p, 0);
    EXPECT_FALSE(plate.attached(1));
    plate_parameters inactive{};
    extrusion.change_type(0, &inactive, 0);
    extrusion.capture(strokes, 2, std::memcpy);
    EXPECT_EQ(strokes.rows[0].remaining_um, 0);

    const auto disabled = plate_requirements::resolve({});
    EXPECT_FALSE(plate_binding::bind(disabled, columns, 3).enabled());
    EXPECT_FALSE(extrusion_binding::bind(disabled, columns, 3).enabled());
    EXPECT_FALSE(footprints_binding::bind(disabled, columns, 3).enabled());
}

template<class Owner> struct Lifecycle;

template<> struct Lifecycle<resident_reaction_tables>
{
    using Binding = reaction_tables_binding<HostBuffer>;

    static void exercise()
    {
        Binding::storage_type storage;
        chemistry_program program;
        EXPECT_FALSE(Binding::bind(program, storage).enabled());
        program.profiles.resize(1);
        program.profiles[0].species_count = 1;
        program.species = {{0, false, 12}};
        auto tables = Binding::bind(program, storage);
        EXPECT_EQ(tables.type_profiles(), storage.profiles.data());
        EXPECT_EQ(tables.species_at(0).initial, 12);
        EXPECT_EQ(tables.reactions, nullptr);
        EXPECT_EQ(tables.regulators, nullptr);
    }
};

template<> struct Lifecycle<resident_removal_ledger>
{
    using Binding = removal_ledger_binding<HostBuffer>;

    static void exercise()
    {
        Binding::storage_type storage;
        const auto ledger = Binding::bind({1, 2, 3, true}, storage);
        EXPECT_EQ(ledger.columns(), 8u);
        resident_removal_ledger_snapshot snapshot;
        ledger.capture(snapshot, std::memcpy);
        EXPECT_EQ(snapshot.values, std::vector<double>(8));
    }
};

// Use the same column allocator as the population tests. Capture all three rows
// before saving, overwrite the live buffers, then compare the restored bytes.
struct ChemistryRows : PopulationRows
{
    template<class Owner> static void restart(Owner state)
    {
        ASSERT_TRUE(state.enabled());
        state.relocate(1, 2);
        const auto capture = [&] {
            typename Owner::snapshot_type result;
            state.capture(result, 3, [](void* dst, const void* src, std::size_t n) { std::memcpy(dst, src, n); });
            return result.values;
        };
        const auto expected = capture();
        ASSERT_FALSE(expected.empty());
        const auto width = expected.size() / 3;
        const Directory dir;
        for (auto mode : {Archive::Mode::write, Archive::Mode::read})
        {
            HostStream stream{{dir.path / "owner", mode}};
            if constexpr (requires { state.check_format(stream.archive); }) state.check_format(stream.archive);
            if constexpr (std::same_as<Owner, resident_replication>) state.checkpoint_error(stream, 3);
            state.checkpoint(stream, 3);
            stream.archive.finish();
            if (mode == Archive::Mode::write)
            {
                state.relocate(0, 1);
                state.relocate(0, 2);
                if constexpr (std::same_as<Owner, resident_replication>) state.stop(2);
            }
        }
        const auto actual = capture();
        ASSERT_EQ(actual.size(), expected.size());
        EXPECT_EQ(std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(expected[0])), 0);
        EXPECT_GT(width, 0u);
    }
};

template<> struct Lifecycle<resident_pools> : ChemistryRows
{
    using Binding = pools_binding;
    static void exercise()
    {
        Lifecycle columns;
        pools_storage storage;
        chemistry_program program;
        program.profiles.resize(1);
        program.profiles[0].species_count = 2;
        program.profiles[0].partitions = true;
        program.species = {{0, false, 12, {1, .25}}, {1, false, 14}};
        program.pool_names = {"X", "Y"};
        auto state = Binding::bind({program.pool_names}, storage, columns, 3);
        reaction_tables_storage<HostBuffer> tables;
        auto view = reaction_tables_binding<HostBuffer>::bind(program, tables);
        state.seed(0, {view, 0, 11, 23});
        state.divide(0, 1, {view, 0, 11, 24});
        EXPECT_EQ(state.internal(0, 0) + state.internal(1, 0), 12);
        EXPECT_EQ(std::min(state.internal(0, 0), state.internal(1, 0)), 3);
        EXPECT_EQ(state.internal(1, 1), 7);
        restart(state);
        EXPECT_EQ(state.internal(2, 0), state.internal(1, 0));
    }
};

template<> struct Lifecycle<resident_fluxes> : ChemistryRows
{
    using Binding = fluxes_binding;
    static void exercise()
    {
        Lifecycle columns;
        fluxes_storage storage;
        auto state = Binding::bind({{"x", "y"}}, storage, columns, 3);
        state.seed(0);
        ASSERT_TRUE(state.record_extent(0, 1, 12, .5));
        state.divide(0, 1);
        EXPECT_EQ(state.flux(0, 1).rate, 6);
        EXPECT_EQ(state.flux(1, 1).rate, 0);
        EXPECT_EQ(state.flux(0, 1).extent, 6);
        EXPECT_EQ(state.flux(1, 1).extent, 6);
        ASSERT_TRUE(state.record_extent(1, 0, 4, 2));
        restart(state);
        EXPECT_EQ(state.flux(2, 0).rate, 8);
        state.clear_rates(2);
        EXPECT_EQ(state.flux(2, 0).extent, 4);
        EXPECT_EQ(state.flux(2, 0).rate, 0);
    }
};

template<> struct Lifecycle<resident_production_variation> : ChemistryRows
{
    using Binding = production_variation_binding;
    static void exercise()
    {
        Lifecycle columns;
        production_variation_storage storage;
        auto state = Binding::bind({{{"protein"}}}, storage, columns, 3);
        chemical_profile profile{.reaction_count = 1};
        chemical_reaction reaction{};
        reaction.variation = {.capacity_key = 5, .log_sigma = .25, .rho = 1, .column = 0, .capacity = true};
        const resident_reaction_tables tables{.profiles = &profile, .reactions = &reaction};
        state.seed(0, {tables, 0, 19, 123});
        auto z = state.row(0)->capacity.z;
        EXPECT_EQ(z, variation_normal(19, 123, 0, 5));
        state.row(0)->requested_fmol = 6;
        state.divide(0, 1, {tables, 0, 19, 124});
        EXPECT_EQ(state.row(0)->activity.sister, 1u);
        EXPECT_EQ(state.row(1)->activity.sister, 0u);
        EXPECT_EQ(state.row(0)->requested_fmol, 0);
        restart(state);
        EXPECT_EQ(state.row(2)->activity.birth, 124u);
        EXPECT_EQ(state.row(2)->capacity.z, z);
    }
};

template<> struct Lifecycle<resident_lesions> : ChemistryRows
{
    using Binding = lesions_binding<HostBuffer>;
    static void exercise()
    {
        Lifecycle columns;
        Binding::storage_type storage;
        pools_storage amounts;
        auto pools = pools_binding::bind({{"free", "spent"}}, amounts, columns, 3);
        pools.internal(0, 0) = 6;
        pools.internal(1, 0) = 2;
        lesion_parameters lesion{.kinetics = {.initial = 16, .daughter_fraction = .25}, .route_end = 1};
        repair_parameters route{.column = 3, .energy = 0, .spent = 1, .free_low = 4, .spent_low = 5, .cost = 1};
        auto state = Binding::bind({{lesion}, {route}, {"L", "formed", "repaired", "route", "free", "spent"}},
                                   storage, columns, 3);
        chemical_profile profile{.lesion_end = 1};
        state.seed(0, profile);
        state.row(0)[4].count = .125;
        state.row(0)[5].count = .25;
        state.divide(0, 1, {profile, pools, true});
        EXPECT_EQ(state.row(0)[0].count, 4);
        EXPECT_EQ(state.row(1)[0].count, 12);
        EXPECT_EQ(state.row(0)[4].count, .09375);
        EXPECT_EQ(state.row(1)[4].count, .03125);
        EXPECT_EQ(state.row(1)[5].count, .125);
        restart(state);
        EXPECT_EQ(state.row(2)[4].count, .03125);
    }
};

template<> struct Lifecycle<resident_replication> : ChemistryRows
{
    using Binding = replication_binding;
    static void exercise()
    {
        Lifecycle columns;
        auto state = Binding::bind({true, true}, columns, 3);
        chemical_profile profile{};
        profile.replication.phase = 2;
        profile.replication.target = 8;
        profile.replication.initial_progress = .5;
        state.seed(0, {profile, 2});
        EXPECT_EQ(state.at(0).progress, 4);
        state.at(0).incorporated = 16;
        state.at(0).analog_incorporated = 4;
        state.error(0)->analog.error = .125;
        state.retain_genome(0);
        EXPECT_EQ(state.at(0).progress, 0);
        EXPECT_EQ(state.at(0).incorporated, 16);
        EXPECT_EQ(state.error(0)->analog.error, 0);
        state.divide(0, 1, {true, .25});
        EXPECT_EQ(state.at(0).incorporated, 12);
        EXPECT_EQ(state.at(1).analog_incorporated, 1);
        state.error(1)->nucleotide.error = -.0625;
        restart(state);
        EXPECT_EQ(state.error(2)->nucleotide.error, -.0625);
        EXPECT_EQ(state.at(2).incorporated, 4);
        state.enter(2, {profile, 1});
        EXPECT_EQ(state.error(2)->nucleotide.error, -.0625);
        state.enter(2, {profile, 2});
        EXPECT_EQ(state.error(2)->nucleotide.error, 0);
    }
};

template<> struct Lifecycle<resident_replication_forks> : ChemistryRows
{
    using Binding = replication_forks_binding;
    static void exercise()
    {
        Lifecycle columns;
        chemistry_program program;
        Binding::storage_type storage;
        EXPECT_FALSE(Binding::bind(program, storage, columns, 3).enabled());
        program.tracks_handoff = true;
        EXPECT_THROW(Binding::bind(program, storage, columns, 3), std::logic_error);
        program.tracks_handoff = false;
        program.tracks_mitosis = true;
        EXPECT_THROW(Binding::bind(program, storage, columns, 3), std::logic_error);
        auto& profile = program.profiles.emplace_back();
        profile.replication.phase = 2;
        profile.replication.target = 8;
        EXPECT_FALSE(Binding::bind(program, storage, columns, 3).enabled());
        EXPECT_TRUE(columns.columns.empty());
        ASSERT_EQ(storage.profiles.size(), 1u);
        EXPECT_EQ(storage.profiles.front().replication.target, 8);

        program.tracks_forks = true;
        auto& f = profile.forks;
        f.entry = 1;
        f.initial_fired = 3;
        f.daughter_fraction = .25;
        f.loading = {0, 1};
        auto state = Binding::bind(program, storage, columns, 3);
        pools_storage storage_pools;
        auto pools = pools_binding::bind({{"free", "loaded"}}, storage_pools, columns, 3);
        pools.internal(0, 0) = 2;
        pools.internal(0, 1) = 6;
        const auto draw = [](unsigned event, gpu_cell_id id, unsigned purpose, unsigned sister) {
            const auto bits = cell_random_bits(17, event, id, purpose, sister);
            return -std::log((double(bits >> 32) + 0.5) * 0x1.0p-32);
        };
        state.seed(0, {{profile, 2}, 17, 41});
        EXPECT_EQ(state.at(0).active, 6);
        EXPECT_EQ(state.at(0).initiation_remaining, draw(0, 41, 41, 0));
        state.at(0).inherited_bp = 3;
        state.at(0).unresolved_bp = 5;
        state.retain_genome(0, {f, pools, 17, 41, 7});
        EXPECT_EQ(pools.internal(0, 0), 8);
        EXPECT_EQ(pools.internal(0, 1), 0);
        EXPECT_EQ(state.at(0).inherited_bp, 8);
        EXPECT_EQ(state.at(0).active, 0);
        EXPECT_EQ(state.at(0).initiation_remaining, draw(7, 41, 176, 0));
        const bool reverse = state.reverse_partition(f, 17, 42);
        EXPECT_EQ(reverse, cell_random(17, 0, 42, 43, 0) < .5);
        state.divide(0, 1, {f, reverse});
        state.renew(0, 1, f, 17, 42);
        EXPECT_EQ(state.at(1).inherited_bp, reverse ? 6 : 2);
        EXPECT_EQ(state.at(1).inherited_bp + state.at(0).inherited_bp, 8);
        EXPECT_EQ(state.at(0).initiation_remaining, draw(0, 42, 41, 1));
        EXPECT_EQ(state.at(1).initiation_remaining, draw(0, 42, 41, 0));
        restart(state);
        EXPECT_EQ(state.at(2).initiation_remaining, draw(0, 42, 41, 0));
        state.seed(2, {{profile, 1}, 17, 53});
        EXPECT_EQ(state.at(2).inherited_bp, 0);
        EXPECT_EQ(state.at(2).active, 0);
    }
};

template<> struct Lifecycle<resident_fork_labels> : ChemistryRows
{
    using Binding = fork_labels_binding;
    static void exercise()
    {
        Lifecycle columns;
        EXPECT_FALSE(Binding::bind(false, columns, 3).enabled());
        EXPECT_TRUE(columns.columns.empty());
        auto state = Binding::bind(true, columns, 3);
        state.seed(0);
        state.at(0).pulse(7);
        state.retain_genome(0);
        EXPECT_EQ(state.at(0).moving.first, 0);
        state.at(0).pulse(8);
        state.at(1).pulse(9);
        state.divide(0, 1);
        EXPECT_EQ(state.at(0).labeled, 0);
        EXPECT_EQ(state.at(1).labeled, 0);
        state.at(1).pulse(11);
        restart(state);
        EXPECT_EQ(state.at(2).moving.first, 11);
    }
};

template<> struct Lifecycle<resident_dormant_origins> : ChemistryRows
{
    using Binding = dormant_origins_binding;
    static void exercise()
    {
        Lifecycle columns;
        EXPECT_FALSE(Binding::bind(false, columns, 3).enabled());
        auto state = Binding::bind(true, columns, 3);
        state.seed(0);
        state.at(0) = 4;
        state.retain_genome(0);
        EXPECT_EQ(state.at(0), 0);
        state.at(0) = state.at(1) = 7;
        state.divide(0, 1);
        EXPECT_EQ(state.at(0), 0);
        EXPECT_EQ(state.at(1), 0);
        state.at(1) = 14;
        restart(state);
        EXPECT_EQ(state.at(2), 14);
        resident_dormant_origins_snapshot snapshot;
        state.capture(snapshot, 0, std::memcpy);
        EXPECT_TRUE(snapshot.enabled);
        EXPECT_TRUE(snapshot.values.empty());
    }
};

template<> struct Lifecycle<resident_fork_handoff> : ChemistryRows
{
    using Binding = fork_handoff_binding;
    static void exercise()
    {
        Lifecycle columns;
        EXPECT_FALSE(Binding::bind(false, columns, 3).enabled());
        auto state = Binding::bind(true, columns, 3);
        state.seed(0);
        state.at(0).waiting = 8;
        state.retain_genome(0);
        EXPECT_EQ(state.at(0).waiting, 0);
        state.at(0).waiting = state.at(1).returned = 7;
        state.divide(0, 1);
        EXPECT_EQ(state.at(0).waiting, 0);
        EXPECT_EQ(state.at(1).returned, 0);
        state.at(1).returned = 13;
        restart(state);
        EXPECT_EQ(state.at(2).returned, 13);
    }
};

template<> struct Lifecycle<resident_fork_response> : ChemistryRows
{
    using Binding = fork_response_binding;
    static void exercise()
    {
        Lifecycle columns;
        EXPECT_FALSE(Binding::bind(false, columns, 3).enabled());
        auto state = Binding::bind(true, columns, 3);
        pools_storage storage;
        auto pools = pools_binding::bind({{"aux"}}, storage, columns, 3);
        fork_parameters f;
        f.auxiliary[0] = 0;
        pools.internal(0, 0) = 1;
        pools.internal(1, 0) = 3;
        state.seed(0);
        state.at(0).gaps = 6;
        state.at(0).inherited = 2;
        state.at(0).residual[0] = 12;
        state.retain_genome(0);
        EXPECT_EQ(state.at(0).inherited, 8);
        EXPECT_EQ(state.at(0).gaps, 0);
        state.divide(0, 1, {f, pools});
        EXPECT_EQ(state.at(1).inherited, 4);
        EXPECT_EQ(state.at(1).residual[0], 9);
        EXPECT_EQ(state.at(0).residual[0], 3);
        double total = 0;
        for (cell_slot slot : {0, 1})
            state.inventory(slot, f, [&](unsigned column, double amount) {
                EXPECT_EQ(column, 0u);
                total += amount;
            });
        EXPECT_EQ(total, 12);
        restart(state);
        EXPECT_EQ(state.at(2).residual[0], 9);
        state.seed(2);
        EXPECT_EQ(state.at(2).residual[0], 0);
    }
};

template<> struct Lifecycle<resident_fork_recovery> : ChemistryRows
{
    using Binding = fork_recovery_binding;
    static void exercise()
    {
        Lifecycle columns;
        EXPECT_FALSE(Binding::bind(false, columns, 3).enabled());
        EXPECT_TRUE(columns.columns.empty());
        pools_storage storage;
        auto pools = pools_binding::bind({{"free", "product"}}, storage, columns, 3);
        fork_parameters f;
        f.recovery.free_column = 0;
        f.recovery.product_column = 1;
        pools.internal(0, 0) = pools.internal(1, 1) = 3;
        pools.internal(0, 1) = pools.internal(1, 0) = 1;
        auto state = Binding::bind(true, columns, 3);
        f.recovery.membrane_free = true;
        state.at(0).residual.nucleotide = 8;
        state.divide(0, 1, {f, pools});
        EXPECT_EQ(state.at(1).residual.nucleotide, 4);
        f.recovery.membrane_free = false;
        state.seed(0);
        state.at(0) = {4, 5, {8, 4, 6, 10}};
        state.retain_genome(0);
        EXPECT_EQ(state.at(0).analog_blocked, 0);
        state.divide(0, 1, {f, pools});
        EXPECT_EQ(state.at(1).residual.nucleotide, 2);
        EXPECT_EQ(state.at(1).residual.product, 3);
        std::array<double, 4> totals{};
        for (cell_slot slot : {0, 1})
            state.inventory(slot, f, 2, 2, [&](unsigned column, double amount) { totals.at(column) += amount; });
        EXPECT_EQ(totals, (std::array<double, 4>{8, 4, 6, 10}));
        restart(state);
        EXPECT_EQ(state.at(2).residual.product, 3);
        state.seed(2);
        EXPECT_EQ(state.at(2).residual.product, 0);
    }
};

template<> struct Lifecycle<resident_mitosis> : ChemistryRows
{
    using Binding = mitosis_binding;
    static void exercise()
    {
        Lifecycle columns;
        auto state = Binding::bind(true, columns, 3);
        chemical_profile profile{};
        profile.mitosis.reference_units = 4;
        profile.mitosis.phase = 3;
        state.seed(0, {profile, 1});
        state.enter(0, {profile, 3});
        EXPECT_EQ(state.at(0).unattached, 4u);
        state.at(0).daughter_units = 2;
        const auto split = state.divide(0, 1, profile.mitosis);
        EXPECT_TRUE(split.segregated);
        EXPECT_EQ(split.daughter_share, .25);
        EXPECT_EQ(state.at(0).units, 6u);
        restart(state);
        EXPECT_EQ(state.at(2).units, 2u);
        unsigned nuclei[2]{};
        state.at(1).units = 0;
        state.update_nuclei(nuclei, 0, 1, &profile, 0);
        EXPECT_EQ(nuclei[0], 1u);
        EXPECT_EQ(nuclei[1], 0u);
    }
};

template<> struct Lifecycle<resident_dna_damage> : ChemistryRows
{
    using Binding = dna_damage_binding;
    static void exercise()
    {
        Lifecycle columns;
        auto state = Binding::bind(true, columns, 3);
        chemical_profile profile{};
        profile.damage.initial = 16;
        state.seed(0, profile);
        state.divide(0, 1, {.25, true});
        EXPECT_EQ(state.at(0).lesions, 4);
        restart(state);
        EXPECT_EQ(state.at(2).lesions, 12);
    }
};

template<> struct Lifecycle<resident_checkpoints> : ChemistryRows
{
    using Binding = checkpoints_binding;
    static void exercise()
    {
        Lifecycle columns;
        auto state = Binding::bind(true, columns, 3);
        pools_storage storage;
        auto pools = pools_binding::bind({{"activity"}}, storage, columns, 3);
        checkpoint_parameters gate{.phase = 1, .pause = 2};
        state.seed(0, {gate, pools, 1, 1000, 250});
        EXPECT_TRUE(state.at(0).quiescent);
        state.divide(0, 1);
        state.reset(0, {gate, pools, 2, 1000, 250});
        EXPECT_FALSE(state.at(0).quiescent);
        restart(state);
        EXPECT_TRUE(state.at(2).quiescent);
        state.stop(2);
        EXPECT_FALSE(state.at(2).quiescent);
    }
};

template<> struct Lifecycle<resident_apoptosis> : ChemistryRows
{
    using Binding = apoptosis_binding;
    static void exercise()
    {
        Lifecycle columns;
        auto state = Binding::bind(true, columns, 3);
        chemical_profile profile{};
        profile.apoptosis.death_model = 0;
        profile.apoptosis.sites = 4;
        const resident_reaction_tables tables{.profiles = &profile};
        state.seed(0, {tables, 0, 31, 41});
        state.at(0).commitment_time = 7;
        state.divide(0, 1, {tables, 0, 31, 42});
        EXPECT_FALSE(state.at(0).pending());
        EXPECT_NE(state.at(0).last_site_exposure, state.at(1).last_site_exposure);
        state.at(1).commitment_time = 8;
        restart(state);
        EXPECT_TRUE(state.at(2).pending());
    }
};

template<> struct Lifecycle<resident_membrane_contacts> : ChemistryRows
{
    using Binding = membrane_contacts_binding;
    static void exercise()
    {
        Lifecycle columns;
        auto state = Binding::bind(true, columns, 3);
        state.seed(0);
        state.at(0) = 17;
        state.divide(0, 1);
        EXPECT_EQ(state.at(0), 0u);
        EXPECT_EQ(state.at(1), 0u);
        *state.begin(1) = 15;
        restart(state);
        EXPECT_EQ(state.at(2), 15u);
    }
};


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
    std::vector<chromatin_state> captured(2 * fixture.width);
    ASSERT_EQ(captured.size(), 2 * fixture.width);
    auto live = decltype(fixture)::Binding::bind(fixture.program, fixture.storage, fixture, 2);
    EXPECT_EQ(fixture.storage.names, fixture.program.names);
    EXPECT_EQ(live.parameters(), fixture.storage.loci.rows.data());
    for (cell_slot i = 0; i < 2; ++i)
    {
        seed_chromatin(captured.data() + i * fixture.width, fixture.width, fixture.program.loci.data(),
                       fixture.profiles[i]);
        live.seed(i, fixture.profiles[i]);
    }
    fixture.expect(live, 0, fixture.seeded);
    fixture.expect(live, 1, {{{.125, .125}, {}, {.125, .25}}});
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
    resident_chromatin_snapshot result;
    auto& captured = result.values;
    state.capture(result, 2, [](void* dst, const void* src, std::size_t n) { std::memcpy(dst, src, n); });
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

TEST(StateOwners, OptionalColumnsPreserveArchiveTagsAndClearDisabledCaptures)
{
    static_assert(!TaggedChemistryState<resident_apoptosis>);
    static_assert(!TaggedChemistryState<resident_dna_damage>);
    static_assert(!TaggedChemistryState<resident_checkpoints>);
    static_assert(!TaggedChemistryState<resident_membrane_contacts>);
    static_assert(!TaggedChemistryState<resident_replication_forks>);

    const Directory dir;
    const auto file = dir.path / "tags";
    HostStream writer{{file, Archive::Mode::write}};
    const auto check = [&]<class Binding>() {
        PopulationRows rows;
        const auto off = Binding::bind(false, rows, 2);
        EXPECT_TRUE(rows.columns.empty());
        off.check_format(writer.archive);
        off.checkpoint(writer, 2);
        off.relocate(0, 1);

        const auto on = Binding::bind(true, rows, 2);
        on.check_format(writer.archive);
        typename Binding::view_type::snapshot_type snapshot;
        on.capture(snapshot, 2, std::memcpy);
        ASSERT_EQ(snapshot.values.size(), 2u);
        off.capture(snapshot, 2, [](void*, const void*, std::size_t) { FAIL(); });
        EXPECT_FALSE(snapshot.enabled);
        EXPECT_TRUE(snapshot.values.empty());
    };
    check.operator()<mitosis_binding>();
    check.operator()<fork_labels_binding>();
    check.operator()<fork_response_binding>();
    check.operator()<fork_handoff_binding>();
    check.operator()<dormant_origins_binding>();
    check.operator()<fork_recovery_binding>();
    writer.archive.finish();

    Archive reader(file, Archive::Mode::read);
    for (std::uint32_t tag : {0x4d495401, 0x4c424c31, 0x46525303, 0x484f4601, 0x444f5231, 0x46524b32})
        reader.expect(tag, "historical column tag");
    reader.finish();
}

TEST(StateOwners, BindingInheritanceCompactionCaptureAndRestart)
{
    chemistry_owners::each([]<class Owner> {
        using Fixture = Lifecycle<Owner>;
        using Binding = typename Fixture::Binding;
        if constexpr (PopulationChemistry<Owner>)
            static_assert(ParameterBinding<Binding> || AccountingBinding<Binding>);
        else
            static_assert(PersistentBinding<Binding, Fixture, cell_slot> || ColumnBinding<Binding, Fixture, cell_slot>);
        static_assert(std::same_as<typename Binding::view_type, Owner>);
        Fixture::exercise();
    });
}
}

namespace
{
struct HostTransfer
{
    static constexpr auto download = std::memcpy;
    static constexpr auto upload = std::memcpy;
    template<class T> static void normalize(std::span<std::byte>, std::size_t) {}
};
}

TEST(CheckpointArchive, BoundedColumnMatchesHistoricalBlockEncoding)
{
    const Directory dir;
    constexpr std::size_t block = 4 * 1024 * 1024;
    std::vector<std::byte> bytes(block + 23, std::byte{0x7b});
    bytes[block] = std::byte{0xe1};
    const auto reference = dir.path / "reference";
    const auto output = dir.path / "output";
    {
        Archive archive(reference, Archive::Mode::write);
        archive.expect<std::uint64_t>(bytes.size(), "column size");
        archive.transfer(std::span(bytes).first(block));
        archive.transfer(std::span(bytes).subspan(block));
        archive.expect<std::uint64_t>(0, "column size");
        archive.finish();
    }
    {
        Archive archive(output, Archive::Mode::write);
        ColumnStream<HostTransfer> stream(archive);
        EXPECT_THROW(stream.range<int>(nullptr, nullptr, 1), std::logic_error);
        EXPECT_THROW(stream.range<int>(nullptr, nullptr, SIZE_MAX), std::length_error);
        stream.column(bytes.data(), bytes.size());
        stream.column<int>(nullptr, 42);
        archive.finish();
    }
    std::ifstream left(reference, std::ios::binary), right(output, std::ios::binary);
    EXPECT_TRUE(std::equal(std::istreambuf_iterator<char>(left), {}, std::istreambuf_iterator<char>(right),
                           std::istreambuf_iterator<char>()));
    std::vector<std::byte> restored(bytes.size());
    Archive archive(output, Archive::Mode::read);
    ColumnStream<HostTransfer> stream(archive);
    stream.column(restored.data(), restored.size());
    stream.column<int>(nullptr, 42);
    archive.finish();
    EXPECT_EQ(restored, bytes);
}
