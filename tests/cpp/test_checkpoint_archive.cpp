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

template<class T>
struct HostBuffer
{
    std::vector<T> rows;
    const T* upload(std::span<const T> values)
    {
        rows.assign(values.begin(), values.end());
        return rows.data();
    }
};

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
            const auto bytes = [](const auto& file) {
                std::ifstream input(file, std::ios::binary);
                return std::string(std::istreambuf_iterator<char>(input), {});
            };
            EXPECT_EQ(bytes(path), bytes(legacy));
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
