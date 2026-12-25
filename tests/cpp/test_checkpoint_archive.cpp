#include "io/checkpoint/archive.h"
#include "io/checkpoint/input_fingerprint.h"
#include "io/input/model_config.h"

#include <array>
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
