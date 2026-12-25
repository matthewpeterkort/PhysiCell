#include "io/input/flatbuffers_config.h"
#include "simulation/intracellular/input/read.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace
{
using namespace PhysiCell;
using namespace PhysiCell::flatbuffers_config;

Config_File parse(const std::string& yaml)
{
    auto path = (std::filesystem::temp_directory_path() / "expression-XXXXXX").string();
    const int fd = ::mkstemp(path.data());
    if (fd == -1)
        throw std::runtime_error("Cannot create temporary YAML file");
    ::close(fd);
    struct Cleanup
    {
        const std::string& path;
        ~Cleanup() { std::remove(path.c_str()); }
    } cleanup{path};
    std::ofstream(path) << yaml;
    return Config_File(path);
}

template<class Object>
Object round_trip(const Object& input)
{
    using Table = typename Object::TableType;
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Table::Pack(builder, &input));
    flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
    if (!verifier.VerifyBuffer<Table>())
        throw std::runtime_error("Invalid expression buffer");
    Object output;
    flatbuffers::GetRoot<Table>(builder.GetBufferPointer())->UnPackTo(&output);
    return output;
}

TEST(FlatBuffers, ScalarPresence)
{
    physicell_api::CountedProteinT count;
    EXPECT_FALSE(round_trip(count).initial_molecules);
    EXPECT_THROW(to_yaml(count), std::invalid_argument);
    count.initial_molecules = 0;
    EXPECT_EQ(round_trip(count).initial_molecules, 0u);

    physicell_api::TranslationActivityT activity;
    activity.initial = "off";
    activity.daughter = "inherit";
    activity.on_rate_per_min = 0.0;
    const auto restored = round_trip(activity);
    EXPECT_EQ(restored.on_rate_per_min, 0.0);
    EXPECT_FALSE(restored.off_rate_per_min);
    EXPECT_THROW(to_yaml(restored), std::invalid_argument);
}

TEST(FlatBuffers, YamlAndBinaryRoundTrip)
{
    const auto input = parse(R"(
activity: {on_rate_per_min: 0.12345678901234567, off_rate_per_min: 1.5, initial: 'on', daughter: stationary}
counting: {initial_molecules: 1000000}
)");
    const auto activity = round_trip(translation_activity(input.root().require("activity"), "p"));
    const auto restored = translation_activity(parse(to_yaml(activity)).root(), "p");
    EXPECT_EQ(restored.on_rate_per_min, 0.12345678901234567);
    EXPECT_EQ(restored.off_rate_per_min, 1.5);
    EXPECT_EQ(restored.initial, "on");
    EXPECT_EQ(restored.daughter, "stationary");
    const auto count = round_trip(counted_protein(input.root().require("counting")));
    EXPECT_EQ(counted_protein(parse(to_yaml(count)).root()).initial_molecules, 1000000u);
}

TEST(FlatBuffers, ExpressionLoader)
{
    const auto input = parse(R"(
reference_volume_um3: 1
capacity_fmol_residues_per_min: 1
amino_acid_pool: aa
energy_pool: ATP
spent_energy_pool: ADP
proteins:
  - name: p
    synthesis_fmol_per_min: 0
    residues_per_protein: 1
    energy_per_protein: 1
    translation_activity: {on_rate_per_min: 2, off_rate_per_min: 3, initial: stationary, daughter: inherit}
    counting: {initial_molecules: 0}
  - {name: q, synthesis_fmol_per_min: 0, residues_per_protein: 1, energy_per_protein: 1}
)");
    const auto config = chemistry_input::read_protein_synthesis(input.root());
    ASSERT_EQ(config.proteins.size(), 2u);
    const auto& activity = config.proteins[0].translation_activity;
    ASSERT_TRUE(activity);
    EXPECT_EQ(activity->on_rate_per_min, 2);
    EXPECT_EQ(activity->off_rate_per_min, 3);
    EXPECT_EQ(activity->initial, "stationary");
    EXPECT_EQ(activity->daughter, "inherit");
    EXPECT_EQ(config.proteins[0].initial_molecules, 0u);
    EXPECT_FALSE(config.proteins[1].translation_activity);
    EXPECT_FALSE(config.proteins[1].initial_molecules);
}

TEST(FlatBuffers, YamlValidation)
{
    for (const auto* yaml : {"{}", "initial_molecules: 1.5", "initial_molecules: 1000001",
                             "{initial_molecules: 0, extra: 1}"})
        EXPECT_THROW(counted_protein(parse(yaml).root()), std::invalid_argument);
    for (const auto* yaml : {
             "{on_rate_per_min: 0, off_rate_per_min: 1, initial: 'on', daughter: inherit}",
             "{on_rate_per_min: 1, off_rate_per_min: 1, initial: unknown, daughter: stationary}",
             "{on_rate_per_min: 1, off_rate_per_min: 1, initial: stationary, daughter: unknown}"})
        EXPECT_THROW(translation_activity(parse(yaml).root(), "p"), std::invalid_argument);
    const auto missing_rate = parse("{off_rate_per_min: 1, initial: 'on', daughter: inherit}");
    try
    {
        translation_activity(missing_rate.root(), "p");
        FAIL() << "Accepted missing on rate";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_STREQ(error.what(), "Invalid translation_activity settings for p");
    }
}
}
