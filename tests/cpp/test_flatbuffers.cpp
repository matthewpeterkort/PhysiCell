#include "io/input/model_config.h"
#include "physicell_api/model_generated.h"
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

TEST(FlatBuffers, ModelPreparation)
{
    const auto yaml = parse(R"(
records:
  selected:
    domain: {use_2D: false}
    overall: {max_time: 0}
    initial_conditions:
      cell_positions:
        enabled: true
        cells: [{cell_type: parent, position_um: [1, 2, 3], pools_fmol: {a: 0}}]
    cell_definitions:
      - name: parent
        phenotype:
          metabolism: {uptake: [{substrate: a, max_rate: 1.25}]}
          protein_synthesis: {proteins: [{name: p, counting: {initial_molecules: 0}}]}
          intracellular_chemistry:
            replication: {forks: {licensed_origins: 3}}
            reactions: [{regulators: [{source: pressure}]}]
      - {name: inherited, parent_type: parent, phenotype: {}}
      - {name: cleared, parent_type: parent, phenotype: {metabolism: {uptake: []}}}
    well_fluid: {events: [{fresh_mM: {a: 2.5}}]}
    custom_metadata: {id: '00123'}
)");
    const Model_Config input(yaml.root("selected"));
    const auto& model = input.object();
    const auto restored = round_trip(model);
    EXPECT_EQ(restored.overall->max_time, 0.0);
    EXPECT_EQ(restored.cell_definitions.at(0)->phenotype->metabolism->uptake.at(0)->max_rate, 1.25);
    EXPECT_FALSE(restored.cell_definitions.at(1)->phenotype->metabolism);
    EXPECT_TRUE(restored.cell_definitions.at(2)->phenotype->metabolism);
    ASSERT_TRUE(model.domain);
    EXPECT_EQ(model.domain->use_2D, false);
    EXPECT_EQ(model.overall->max_time, 0.0);
    EXPECT_FALSE(model.overall->dt_phenotype);
    const auto& cell = model.initial_conditions->cell_positions->cells.at(0);
    EXPECT_EQ(cell->position_um.at(2), 3);
    EXPECT_EQ(cell->pools_fmol.at(0)->value, 0);
    const auto& parent = model.cell_definitions.at(0)->phenotype;
    EXPECT_EQ(parent->metabolism->uptake.at(0)->max_rate, 1.25);
    EXPECT_EQ(parent->protein_synthesis->proteins.at(0)->counting->initial_molecules, 0u);
    const auto& chemistry = parent->intracellular_chemistry;
    EXPECT_EQ(chemistry->replication->forks->licensed_origins, 3);
    EXPECT_EQ(chemistry->reactions.at(0)->regulators.at(0)->source, "pressure");
    EXPECT_FALSE(model.cell_definitions.at(1)->phenotype->metabolism);
    ASSERT_TRUE(model.cell_definitions.at(2)->phenotype->metabolism);
    EXPECT_TRUE(model.cell_definitions.at(2)->phenotype->metabolism->uptake.empty());
    EXPECT_EQ(model.well_fluid->events.at(0)->fresh_mM.at(0)->value, 2.5);
    EXPECT_EQ(model.custom_metadata->mapping.at(0)->value->scalar, "00123");
    const auto root = input.root();
    EXPECT_FALSE(root.require("domain").require("use_2D").as_bool(true));
    EXPECT_EQ(root.require("overall").require("max_time").as_double(10), 0);
    EXPECT_TRUE(root.get("cell_definitions").items().at(2).require("phenotype").require("metabolism").get("uptake"));
}

TEST(FlatBuffers, PreserveNativeDiagnostics)
{
    const auto yaml = parse("domain: {x_min: bad, y_maxx: 2}\n");
    const Model_Config input(yaml.root());
    const auto domain = input.root().require("domain");
    EXPECT_THROW(domain.get("x_min").as_double(), std::invalid_argument);
    EXPECT_THROW(domain.check_keys(physicell_api::Domain::Traits::field_names, "domain"), std::invalid_argument);
}
}
