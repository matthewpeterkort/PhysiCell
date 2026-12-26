#include "io/input/model_config.h"
#include "physicell_api/model_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/run/input/settings.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>

namespace
{
using namespace PhysiCell;

Model_Config parse(const std::string& yaml, std::string_view record = {})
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
    return Model_Config(path, record);
}

auto expression(const std::string& yaml)
{
    std::istringstream lines(yaml);
    std::string model = "cell_definitions:\n  - phenotype:\n      protein_synthesis:\n";
    for (std::string line; std::getline(lines, line);)
        model += "        " + line + "\n";
    const auto input = parse(model);
    return chemistry_input::read_protein_synthesis(*input.object().cell_definitions.at(0)->phenotype->protein_synthesis);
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
    count.initial_molecules = 0;
    EXPECT_EQ(round_trip(count).initial_molecules, 0u);

    physicell_api::TranslationActivityT activity;
    activity.initial = "off";
    activity.daughter = "inherit";
    activity.on_rate_per_min = 0.0;
    const auto restored = round_trip(activity);
    EXPECT_EQ(restored.on_rate_per_min, 0.0);
    EXPECT_FALSE(restored.off_rate_per_min);
}

TEST(FlatBuffers, ExpressionLoader)
{
    const auto config = expression(R"(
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
    const auto read = [](const std::string& field) {
        return expression(R"(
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
    )" + field);
    };
    EXPECT_EQ(read("counting: {initial_molecules: 1000000}").proteins.front().initial_molecules, 1000000u);
    for (const auto* yaml : {"{}", "{initial_molecules: 1.5}", "{initial_molecules: 1000001}",
                             "{initial_molecules: 0, extra: 1}"})
        EXPECT_THROW(read(std::string("counting: ") + yaml), std::invalid_argument);
    for (const auto* yaml : {
             "{off_rate_per_min: 1, initial: 'on', daughter: inherit}",
             "{on_rate_per_min: 0, off_rate_per_min: 1, initial: 'on', daughter: inherit}",
             "{on_rate_per_min: 1, off_rate_per_min: 1, initial: unknown, daughter: stationary}",
             "{on_rate_per_min: 1, off_rate_per_min: 1, initial: stationary, daughter: unknown}"})
        EXPECT_THROW(read(std::string("translation_activity: ") + yaml), std::invalid_argument);
}

TEST(FlatBuffers, ModelPreparation)
{
    const auto input = parse(R"(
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
)", "selected");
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
}

std::vector<std::uint8_t> pack_model(const Model_Config& input)
{
    flatbuffers::FlatBufferBuilder builder;
    physicell_api::FinishModelBuffer(builder, physicell_api::Model::Pack(builder, &input.object()));
    return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}

TEST(FlatBuffers, TypedMechanicsAndInitialConditions)
{
    const auto input = parse(R"(
options: {legacy_cell_defaults_copy: false}
microenvironment_setup:
  options:
    dirichlet_nodes: {enabled: false, type: matlab}
cell_definitions:
  - phenotype:
      mechanics:
        options:
          set_relative_equilibrium_distance: {enabled: true, value: 1.8}
          set_absolute_equilibrium_distance: {enabled: false, value: 0}
      secretion: [{name: oxygen, uptake_rate: 0}]
      metabolism: {uptake: []}
  - phenotype: {}
cell_insertions: [{time: 0, cells: [{cell_type: founder, position_um: [1, 2, 3]}]}]
user_parameters: {number_of_cells: {type: int, value: '001'}}
custom_metadata: {tags: []}
)");
    const FlatBuffer_Model binary(pack_model(input));
    for (const auto* model : {&input.object(), &binary.object()})
    {
        EXPECT_EQ(model->options->legacy_cell_defaults_copy, false);
        EXPECT_EQ(model->microenvironment_setup->options->dirichlet_nodes->enabled, false);
        const auto& phenotype = *model->cell_definitions.at(0)->phenotype;
        const auto& options = *phenotype.mechanics->options;
        EXPECT_EQ(options.set_relative_equilibrium_distance->value, 1.8);
        EXPECT_EQ(options.set_absolute_equilibrium_distance->enabled, false);
        EXPECT_EQ(phenotype.secretion.at(0)->uptake_rate, 0);
        EXPECT_TRUE(phenotype.metabolism->has_uptake());
        EXPECT_TRUE(phenotype.metabolism->uptake.empty());
        EXPECT_FALSE(model->cell_definitions.at(1)->phenotype->metabolism);
        EXPECT_EQ(model->cell_insertions.at(0)->cells.at(0)->position_um.at(2), 3);
        EXPECT_EQ(model->user_parameters.at(0)->value->value, "001");
        EXPECT_TRUE(model->custom_metadata->mapping.at(0)->value->has_sequence());
    }
}

TEST(FlatBuffers, UpgradeRetiredMetadataSlots)
{
    auto model = parse(R"(
microenvironment_setup: {options: {}}
cell_definitions: [{phenotype: {mechanics: {}}}]
custom_metadata: {set_absolute_equilibrium_distance: {enabled: true, value: 12.5}}
settings: {enabled: false}
)").object();
    auto& mechanics = *model.cell_definitions.at(0)->phenotype->mechanics;
    mechanics.legacy_options = std::move(model.custom_metadata);
    model.microenvironment_setup->options->legacy_dirichlet_nodes = std::move(model.settings);
    flatbuffers::FlatBufferBuilder builder;
    physicell_api::FinishModelBuffer(builder, physicell_api::Model::Pack(builder, &model));
    const FlatBuffer_Model binary(std::span(builder.GetBufferPointer(), builder.GetSize()));
    const auto& restored = *binary.object().cell_definitions.at(0)->phenotype->mechanics;
    EXPECT_FALSE(restored.legacy_options);
    EXPECT_EQ(restored.options->set_absolute_equilibrium_distance->enabled, true);
    EXPECT_EQ(restored.options->set_absolute_equilibrium_distance->value, 12.5);
    const auto& field = *binary.object().microenvironment_setup->options;
    EXPECT_FALSE(field.legacy_dirichlet_nodes);
    EXPECT_EQ(field.dirichlet_nodes->enabled, false);

    auto& distance = mechanics.legacy_options->mapping.front()->value;
    distance->mapping.front()->key = "enablde";
    builder.Clear();
    physicell_api::FinishModelBuffer(builder, physicell_api::Model::Pack(builder, &model));
    EXPECT_THROW(FlatBuffer_Model(std::span(builder.GetBufferPointer(), builder.GetSize())), std::invalid_argument);
}

TEST(FlatBuffers, RejectInvalidWireValues)
{
    auto model = parse("overall: {max_time: 0}\nuser_parameters: {x: {value: a}}").object();
    const auto load = [&] {
        flatbuffers::FlatBufferBuilder builder;
        physicell_api::FinishModelBuffer(builder, physicell_api::Model::Pack(builder, &model));
        return FlatBuffer_Model(std::span(builder.GetBufferPointer(), builder.GetSize()));
    };
    model.overall->max_time = std::numeric_limits<double>::infinity();
    EXPECT_THROW(load(), std::invalid_argument);
    model.overall->max_time = 0;
    model.user_parameters.push_back(std::make_unique<physicell_api::UserParameterEntryT>(*model.user_parameters.at(0)));
    EXPECT_THROW(load(), std::invalid_argument);
    model.user_parameters.pop_back();
    model.user_parameters.front()->value->value = std::string("x\0y", 3);
    EXPECT_THROW(load(), std::invalid_argument);
}

TEST(FlatBuffers, SharedModelAndSchedule)
{
    const auto input = parse(R"(
overall: {max_time: 0, dt_mechanics: 0.25, time_units: min}
save: {full_data: {enable: false, interval: 2}}
initial_conditions:
  cell_positions:
    enabled: true
    defaults: {cell_type: founder}
    cells: [{position_um: [1, 2, 3], pools_fmol: {a: 0}}]
)");
    const FlatBuffer_Model binary(pack_model(input));
    const auto& positions = binary.object().initial_conditions->cell_positions;
    EXPECT_EQ(positions->defaults->cell_type, "founder");
    const auto& cell = positions->cells.at(0);
    EXPECT_EQ(cell->position_um.at(2), 3);
    EXPECT_EQ(cell->pools_fmol.at(0)->value, 0);

    PhysiCell_Settings a, b;
    configure_schedule(input.object(), a);
    configure_schedule(binary.object(), b);
    EXPECT_EQ(a.max_time, 0);
    EXPECT_EQ(a.max_time, b.max_time);
    EXPECT_EQ(a.time_units, b.time_units);
    EXPECT_EQ(a.time_steps.mechanics, b.time_steps.mechanics);
    EXPECT_EQ(a.time_steps.diffusion, b.time_steps.diffusion);
    EXPECT_EQ(b.time_steps.diffusion, Time_Steps{}.diffusion);
    EXPECT_EQ(a.folder, b.folder);
    EXPECT_EQ(a.full_save_interval, b.full_save_interval);
    EXPECT_EQ(a.enable_full_saves, b.enable_full_saves);
}

TEST(FlatBuffers, ExplicitEmptyOutputSelection)
{
    // Exercise an explicit empty vector written directly on the wire.
    flatbuffers::FlatBufferBuilder builder;
    const auto columns = builder.CreateVectorOfStrings(std::vector<std::string>{});
    const auto full = physicell_api::CreateFullData(builder, false, 2.0, columns);
    const auto save = physicell_api::CreateSave(builder, builder.CreateString(""), full);
    const auto overall = physicell_api::CreateOverall(builder, 1.0);
    physicell_api::FinishModelBuffer(builder, physicell_api::CreateModel(builder, 0, overall, 0, save));
    const FlatBuffer_Model binary(std::span(builder.GetBufferPointer(), builder.GetSize()));
    const auto input = parse("overall: {max_time: 1}\nsave: {folder: '', full_data: {flux_columns: []}}");
    const FlatBuffer_Model repacked(pack_model(input));
    for (const auto* root : {&input.object(), &binary.object(), &repacked.object()})
    {
        PhysiCell_Settings settings;
        configure_schedule(*root, settings);
        EXPECT_TRUE(settings.folder.empty());
        ASSERT_TRUE(settings.flux_columns);
        EXPECT_TRUE(settings.flux_columns->empty());
    }
}

TEST(FlatBuffers, SharedScheduleValidation)
{
    const auto input = parse("overall: {max_time: 1, dt_diffusion: 0}");
    const FlatBuffer_Model binary(pack_model(input));
    PhysiCell_Settings settings;
    EXPECT_THROW(configure_schedule(input.object(), settings), std::invalid_argument);
    EXPECT_THROW(configure_schedule(binary.object(), settings), std::invalid_argument);
}

TEST(FlatBuffers, RejectInvalidModels)
{
    const auto input = parse("overall: {max_time: 2}");
    auto bytes = pack_model(input);
    const std::span<const std::uint8_t> buffer(bytes);
    for (const auto size : {std::size_t{0}, std::size_t{3}, bytes.size() / 2, bytes.size() - 1})
        EXPECT_THROW((void)FlatBuffer_Model(buffer.first(size)), std::invalid_argument);
    bytes[3] = 0xff;
    EXPECT_THROW((void)FlatBuffer_Model(buffer), std::invalid_argument);
}

TEST(FlatBuffers, PreserveNativeDiagnostics)
{
    for (const auto* yaml : {"domain: {x_min: bad}", "domain: {y_maxx: 2}",
                             "cell_definitions: [{phenotype: {mechanics: {extra: 1}}}]"})
    {
        try
        {
            parse(yaml);
            FAIL() << "Accepted " << yaml;
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_TRUE(std::string_view(error.what()).starts_with("YAML line 1, column "));
        }
    }
}
}
