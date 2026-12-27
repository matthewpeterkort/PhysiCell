#include "io/input/model_config.h"
#include "physicell_api/model_generated.h"
#include "simulation/cell/input/cell_config.h"
#include "simulation/cell/model/constants.h"
#include "simulation/field/host/microenvironment.h"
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
    std::string model = "cells:\n  cell:\n      protein_synthesis:\n";
    for (std::string line; std::getline(lines, line);)
        model += "        " + line + "\n";
    const auto input = parse(model);
    return chemistry_input::read_protein_synthesis(*input.object().cells.at(0)->traits->protein_synthesis);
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

TEST(FlatBuffers, ParentlessDeathUpdates)
{
    const auto yaml = parse(R"(
cells:
  tumor:
    death:
      - model: apoptosis
        rate: 0.125
        parameters:
          unlysed_fluid_change_rate: 0.25
          nuclear_biomass_change_rate: 0.5
      - model: apoptosis
        parameters:
          nuclear_biomass_change_rate: 0
)");
    flatbuffers::FlatBufferBuilder builder;
    physicell_api::FinishModelBuffer(builder, physicell_api::Model::Pack(builder, &yaml.object()));
    const FlatBuffer_Model packed({builder.GetBufferPointer(), builder.GetSize()});

    for (const auto* source : {&yaml.object(), &packed.object()})
    {
        SCOPED_TRACE(source == &yaml.object() ? "YAML" : "FlatBuffer");
        BioFVM::Microenvironment field;
        const Cell_Definitions definitions;
        Cell_Definition cell(field, definitions);
        configure_cycle_and_death(cell, nullptr, *source->cells.at(0)->traits, definitions);

        auto& death = cell.phenotype.death;
        ASSERT_EQ(death.rates.size(), 1u);
        EXPECT_EQ(death.model(0).code, PhysiCell_constants::apoptosis_death_model);
        EXPECT_DOUBLE_EQ(death.rates[0], 0.125);
        EXPECT_DOUBLE_EQ(death.parameters(0).unlysed_fluid_change_rate, 0.25);
        EXPECT_DOUBLE_EQ(death.parameters(0).nuclear_biomass_change_rate, 0);
    }
}

TEST(FlatBuffers, ExpressionLoader)
{
    const auto config = expression(R"(
reference_volume_um3: 1
capacity_fmol_residues_per_min: 1
amino_acid_pool: aa
energy_pool: atp
spent_energy_pool: adp
proteins:
  p:
    synthesis_fmol_per_min: 0
    residues_per_protein: 1
    energy_per_protein: 1
    translation_activity: {on_rate_per_min: 2, off_rate_per_min: 3, initial: stationary, daughter: inherit}
    counting: {initial_molecules: 0}
  q: {synthesis_fmol_per_min: 0, residues_per_protein: 1, energy_per_protein: 1}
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
energy_pool: atp
spent_energy_pool: adp
proteins:
  p:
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
    domain: {x: [-2, 2], y: [-2, 2], z: [-1, 1], spacing: 1}
    overall: {max_time: 0}
    initial:
      enabled: true
      cells: [{cell_type: parent, position_um: [1, 2, 3], pools_fmol: {a: 0}}]
    cells:
      parent:
          metabolism: {uptake: {a: {max_rate: 1.25}}}
          protein_synthesis: {proteins: {p: {counting: {initial_molecules: 0}}}}
          intracellular_chemistry:
            replication: {forks: {licensed_origins: 3}}
            reactions: {reaction: {regulators: [{source: pressure}]}}
      inherited: {parent: parent}
      cleared: {parent: parent, metabolism: {uptake: []}}
    well_fluid: {events: [{fresh_mm: {a: 2.5}}]}
    custom_metadata: {id: '00123'}
)", "selected");
    const auto& model = input.object();
    const auto restored = round_trip(model);
    EXPECT_EQ(restored.overall->max_time, 0.0);
    EXPECT_EQ(restored.cells.at(0)->traits->metabolism->uptake.at(0)->max_rate, 1.25);
    EXPECT_FALSE(restored.cells.at(1)->traits);
    EXPECT_TRUE(restored.cells.at(2)->traits->metabolism);
    ASSERT_TRUE(model.domain);
    EXPECT_TRUE(model.domain->has_z());
    EXPECT_EQ(model.overall->max_time, 0.0);
    EXPECT_FALSE(model.overall->dt_phenotype);
    const auto& cell = model.initial->cells.at(0);
    EXPECT_EQ(cell->position_um.at(2), 3);
    EXPECT_EQ(cell->pools_fmol.at(0)->value, 0);
    const auto& parent = model.cells.at(0)->traits;
    EXPECT_EQ(parent->metabolism->uptake.at(0)->max_rate, 1.25);
    EXPECT_EQ(parent->protein_synthesis->proteins.at(0)->counting->initial_molecules, 0u);
    const auto& chemistry = parent->intracellular_chemistry;
    EXPECT_EQ(chemistry->replication->forks->licensed_origins, 3);
    EXPECT_EQ(chemistry->reactions.at(0)->regulators.at(0)->source, "pressure");
    EXPECT_FALSE(model.cells.at(1)->traits);
    ASSERT_TRUE(model.cells.at(2)->traits->metabolism);
    EXPECT_TRUE(model.cells.at(2)->traits->metabolism->uptake.empty());
    EXPECT_EQ(model.well_fluid->events.at(0)->fresh_mm.at(0)->value, 2.5);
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
field_options:
  dirichlet_nodes: {enabled: false, type: matlab}
cells:
  first:
      mechanics:
        relative_equilibrium: {enabled: true, value: 1.8}
        absolute_equilibrium: {enabled: false, value: 0}
      secretion: {oxygen: {uptake: 0}}
      metabolism: {uptake: []}
  second: {}
insertions: [{time: 0, cells: [{cell_type: founder, position_um: [1, 2, 3]}]}]
parameters: {sample_count: {integer: 1}}
custom_metadata: {tags: []}
)");
    const FlatBuffer_Model binary(pack_model(input));
    for (const auto* model : {&input.object(), &binary.object()})
    {
        EXPECT_EQ(model->field_options->dirichlet_nodes->enabled, false);
        const auto& phenotype = *model->cells.at(0)->traits;
        EXPECT_EQ(phenotype.mechanics->relative_equilibrium->value, 1.8);
        EXPECT_EQ(phenotype.mechanics->absolute_equilibrium->enabled, false);
        EXPECT_EQ(phenotype.secretion.at(0)->uptake, 0);
        EXPECT_TRUE(phenotype.metabolism->has_uptake());
        EXPECT_TRUE(phenotype.metabolism->uptake.empty());
        EXPECT_FALSE(model->cells.at(1)->traits);
        EXPECT_EQ(model->insertions.at(0)->cells.at(0)->position_um.at(2), 3);
        EXPECT_EQ(model->parameters.at(0)->value->integer, 1);
        EXPECT_TRUE(model->custom_metadata->mapping.at(0)->value->has_sequence());
    }
}

TEST(FlatBuffers, ScalarCustomQuantityShorthand)
{
    const auto input = parse("cells: {cell: {custom_data: {scalar: 0, vector: {value: [3, 2]}}}}");
    const FlatBuffer_Model binary(pack_model(input));
    const auto& rows = binary.object().cells.at(0)->traits->custom_data;
    EXPECT_EQ(rows.at(0)->value->value, (std::vector<double>{0}));
    EXPECT_TRUE(rows.at(0)->value->units.empty());
    EXPECT_EQ(rows.at(1)->value->value, (std::vector<double>{3, 2}));
}

TEST(FlatBuffers, RejectUnsupportedModelIdentifiers)
{
    const physicell_api::ModelT model;
    for (const auto* tag : {static_cast<const char*>(nullptr), "PCM1", "PCM3"})
    {
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(physicell_api::Model::Pack(builder, &model), tag);
        try
        {
            const FlatBuffer_Model binary(std::span(builder.GetBufferPointer(), builder.GetSize()));
            ADD_FAILURE() << "Unsupported configuration accepted";
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_NE(std::string_view(error.what()).find("requires PCM2"), std::string_view::npos);
        }
    }
}

TEST(FlatBuffers, RejectInvalidWireValues)
{
    auto model = parse("overall: {max_time: 0}\nparameters: {x: {text: a}}").object();
    const auto load = [&] {
        flatbuffers::FlatBufferBuilder builder;
        physicell_api::FinishModelBuffer(builder, physicell_api::Model::Pack(builder, &model));
        return FlatBuffer_Model(std::span(builder.GetBufferPointer(), builder.GetSize()));
    };
    model.overall->max_time = std::numeric_limits<double>::infinity();
    EXPECT_THROW(load(), std::invalid_argument);
    model.overall->max_time = 0;
    model.parameters.push_back(std::make_unique<physicell_api::ParameterEntryT>(*model.parameters.at(0)));
    EXPECT_THROW(load(), std::invalid_argument);
    model.parameters.pop_back();
    model.parameters.front()->value->text = std::string("x\0y", 3);
    EXPECT_THROW(load(), std::invalid_argument);
}

TEST(FlatBuffers, SharedModelAndSchedule)
{
    const auto input = parse(R"(
overall: {max_time: 0, dt_mechanics: 0.25, time_units: min}
save: {full_data: {enabled: false, interval: 2}}
initial:
  enabled: true
  defaults: {cell_type: founder}
  cells: [{position_um: [1, 2, 3], pools_fmol: {a: 0}}]
)");
    const FlatBuffer_Model binary(pack_model(input));
    const auto& positions = binary.object().initial;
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
    for (const auto* yaml : {"domain: {x: [bad, 1]}", "domain: {y_maxx: 2}",
                             "cells: {cell: {mechanics: {extra: 1}}}"})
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
