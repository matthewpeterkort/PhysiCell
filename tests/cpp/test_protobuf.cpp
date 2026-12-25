#include "simulation/intracellular/setup/expression/activity.h"
#include "io/input/protobuf_config.h"
#include "simulation/intracellular/input/read.h"

#include "physicell_api/model.pb.h"

#include <google/protobuf/util/message_differencer.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace
{
using namespace PhysiCell;
using namespace PhysiCell::chemistry_input;
using physicell::config::v1::TranslationActivity;

class ExpressionInput : public testing::Test
{
protected:
    std::string path = (std::filesystem::temp_directory_path() / "physicell-expression-XXXXXX").string();

    void SetUp() override
    {
        const int file = mkstemp(path.data());
        ASSERT_GE(file, 0);
        close(file);
    }

    void TearDown() override { std::filesystem::remove(path); }

    Config_File input(const std::string& options)
    {
        std::ofstream(path) << R"(reference_volume_um3: 1000
capacity_fmol_residues_per_min: 4
amino_acid_pool: amino_acids
energy_pool: ATP
spent_energy_pool: ADP
proteins:
  - name: P
    synthesis_fmol_per_min: 1e-8
    residues_per_protein: 4
    energy_per_protein: 8
)" << options;
        return Config_File(path);
    }

    void invalid(const std::string& options, const std::string& diagnostic)
    {
        SCOPED_TRACE(options);
        try
        {
            read_protein_synthesis(input("    " + options).root());
            FAIL() << "Expected " << diagnostic;
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_NE(std::string(error.what()).find(diagnostic), std::string::npos) << error.what();
        }
    }
};

TEST_F(ExpressionInput, OmittedBlocksStayDisabledAndZeroSurvives)
{
    const auto omitted = read_protein_synthesis(input("").root());
    EXPECT_FALSE(omitted.proteins.at(0).translation_activity);
    EXPECT_FALSE(omitted.proteins.at(0).initial_molecules);

    const auto file = input("    counting: {initial_molecules: 0}");
    const auto message = read_counted_protein(file.root().require("proteins").items().at(0).require("counting"));
    EXPECT_TRUE(message.has_initial_molecules());
    EXPECT_EQ(message.initial_molecules(), 0u);
    EXPECT_EQ(read_protein_synthesis(file.root()).proteins.at(0).initial_molecules, 0u);
}

TEST_F(ExpressionInput, ActivityPoliciesAndRates)
{
    for (const std::string initial : {"on", "off", "stationary"})
        for (const std::string daughter : {"inherit", "stationary"})
        {
            const auto file = input("    translation_activity: {on_rate_per_min: 0.125, off_rate_per_min: 2, initial: " +
                                    initial + ", daughter: " + daughter + "}\n    counting: {initial_molecules: 37}");
            const auto item = file.root().require("proteins").items().at(0);
            const auto message = read_translation_activity(item.require("translation_activity"), "P");
            EXPECT_TRUE(message.has_initial());
            EXPECT_TRUE(message.has_daughter());
            EXPECT_EQ(message.initial() == TranslationActivity::INITIAL_ON, initial == "on");
            const auto synthesis = read_protein_synthesis(file.root());
            const auto& protein = synthesis.proteins.at(0);
            ASSERT_TRUE(protein.translation_activity);
            BioFVM::production_variation_parameters packed;
            chemistry_setup::pack_translation_activity(packed, *protein.translation_activity);
            EXPECT_TRUE(packed.activity);
            using Initial = BioFVM::production_initial_state;
            using Daughter = BioFVM::production_daughter_state;
            EXPECT_EQ(packed.initial, initial == "on" ? Initial::on : initial == "off" ? Initial::off : Initial::stationary);
            EXPECT_EQ(packed.daughter, daughter == "inherit" ? Daughter::inherit : Daughter::stationary);
            EXPECT_EQ(packed.on_rate, 0.125);
            EXPECT_EQ(packed.off_rate, 2);
            EXPECT_EQ(protein.initial_molecules, 37u);
        }
}

TEST_F(ExpressionInput, RatesMustBeNormalInTheSelectedPrecision)
{
    const std::string options = "translation_activity: {on_rate_per_min: 1e-50, off_rate_per_min: 1, "
                                "initial: on, daughter: inherit}";
    if constexpr (sizeof(BioFVM::real) == sizeof(float))
        invalid(options, "Invalid intracellular chemistry value for on_rate_per_min");
    else
    {
        const auto synthesis = read_protein_synthesis(input("    " + options).root());
        ASSERT_TRUE(synthesis.proteins.at(0).translation_activity);
        EXPECT_EQ(synthesis.proteins.at(0).translation_activity->on_rate_per_min(), 1e-50);
    }
}

TEST_F(ExpressionInput, RejectsInvalidSettingsBeforeNarrowing)
{
    invalid("counting: {}", "missing required field initial_molecules");
    invalid("counting: {extra: 0}", "Unknown counted protein setting extra");
    invalid("counting: {initial_molecules: 1.5}", "Invalid intracellular chemistry integer for initial_molecules");
    invalid("counting: {initial_molecules: 1000001}", "Invalid intracellular chemistry integer");
    invalid("counting: {initial_molecules: -1}", "Invalid intracellular chemistry value");
    invalid("translation_activity: {other: 2}", "Unknown translation activity setting other");
    invalid("translation_activity: {on_rate_per_min: nan}", "expected a finite number");
    invalid("translation_activity: {off_rate_per_min: -2}", "Invalid intracellular chemistry value");
    invalid("translation_activity: {initial: on}", "missing required field daughter");
    invalid("translation_activity: {initial: on, daughter: inherit}", "Invalid translation_activity settings for P");
    const std::string rates = "translation_activity: {on_rate_per_min: 1, off_rate_per_min: 2, ";
    invalid(rates + "initial: ON, daughter: inherit}", "Invalid translation_activity settings for P");
    invalid(rates + "initial: on, daughter: on}", "Invalid translation_activity settings for P");
}

namespace config = physicell::config::v1;

class Configuration : public ExpressionInput
{
protected:
    template<class Record>
    Record round_trip(const std::string& yaml)
    {
        std::ofstream(path) << yaml;
        Record message;
        read_config_message(Config_File(path).root(), message);
        Record wire;
        EXPECT_TRUE(wire.ParseFromString(message.SerializeAsString()));
        std::ofstream(path) << config_yaml(wire);
        Record restored;
        read_config_message(Config_File(path).root(), restored);
        EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(message, restored));
        return restored;
    }
};

TEST_F(Configuration, ModelsPreserveInheritanceAndPolicies)
{
    const auto model = round_trip<config::Model>(R"(
domain: {use_2D: false}
save: {full_data: {flux_columns: []}}
well_fluid:
  initial_ml: 1.5
  events: [{time: 0, fresh_mM: {glucose: 2.5}}]
  chemistry: {inventories: {A: {C: 1}}}
cell_definitions:
  - name: parent
    phenotype:
      metabolism: {uptake: [{substrate: glucose, max_rate: 1, half_saturation: 2}]}
      intracellular_chemistry:
        division_partition: [{shares: [{A: 0.5}, {A: 0.25}]}]
        replication: {forks: {licensed_origins: 4}}
        reactions:
          - name: import
            products: {A: 1, B: {parameter: weight, units: dimensionless}}
            rate: {parameter: rate, units: 1/min}
            regulators: [{source: pressure, effect: inhibit}]
      protein_synthesis:
        proteins:
          - name: A
            counting: {initial_molecules: 0}
            translation_activity: {initial: on, daughter: inherit}
  - {name: inherit, parent_type: parent, phenotype: {}}
  - {name: clear, parent_type: parent, phenotype: {metabolism: {uptake: []}}}
  - {name: incomplete, phenotype: {metabolism: {}}}
)");
    EXPECT_TRUE(model.domain().has_use_2d());
    EXPECT_FALSE(model.domain().use_2d());
    EXPECT_TRUE(model.save().full_data().has_flux_columns());
    EXPECT_FALSE(model.save().full_data().has_lineage_columns());
    EXPECT_EQ(model.well_fluid().events(0).fresh_mm().at("glucose"), 2.5);
    const auto& parent = model.cell_definitions(0).phenotype();
    EXPECT_FALSE(parent.metabolism().uptake().values(0).has_hypoxic_uptake_factor());
    const auto& network = parent.intracellular_chemistry();
    EXPECT_EQ(network.replication().forks().licensed_origins(), 4);
    EXPECT_EQ(network.reactions(0).regulators(0).effect(), config::ReactionRegulator::EFFECT_INHIBIT);
    EXPECT_TRUE(network.reactions(0).yaml_fields().overrides().contains("rate"));
    const auto& protein = parent.protein_synthesis().proteins().values(0);
    EXPECT_TRUE(protein.counting().has_initial_molecules());
    EXPECT_EQ(protein.translation_activity().initial(), TranslationActivity::INITIAL_ON);
    EXPECT_FALSE(model.cell_definitions(1).phenotype().has_metabolism());
    EXPECT_TRUE(model.cell_definitions(2).phenotype().metabolism().has_uptake());
    EXPECT_FALSE(model.cell_definitions(3).phenotype().metabolism().has_uptake());
}

TEST_F(Configuration, NamedPlateAndExplicitClears)
{
    const auto plate = round_trip<config::Plate>(
        "defaults: {cell_type: A}\ncells: [{position_um: [-2, 0, 1], pools_fmol: {B: 0.5}}]");
    EXPECT_EQ(plate.cells().values(0).pools_fmol().at("B"), 0.5);
    EXPECT_TRUE(round_trip<config::Plate>("cells: []").has_cells());
    EXPECT_TRUE(round_trip<config::ProteinSynthesis>("proteins: []").has_proteins());
    EXPECT_TRUE(round_trip<config::Metabolism>("uptake: []").has_uptake());
}

TEST_F(Configuration, UnknownFieldsAndInvalidScalars)
{
    for (const auto* yaml : {"yaml_fields: {}", "overall: {maxTime: 1}", "well_fluid: {events: [{typo: 2}]}",
                             "cell_definitions: [{phenotype: {metabolism: {uptake: [{rate: 1}]}}}]",
                             "cell_definitions: [{phenotype: {intracellular_chemistry: {replication: {forkz: {}}}}}]",
                             "domain: {dx: nan}", "domain: {dx: 1, dx: 2}"})
    {
        SCOPED_TRACE(yaml);
        EXPECT_THROW(round_trip<config::Model>(yaml), std::invalid_argument);
    }
    EXPECT_THROW(round_trip<config::Plate>("cells: [{volume: 2}]"), std::invalid_argument);
    EXPECT_THROW(round_trip<config::ReactionRegulator>("effect: ACTIVATE"), std::invalid_argument);
    EXPECT_THROW(round_trip<config::CountedProtein>("initial_molecules: 4294967296"), std::invalid_argument);
}

TEST_F(Configuration, ExampleAndFixtureModels)
{
    for (const auto* directory : {"examples", "tests/fixtures"})
        for (const auto& file : std::filesystem::recursive_directory_iterator(directory))
        {
            if (file.path().extension() != ".yaml") continue;
            SCOPED_TRACE(file.path().string());
            const Config_File source(file.path().string());
            config::Model message;
            const auto view = read_config_message(source.root(), message);
            EXPECT_EQ(view.require("cell_definitions").items().size(), message.cell_definitions_size());
            EXPECT_EQ(view.require("overall").require("max_time").as_double(), message.overall().max_time());
            const auto restored = round_trip<config::Model>(config_yaml(message));
            EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(message, restored));
        }
}
}
