#include "simulation/intracellular/setup/expression/activity.h"
#include "io/input/protobuf_config.h"
#include "simulation/intracellular/input/read.h"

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
}
