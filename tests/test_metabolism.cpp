#include "simulation/cell/metabolism.h"
#include "simulation/population/phenotype/metabolic_fluxes.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>

using namespace BioFVM;

namespace
{
TEST(Metabolism, CarbonEntryConservesStoichiometryAndLimitsReactants)
{
    const resident_carbon_entry_term terms[] = {{0, real(1)}, {1, real(6)}};
    const resident_carbon_entry_reaction glucose_to_storage{0, 1, 1, 1, real(2)};
    real amounts[] = {real(1), real(0)};
    const auto rate = carbon_entry_reaction_step(glucose_to_storage, terms, amounts, real(0.25));
    EXPECT_EQ(rate, real(2));
    EXPECT_EQ(amounts[0], real(0.5));
    EXPECT_EQ(amounts[1], real(3));
    EXPECT_EQ(carbon_entry_reaction_step(glucose_to_storage, terms, amounts, real(0.25)), real(2));
    EXPECT_EQ(amounts[0], 0);
    EXPECT_EQ(amounts[1], real(6));
    EXPECT_EQ(carbon_entry_reaction_step(glucose_to_storage, terms, amounts, real(0.25)), 0);
    EXPECT_EQ(amounts[1], real(6));
    amounts[0] = real(1);
    const resident_carbon_entry_reaction disabled{0, 1, 1, 1, real(0)};
    EXPECT_EQ(carbon_entry_reaction_step(disabled, terms, amounts, real(0.25)), 0);
    const resident_carbon_entry_reaction large_request{0, 1, 1, 1, real(100)};
    const auto limited = carbon_entry_reaction_step(large_request, terms, amounts, real(0.25));
    EXPECT_EQ(limited, real(4));
    EXPECT_EQ(amounts[0], 0);
    EXPECT_EQ(amounts[1], real(12));
}

TEST(Metabolism, FluxRowsFollowCellsWhenSlotsMove)
{
    real rates[] = {1, 2, 3, 4, 5, 6};
    const metabolic_fluxes fluxes{rates, 2};
    const auto middle = fluxes.row(1);
    EXPECT_EQ(middle[0], 3);
    EXPECT_EQ(middle[1], 4);

    fluxes.clear(1);
    EXPECT_EQ(middle[0], 0);
    EXPECT_EQ(middle[1], 0);
    fluxes.relocate(2, 1);
    EXPECT_EQ(middle[0], 5);
    EXPECT_EQ(middle[1], 6);
    fluxes.clear(2);
    EXPECT_EQ(fluxes.row(0)[0], 1);
    EXPECT_EQ(fluxes.row(0)[1], 2);
    EXPECT_EQ(middle[0], 5);
    EXPECT_EQ(middle[1], 6);

    const metabolic_fluxes disabled{};
    disabled.clear(0);
    disabled.relocate(1, 0);
}

double depletion_error(int steps)
{
    const michaelis_menten glucose{real(4.272), real(0.092)};
    const real dt = real(300) / steps;
    real c = 1;
    for (int i = 0; i < steps; ++i)
        c = consume_nutrient(c, glucose.demand(c), dt / real(2000)).remaining;
    // Integrated Michaelis-Menten solution for one cell in 2 nL.
    return std::abs(1.0 - c - 0.092 * std::log(double(c)) - 4.272 * 300 / 2000);
}
}

TEST(Metabolism, SaturableDemandAndHypoxiaResponse)
{
    const michaelis_menten kinetics{4, 2};
    EXPECT_EQ(kinetics.demand(0), 0);
    EXPECT_EQ(kinetics.demand(2), 2);
    EXPECT_EQ(kinetics.demand(6), 3);
    EXPECT_LT(kinetics.demand(1e6), 4);
    EXPECT_EQ(kinetics.demand(2, 1), kinetics.demand(2));
    const michaelis_menten responsive{4, 2, 12};
    const product_release lactate{0, 1, 2};
    EXPECT_EQ(responsive.demand(2, real(0.5)), 4);
    EXPECT_EQ(responsive.demand(2, 1), 6);
    EXPECT_EQ(lactate.release(0, 1), 0);
    EXPECT_EQ(lactate.release(4, real(0.5)), 6);
    EXPECT_EQ(lactate.release(6, 1), 12);
}

TEST(Metabolism, UptakeIsBoundedByAvailableSupply)
{
    const auto scarce = consume_nutrient(1, 2 + 6, real(0.5));
    EXPECT_EQ(scarce.remaining, 0);
    EXPECT_EQ(scarce.fraction, real(0.25));
    const auto fed = consume_nutrient(8, 2 + 6, real(0.5));
    EXPECT_EQ(fed.remaining, 4);
    EXPECT_EQ(fed.fraction, 1);
    EXPECT_EQ(consume_nutrient(1, 0, 1).remaining, 1);
}

TEST(Metabolism, UptakeConvergesToAnalyticDepletion)
{
    EXPECT_LT(depletion_error(600), 0.6 * depletion_error(300));
    EXPECT_LT(depletion_error(1200), 5e-5);
}

TEST(Metabolism, BiosynthesisRespectsMaintenanceAndPrecursorSupply)
{
    constexpr std::array terms{
        resident_biosynthesis_term{.flux_column = 0, .coefficient = 2, .maintenance = real(0.5)},
        resident_biosynthesis_term{.flux_column = 1, .coefficient = 1, .maintenance = real(0.25)},
    };
    struct Case
    {
        const char* name;
        std::array<real, 2> supply;
        real requested, biomass, satisfied, shortfall;
    };
    const std::array cases{
        Case{"limiting precursor", {10, 4.75}, 5, 4.5, 1, 0},
        Case{"maintenance on limiting precursor", {7.5, 10}, 5, 3.5, 1, 0},
        Case{"request caps production", {20, 20}, 5, 5, 1, 0},
        Case{"maintenance shortfall", {0.25, 10}, 5, 0, 0, 0.25},
        Case{"zero request still accounts for maintenance", {20, 20}, 0, 0, 1, 0},
    };
    for (auto sample : cases)
    {
        SCOPED_TRACE(sample.name);
        const resident_biosynthesis_type config{.count = terms.size(), .requested_rate = sample.requested};
        const auto result = allocate_biosynthesis(config, terms.data(), metabolic_flux_row{sample.supply.data()});
        EXPECT_EQ(result.biomass_produced, sample.biomass);
        EXPECT_EQ(result.maintenance_satisfied, sample.satisfied);
        EXPECT_EQ(result.maintenance_shortfall, sample.shortfall);
    }
}
