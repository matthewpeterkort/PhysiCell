#include "simulation/population/storage/carbon_entry.h"
#include "simulation/cell/metabolism/setup/producers.h"
#include "simulation/cell/metabolism/carbon.h"
#include "simulation/cell/metabolism/uptake.h"
#include "simulation/cell/metabolism/volume.h"
#include "simulation/mechanics/motion/guidance.h"
#include "simulation/cell/metabolism/atp_rates.h"
#include "simulation/cell/metabolism/oxidation.h"
#include "simulation/cell/fate/cycle/response.h"
#include "simulation/field/device/chemistry/buffer_equilibrium.h"
#include "simulation/population/transport/supply/biosynthesis.h"
#include "simulation/population/phenotype/metabolism/fluxes.h"
#include "simulation/population/transport/membrane/support.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

using namespace BioFVM;

namespace
{
static_assert(!std::is_constructible_v<product_release, unsigned, real, real>);
static_assert(!std::is_aggregate_v<PhysiCell::Metabolic_Producer>);
static_assert(std::is_trivially_copyable_v<product_release>);

template<class T>
struct host_buffer
{
    std::vector<T> rows;
    const T* upload(std::span<const T> source)
    {
        rows.assign(source.begin(), source.end());
        return rows.data();
    }
};

using test_binding = carbon_entry_binding<host_buffer>;
static_assert(DeviceRecord<resident_carbon_entry_reaction>);
static_assert(!DeviceRecord<std::vector<real>>);
static_assert(ParameterBinding<test_binding>);
struct owning_view
{
    std::vector<real> rows;
    bool enabled() const { return !rows.empty(); }
};
static_assert(!BorrowedDeviceView<owning_view>);
static_assert(sizeof(test_binding::view_type) == 3 * sizeof(void*));

struct wrong_binding : test_binding
{
    static void bind(const program_type&, storage_type&);
};
static_assert(!ParameterBinding<wrong_binding>);

TEST(CarbonEntryBinding, EmptyProgramSkipsUploadsAndPartialProgramsFail)
{
    test_binding::storage_type storage;
    carbon_entry_program program;
    const auto view = test_binding::bind(program, storage);
    EXPECT_FALSE(view.enabled());
    EXPECT_EQ(view.types, nullptr);
    EXPECT_EQ(view.reactions, nullptr);
    EXPECT_EQ(view.terms, nullptr);
    EXPECT_TRUE(storage.types.rows.empty());
    EXPECT_TRUE(storage.reactions.rows.empty());
    EXPECT_TRUE(storage.terms.rows.empty());

    program.terms.push_back({1, 2});
    EXPECT_THROW((void)test_binding::bind(program, storage), std::logic_error);
    program.types.push_back({true, 0, 1});
    EXPECT_THROW((void)test_binding::bind(program, storage), std::logic_error);
    program.reactions.push_back({0, 1, 1, 1, 3});
    program.terms.clear();
    EXPECT_THROW((void)test_binding::bind(program, storage), std::logic_error);
    EXPECT_TRUE(storage.types.rows.empty());
    EXPECT_TRUE(storage.reactions.rows.empty());
}

TEST(CarbonEntryBinding, FailedUploadCannotDisableAnEnabledProgram)
{
    struct failed_buffer
    {
        const real* upload(std::span<const real>) { return nullptr; }
    } buffer;
    EXPECT_THROW((void)upload_table(buffer, std::vector<real>{1}), std::logic_error);
}

TEST(CarbonEntryBinding, BorrowsAllUploadedTablesAfterProgramDestruction)
{
    test_binding::storage_type storage;
    const auto view = test_binding::bind({
        {{true, 0, 2}, {}, {true, 2, 1}},
        {{0, 1, 1, 1, 3}, {2, 1, 3, 1, 4}, {4, 1, 5, 1, 5}},
        {{0, 1}, {1, 2}, {1, 2}, {2, 1}, {3, 4}, {7, 6}}}, storage);
    ASSERT_TRUE(view.enabled());
    EXPECT_EQ(view.types, storage.types.rows.data());
    EXPECT_EQ(view.reactions, storage.reactions.rows.data());
    EXPECT_EQ(view.terms, storage.terms.rows.data());
    EXPECT_EQ(view.parameter(0).count, 2u);
    EXPECT_FALSE(view.parameter(1).active);
    const auto& reaction = view.reactions[view.parameter(2).first];
    EXPECT_EQ(reaction.requested_rate, real(5));
    EXPECT_EQ(view.terms[reaction.output_first].substrate, 7u);
    EXPECT_EQ(view.terms[reaction.output_first].coefficient, real(6));
    EXPECT_FALSE(test_binding::bind({}, storage).enabled());
}

TEST(CarbonEntryBinding, ChecksRangeBeforeNarrowing)
{
    constexpr std::size_t limit = std::numeric_limits<unsigned int>::max();
    EXPECT_EQ(checked_range(limit - 1, 1).first, limit - 1);
    EXPECT_THROW((void)checked_range(limit, 1), std::length_error);
    if constexpr (sizeof(std::size_t) > sizeof(unsigned int))
        EXPECT_THROW((void)checked_range(limit + 1, 0), std::length_error);
}

static product_release exchange_release(double normal, double hypoxic)
{
    PhysiCell::Metabolism model;
    model.conversions.push_back({0, 1, normal, hypoxic});
    return PhysiCell::metabolic_producers(model, "test").at(1).exchange(std::array{0u}, {});
}

static real release(const product_release& product, real realized, real memory)
{
    return product.release(metabolic_flux_row{&realized}, memory);
}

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
    const resident_metabolic_fluxes fluxes{rates, 2};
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

    const resident_metabolic_fluxes disabled{};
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
    const auto lactate = exchange_release(1, 2);
    EXPECT_EQ(responsive.demand(2, real(0.5)), 4);
    EXPECT_EQ(responsive.demand(2, 1), 6);
    EXPECT_EQ(release(lactate, 0, 1), 0);
    EXPECT_EQ(release(lactate, 4, real(0.5)), 6);
    EXPECT_EQ(release(lactate, 6, 1), 12);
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

TEST(Metabolism, CarbonEntryProductsFeedTheNextReactionInTheSameStep)
{
    constexpr resident_carbon_entry_term terms[]{{0, 1}, {1, 2}, {1, 2}, {2, 1}};
    constexpr resident_carbon_entry_reaction first{0, 1, 1, 1, 4};
    constexpr resident_carbon_entry_reaction second{2, 1, 3, 1, 8};
    real amounts[]{3, 0, 0};
    carbon_entry_reaction_step(first, terms, amounts, real(0.5));
    EXPECT_EQ(amounts[1], 4);
    EXPECT_EQ(carbon_entry_reaction_step(second, terms, amounts, real(0.5)), 4);
    EXPECT_EQ(amounts[0], 1);
    EXPECT_EQ(amounts[1], 0);
    EXPECT_EQ(amounts[2], 2);
}

TEST(Metabolism, BiomassVolumePreservesFluidFractionAndNuclearVolume)
{
    constexpr resident_biosynthesis_type type{.count = 1, .requested_rate = 2, .volume_per_biomass = 20};
    constexpr resident_biosynthesis_term term{.coefficient = 1, .maintenance = real(0.5)};
    real values[resident_biosynthesis_columns]{};
    real supplied[]{4};
    const resident_biosynthesis_view biomass{&type, &term, values};
    resident_cell_attributes cell{.death = -1, .active = true};
    biomass.update(0, cell, metabolic_flux_row{supplied});
    ASSERT_EQ(biomass.read_biomass(0), 2);

    const auto grown = add_biomass_volume(100, 60, 20, 80, 48, 32,
                                          biomass.volume_rate(0, cell.type) * real(0.5));
    EXPECT_EQ(grown.total, 120);
    EXPECT_EQ(grown.cytoplasmic, 100);
    EXPECT_EQ(grown.cytoplasmic_fluid, 60);
    EXPECT_EQ(grown.cytoplasmic_solid, 40);
    EXPECT_EQ(grown.nuclear, 20);
    EXPECT_NEAR(grown.fluid_fraction, 0.6, 1e-7);

    cell.death = 0;
    biomass.update(0, cell, metabolic_flux_row{supplied});
    EXPECT_EQ(biomass.volume_rate(0, cell.type), 0);
}

TEST(Metabolism, BiomassGrowthResponseFollowsTheConfiguredHalfRateAndPower)
{
    constexpr response_curve growth{2, 2};
    EXPECT_EQ(growth.activation(0), 0);
    EXPECT_NEAR(growth.activation(1), 0.2, 1e-6);
    EXPECT_EQ(growth.activation(2), 0.5);
    EXPECT_NEAR(growth.activation(4), 0.8, 1e-6);
}

TEST(Metabolism, MembraneTransportReversesAndBalancesIntracellularAmount)
{
    constexpr real initial_amount = 1;
    constexpr real dt = real(0.5);
    const auto equilibrium = membrane_exchange_step(initial_amount, 1000, 10, 10, 0, 1, dt, 1);
    const auto inward = membrane_exchange_step(initial_amount, 1000, 10, 10, 0, 1, dt, 2);
    const auto outward = membrane_exchange_step(initial_amount, 1000, 10, 10, 0, 1, dt, 0);
    const auto consumed = membrane_exchange_step(initial_amount, 1000, 10, 10, 2, 1, dt, 2);
    EXPECT_NEAR(equilibrium.flux, 0, 1e-6);
    EXPECT_GT(inward.flux, 0);
    EXPECT_LT(outward.flux, 0);
    EXPECT_GT(consumed.consumed, 0);
    for (const auto result : {equilibrium, inward, outward, consumed})
    {
        // At 1000 cubic microns, each mM in the cell corresponds to 1 fmol.
        EXPECT_NEAR(result.x, initial_amount + dt * (result.flux - result.consumed), 1e-6);
    }
}

TEST(Metabolism, OxidationConservesSubstrateAndOxygenWhenEitherLimitsIt)
{
    const auto oxygen_limited = allocate_oxidation(3, 1000, 20, 1, 1, 2, 3, real(0.5));
    EXPECT_EQ(oxygen_limited.oxidation_rate, 1);
    EXPECT_EQ(oxygen_limited.remaining_internal_amount, 2.5);
    EXPECT_EQ(oxygen_limited.remaining_oxygen_amount, 0);
    EXPECT_EQ(oxygen_limited.product_amount, 1.5);

    const auto pool_limited = allocate_oxidation(1, 1000, 20, 1, 4, 2, 3, real(0.5));
    EXPECT_EQ(pool_limited.oxidation_rate, 2);
    EXPECT_EQ(pool_limited.remaining_internal_amount, 0);
    EXPECT_EQ(pool_limited.remaining_oxygen_amount, 2);
    EXPECT_EQ(pool_limited.product_amount, 3);

    const auto no_oxygen = allocate_oxidation(1, 1000, 20, 1, 0, 2, 3, real(0.5));
    EXPECT_EQ(no_oxygen.oxidation_rate, 0);
    EXPECT_EQ(no_oxygen.remaining_internal_amount, 1);
    EXPECT_EQ(no_oxygen.product_release_rate, 0);
}

TEST(Metabolism, AtpReadoutAccountsForLinkedLeakAndGlycolyticFluxes)
{
    constexpr resident_atp accounting{
        .p_to_o2 = 4, .leak_weight = real(0.5), .atp_linked_fraction = real(0.5),
        .leak_fraction = real(0.25), .glycolytic_yield = real(1.5),
    };
    const auto fed = atp_production_rates(accounting, 4, 2);
    EXPECT_EQ(fed.linked, 2);
    EXPECT_EQ(fed.leak, 1);
    EXPECT_EQ(fed.unassigned, 1);
    EXPECT_EQ(fed.oxidative, 10);
    EXPECT_EQ(fed.glycolytic, 3);
    EXPECT_EQ(fed.total, 13);

    const auto hypoxic = atp_production_rates(accounting, 0, 2);
    EXPECT_EQ(hypoxic.oxidative, 0);
    EXPECT_EQ(hypoxic.total, 3);
}

TEST(Metabolism, OxygenSwitchInducesAndThenRelaxesHypoxicMemory)
{
    constexpr hypoxia_response response{.threshold = 1, .induction_time = 2, .recovery_time = 4};
    const auto induced = response.advance(0, 0, 1);
    const auto recovered = response.advance(induced, 2, 1);
    EXPECT_NEAR(induced, 1 - std::exp(-0.5), 1e-6);
    EXPECT_NEAR(recovered, (1 - std::exp(-0.5)) * std::exp(-0.25), 1e-6);

    const auto acid = exchange_release(1, 3);
    EXPECT_EQ(release(acid, 0, induced), 0);
    EXPECT_GT(release(acid, 2, induced), release(acid, 2, recovered));
    EXPECT_NEAR(release(acid, 2, recovered), 2 + 4 * recovered, 1e-6);
}

TEST(Metabolism, BufferEquilibriumBalancesClosedBufferAndOpenCarbonDioxide)
{
    constexpr std::array buffers{
        resident_buffer_component{.pka = 7, .total = 10, .co2 = 0},
        resident_buffer_component{.pka = 7, .total = 0, .co2 = real(0.5)},
    };
    // Moving from pH 8 to 7 changes free acid by 0.00099 mM, closed base
    // from 10 * 10/11 to 5 mM, and open bicarbonate from 5 to 0.5 mM.
    constexpr real acid = real(0.00099 + 100.0 / 11 - 5 + 4.5);
    EXPECT_EQ(buffer_equilibrium_ph(0, 8, 14, buffers.data(), buffers.size()), 8);
    EXPECT_NEAR(buffer_equilibrium_ph(acid, 8, 14, buffers.data(), buffers.size()), 7, 1e-6);
    EXPECT_LT(buffer_equilibrium_ph(acid * 2, 8, 14, buffers.data(), buffers.size()), 7);
}

TEST(Metabolism, SupportWeightsFollowVoxelOverlapAndNormalizeAtTheBoundary)
{
    constexpr unsigned int extent[]{2, 2, 1};
    constexpr real minimum[]{0, 0, 0};
    constexpr real spacing[]{1, 2, 1};
    constexpr double interior[]{0.75, 2, 0.5};
    support_box box;
    ASSERT_TRUE(box.initialize(interior, 0.5, minimum, spacing, extent));
    EXPECT_EQ(support_weight(box, 0, 0, 0), 0.375);
    EXPECT_EQ(support_weight(box, 0, 1, 0), 0.375);
    EXPECT_EQ(support_weight(box, 1, 0, 0), 0.125);
    EXPECT_EQ(support_weight(box, 1, 1, 0), 0.125);

    constexpr double clipped[]{0.25, 2, 0.5};
    ASSERT_TRUE(box.initialize(clipped, 0.5, minimum, spacing, extent));
    EXPECT_EQ(support_weight(box, 0, 0, 0), 0.5);
    EXPECT_EQ(support_weight(box, 0, 1, 0), 0.5);
    EXPECT_EQ(support_weight(box, 1, 0, 0), 0);
}

TEST(Metabolism, ImplicitSupportUptakeUsesTheAvailableConcentrationBudget)
{
    constexpr support_scalar_parameters uptake{.vmax = 2, .km = 1, .dt = 1};
    // 2 = c + 0.5 * (2c / (1 + c)) has the positive root sqrt(2).
    const auto step = solve_support_scalar(uptake, 2, real(0.5));
    EXPECT_NEAR(step.x, std::sqrt(2.0), 1e-6);
    EXPECT_NEAR(step.x + real(0.5) * step.flux, 2, 1e-6);
    EXPECT_EQ(solve_support_scalar(uptake, 0, real(0.5)).flux, 0);
}

TEST(CarrierExchange, FiniteReversibleSharedOccupancy)
{
    resident_membrane p{};
    p.capacity = 2;
    p.half = 1;
    p.competitor_half = 1;
    const auto initial = carrier_exchange_step(0, 1000, p, 0, 1, 0);
    const auto crowded = carrier_exchange_step(0, 1000, p, 0, 1, 2);
    EXPECT_NEAR(initial.flux, 1, 1e-6);
    EXPECT_NEAR(crowded.flux, 0.5, 1e-6);
    EXPECT_NEAR(carrier_exchange_step(0, 1000, p, 0, 100000, 0).flux, 2, 3e-5);
    EXPECT_EQ(carrier_exchange_step(1, 1000, p, 1, 1, 0).flux, 0);
    const auto inward = carrier_exchange_step(0, 1000, p, 1, 1, 0);
    EXPECT_NEAR(inward.x, std::sqrt(6.0) - 2, 1e-6);
    EXPECT_NEAR(inward.flux, inward.x, 1e-6);
    const auto outward = carrier_exchange_step(1, 1000, p, 1, 0, 0);
    EXPECT_LT(outward.flux, 0);
    EXPECT_NEAR(1 + outward.flux, outward.x, 1e-6);
}

TEST(CarrierExchange, NamedCarriersSolveOneConcentration)
{
    resident_membrane membrane{};
    membrane.carrier_count = 2;
    const std::array carriers{primitives::membrane_carrier{2, 1, 0, 0},
                              primitives::membrane_carrier{1, 2, 1, 1}};
    const auto solve = [&](real amount, real external, real inhibitor) {
        return primitives::multi_carrier_exchange_step(amount, 1000, membrane, carriers.data(),
            1, external, [=](unsigned int) { return inhibitor; });
    };
    for (const real inhibitor : {real(0), real(3)})
    {
        const auto step = solve(0, 1, inhibitor);
        const double x = step.x;
        const double first = 2 * (1 - x) / (2 + x);
        const double second = (1 - x) / (2 * (1 + double(inhibitor)) + 1 + x);
        EXPECT_NEAR(step.flux, first + second, 1e-6);
        EXPECT_NEAR(step.x, step.flux, 1e-6);
    }
    EXPECT_GT(solve(0, 1, 0).flux, solve(0, 1, 3).flux);
    EXPECT_EQ(solve(1, 1, 0).flux, 0);
    const auto outward = solve(1, 0, 0);
    EXPECT_GT(outward.x, 0);
    EXPECT_LT(outward.flux, 0);
    EXPECT_NEAR(outward.x, 1 + outward.flux, 1e-6);
}


TEST(MetabolicProducers, GlycolysisAgreesWithExplicitConversionsOnRealizedConsumption)
{
    using namespace PhysiCell;
    Metabolism glycolysis;
    glycolysis.membrane.push_back({.substrate = 0});
    glycolysis.uptake[0] = {};
    auto conversions = glycolysis;
    glycolysis.glycolysis = Glycolysis{0, 1, 1, 2, true, 2, .5};
    conversions.conversions = {{0, 1, 1, 2}, {0, 2, .5, 1}};
    const auto derived = metabolic_producers(glycolysis, "derived");
    const auto explicit_yields = metabolic_producers(conversions, "explicit");
    const std::array uptake{0u}, consumption{1u};
    EXPECT_TRUE(derived.at(1).accounts_for_lactate());
    EXPECT_FALSE(derived.at(2).accounts_for_lactate());
    for (auto field : {1u, 2u})
    {
        const auto a = derived.at(field).exchange(uptake, consumption);
        const auto b = explicit_yields.at(field).exchange(uptake, consumption);
        EXPECT_EQ(a.source_column, 1u);
        EXPECT_EQ(a.source_column, b.source_column);
        EXPECT_EQ(a.normal_yield, b.normal_yield);
        EXPECT_EQ(a.hypoxic_yield, b.hypoxic_yield);
        EXPECT_EQ(a.release(metabolic_flux_row{std::array<real, 2>{99, 4}.data()}, .25), field == 1 ? 5 : 2.5);
    }
    glycolysis.oxidation = Oxidation{0, 3, 4, 1, 2};
    EXPECT_THROW(metabolic_producers(glycolysis, "late"), std::invalid_argument);
    glycolysis.glycolysis.reset();
    const auto oxidation = metabolic_producers(glycolysis, "oxidation").at(4);
    EXPECT_FALSE(oxidation.accounts_for_lactate());
    EXPECT_THROW(oxidation.exchange(uptake, consumption), std::logic_error);
}

TEST(MetabolicProducers, EveryKindHasIndependentTimingAndYieldExpectations)
{
    using namespace PhysiCell;
    struct Example
    {
        Release_Kind kind;
        unsigned product;
        double yield;
        bool coupled, accounting;
    };
    constexpr std::array cases{
        Example{Release_Kind::lactate, 1, 2, false, true},
        Example{Release_Kind::acid, 2, .5, false, false},
        Example{Release_Kind::conversion, 3, 3, false, true},
        Example{Release_Kind::oxidation, 4, 4, true, false},
    };
    static_assert(cases.size() == producer_traits.size());
    static_assert([&] {
        for (unsigned i = 0; i < cases.size(); ++i)
            if (cases[i].kind != producer_traits[i].kind) return false;
        return true;
    }());
    Metabolism model;
    EXPECT_TRUE(metabolic_producers(model, "disabled").empty());
    model.glycolysis = Glycolysis{0, 1, 2, 2, true, 2, .25};
    model.conversions = {{0, 3, 3, 3}};
    model.oxidation = Oxidation{5, 6, 4, 1, 4};
    const std::array<real, 2> rates{8, 2};
    const metabolic_flux_row row{rates.data()};
    EXPECT_EQ(Metabolic_Producer::disabled().release(row, 1), 0);
    for (bool membrane : {false, true})
    {
        if (membrane) model.membrane.push_back({.substrate = 0});
        const auto producers = metabolic_producers(model, "test");
        ASSERT_EQ(producers.size(), cases.size());
        EXPECT_FALSE(producers.contains(6));
        for (const auto& example : cases)
        {
            const auto& producer = producers.at(example.product);
            EXPECT_EQ(producer.kind, example.kind);
            EXPECT_EQ(producer.yield, example.yield);
            EXPECT_EQ(producer.coupled(), example.coupled);
            EXPECT_EQ(producer.accounts_for_lactate(), example.accounting);
            if (example.coupled)
                EXPECT_THROW(producer.exchange({}, {}), std::logic_error);
            else
            {
                EXPECT_THROW(producer.exchange({}, {}), std::invalid_argument);
                const auto packed = producer.exchange(std::array{0u}, std::array{1u});
                EXPECT_EQ(packed.release(row, 0), (membrane ? 2 : 8) * example.yield);
            }
            auto conflict = model;
            conflict.conversions.push_back({0, example.product, 1, 1});
            EXPECT_THROW(metabolic_producers(conflict, "duplicate"), std::invalid_argument);
            std::reverse(conflict.conversions.begin(), conflict.conversions.end());
            EXPECT_THROW(metabolic_producers(conflict, "duplicate"), std::invalid_argument);
        }
    }
}
