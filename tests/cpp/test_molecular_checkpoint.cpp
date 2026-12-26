#include "simulation/field/host/microenvironment.h"
#include "simulation/intracellular/setup/allocation.h"
#include "simulation/intracellular/setup/layout.h"
#include "simulation/cell/replication/repair/damage.h"
#include "simulation/cell/replication/repair/lesions.h"
#include "simulation/cell/fate/checkpoints/entry.h"
#include "simulation/intracellular/device/allocation.h"
#include "simulation/cell/replication/forks/progress.h"
#include "simulation/cell/fate/apoptosis/intrinsic.h"
#include "simulation/primitives/stochastic/binomial.h"
#include "simulation/cell/fate/mitosis/progression.h"
#include "simulation/mechanics/plate/extrusion.h"
#include "simulation/primitives/reactions/reversible_binding.h"
#include "simulation/mechanics/plate/footprint.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

using namespace BioFVM;

TEST(ExtracellularBinding, HandlesCoincidentRootsReversibilityAndFinitePartners)
{
    EXPECT_NEAR(BioFVM::primitives::binding_extent(2, 2, 0, 0.25, 0, 2), 1., 1e-12);
    EXPECT_DOUBLE_EQ(BioFVM::primitives::binding_extent(0, 1, 0, 8, 1, 12), 0.);
    EXPECT_NEAR(BioFVM::primitives::binding_extent(0, 0, 3, 0, std::log(2.), 1), -1.5, 1e-12);
    EXPECT_DOUBLE_EQ(BioFVM::primitives::binding_extent(1, 4, 2, 0.5, 1, 4), 0.);
    const auto half = BioFVM::primitives::binding_extent(1, 2, 0.5, 0.2, 0.1, 0.5);
    const auto rest = BioFVM::primitives::binding_extent(1 - half, 2 - half, 0.5 + half, 0.2, 0.1, 0.5);
    EXPECT_NEAR(half + rest, BioFVM::primitives::binding_extent(1, 2, 0.5, 0.2, 0.1, 1), 2e-15);
    EXPECT_NEAR(BioFVM::primitives::binding_extent(10, 2, 0, 1e4, 0, 1), 2, 1e-12);
}

TEST(Mitosis, AttachmentTurnoverAndCorrectionHaveAnExactFiniteTimeTransition)
{
    const auto empty = spindle_interval::integrate(0, 0, 0.5, 1, 1);
    EXPECT_EQ(empty.still_free, 1);
    EXPECT_NEAR(empty.still_wrong, std::exp(-1.), 1e-12);
    const auto capture = spindle_interval::integrate(2, 0, 0.25, 2, 0.5);
    EXPECT_NEAR(capture.still_free, std::exp(-1.), 1e-12);
    EXPECT_NEAR(capture.wrong_from_free, 0.25 * std::exp(-1.), 1e-12);
    const auto cycle = spindle_interval::integrate(1.5, 0.5, 0.75, 0, 2);
    EXPECT_NEAR(cycle.released, 0.25 * (1 - std::exp(-4.)), 1e-12);
    EXPECT_NEAR(cycle.wrong_from_free, (1 - cycle.still_free) * 0.75, 1e-12);
    EXPECT_NEAR(cycle.wrong_from_bound, (1 - cycle.released - std::exp(-1.)) * 0.75, 1e-12);
}

TEST(Mitosis, AFailedCleavageRetainsTheTemplateAndNondisjunctionPartitionsItOnce)
{
    mitosis_parameters p;
    p.phase = 3;
    p.reference_units = 8;
    p.nondisjunction = 1;
    p.daughter_gain = 1;
    auto m = mitotic_progression::seed(p, p.phase);
    ASSERT_TRUE(m.advance(spindle_interval::integrate(1000, 0, 0, 0, 1), 1, 1, 2, 3));
    ASSERT_TRUE(m.resolve(p, 1, 3, 3));
    EXPECT_EQ(m.outcome, mitotic_outcome::failed_cleavage);
    EXPECT_EQ(m.units, 16);
    EXPECT_FALSE(m.divides());
    m.enter(p);
    m.unattached = 0;
    m.merotelic = 1;
    ASSERT_TRUE(m.resolve(p, 1, 7, 3));
    ASSERT_TRUE(m.divides());
    mitotic_progression sister;
    const auto share = m.split(sister);
    EXPECT_EQ(m.units, 15);
    EXPECT_EQ(sister.units, 17);
    EXPECT_EQ(sister.target(p, 8), 17);
    replication_state dna{32, 16}, other;
    dna.segregate(other, share);
    EXPECT_EQ(other.incorporated, 17);
    EXPECT_EQ(dna.incorporated, 15);
    EXPECT_EQ(dna.analog_incorporated + other.analog_incorporated, 16);
}

TEST(BinomialPartition, LargePoolModeMassMatchesIndependentLogFactorials)
{
    for (const double trials : {64., 101., 70000., 1000000.})
        for (const double probability : {0.0001, 0.005, 0.25, 0.5})
        {
            const double mode = std::floor((trials + 1) * probability);
            if (mode < 32 || trials - mode < 32) continue;
            const auto log_mass = std::lgamma(trials + 1) - std::lgamma(mode + 1) -
                std::lgamma(trials - mode + 1) + mode * std::log(probability) +
                (trials - mode) * std::log1p(-probability);
            EXPECT_NEAR(primitives::binomial_normalizer(mode, trials, probability) * std::exp(log_mass), 1., 1e-8);
        }
}

TEST(BinomialPartition, SamplesRareCountsAndComplementaryProbabilities)
{
    constexpr std::uint64_t samples = 30000;
    double sum = 0, squares = 0;
    for (std::uint64_t i = 0; i < samples; ++i)
    {
        const auto value = cell_binomial(100, real(0.01), 17, 3, static_cast<gpu_cell_id>(i), 52, 7);
        sum += value;
        squares += static_cast<double>(value) * value;
        EXPECT_EQ(cell_binomial(20, real(0.75), 19, 5, static_cast<gpu_cell_id>(i), 53, 11),
                  20 - cell_binomial(20, real(0.25), 19, 5, static_cast<gpu_cell_id>(i), 53, 11));
    }
    const double mean = sum / samples;
    const double variance = squares / samples - mean * mean;
    EXPECT_NEAR(mean, 1.0, 0.04);
    EXPECT_NEAR(variance, 0.99, 0.08);
    sum = squares = 0;
    for (std::uint64_t i = 0; i < samples; ++i)
    {
        const auto value = cell_binomial(20, real(0.5), 31, 4, static_cast<gpu_cell_id>(i), 54, 13);
        sum += value;
        squares += static_cast<double>(value) * value;
    }
    const double partition_mean = sum / samples;
    const double partition_variance = squares / samples - partition_mean * partition_mean;
    EXPECT_NEAR(partition_mean, 10.0, 0.07);
    EXPECT_NEAR(partition_variance, 5.0, 0.2);
    EXPECT_EQ(cell_binomial(10, 0, 17, 3, 1, 52, 7), 0);
    EXPECT_EQ(cell_binomial(10, 1, 17, 3, 1, 52, 7), 10);
}

TEST(MolecularCheckpoint, ActiveConcentrationSeparatesRestRecoveryAndCommitment)
{
    checkpoint_parameters p{.pause = 1, .resume = 2, .commit = 3, .molecular = true};
    auto gate = molecular_checkpoint::seed(p, 1, 1000);
    EXPECT_TRUE(gate.quiescent);
    EXPECT_EQ(gate.observe(p, 3, 2000), entry_decision::wait);
    EXPECT_TRUE(gate.quiescent);
    EXPECT_EQ(gate.observe(p, 4, 2000), entry_decision::wait);
    EXPECT_FALSE(gate.quiescent);
    EXPECT_EQ(gate.observe(p, 3, 2000), entry_decision::wait);
    EXPECT_FALSE(gate.quiescent);
    EXPECT_EQ(gate.observe(p, 2, 2000), entry_decision::wait);
    EXPECT_TRUE(gate.quiescent);
    EXPECT_EQ(gate.observe(p, 6, 2000), entry_decision::commit);
    EXPECT_FALSE(gate.quiescent);
    p.molecular = false;
    EXPECT_EQ(gate.observe(p, 3, 1000), entry_decision::clock);
}

TEST(DNADamage, RepairsContinuousProductionAndPartitionsOnlyTheResidual)
{
    const dna_damage_parameters p{.induction = 8, .repair = 2, .daughter_fraction = real(0.25)};
    dna_damage_state whole{10}, refined{10};
    whole.advance(p, {}, real(0.5), real(0.5), 1);
    for (int i = 0; i < 4; ++i)
        refined.advance(p, {}, real(0.5), real(0.5), real(0.25));
    EXPECT_NEAR(whole.lesions, 4 + 6 * std::exp(-1.0), 1e-6);
    EXPECT_NEAR(whole.lesions, refined.lesions, 2e-6);
    const auto before = whole.lesions;
    const auto daughter = whole.split(p.daughter_fraction);
    EXPECT_EQ(daughter.lesions, before / 4);
    EXPECT_NEAR(whole.lesions + daughter.lesions, before, 1e-6);
}

TEST(DNADamage, UsesActualWithdrawalsAndStopsAtTheLastReplicationSite)
{
    const replication_parameters p{.target = 1, .rate = 8, .analog_weight = 1};
    real nucleotide = 3, analog = 1;
    replication_state state;
    replication_withdrawals step;
    const auto dna = state.synthesize(p, nucleotide, &analog, 1, step);
    EXPECT_EQ(state.progress, 1);
    EXPECT_EQ(nucleotide + dna.synthesized, 3);
    EXPECT_NEAR(analog + dna.analog, 1, 1e-6);
    EXPECT_NEAR(dna.analog, 1.0 / 3, 1e-6);
    EXPECT_NEAR(dna.shortage, 0, 1e-6);
    const dna_damage_parameters yields{.synthesis_yield = 2, .analog_yield = 3, .shortage_yield = 5};
    dna_damage_state damage;
    damage.advance(yields, dna, 1, 1, 1);
    EXPECT_NEAR(damage.lesions, 3, 1e-5);
    state.start_round();
    nucleotide = real(0.25);
    step = {};
    const auto limited = state.synthesize(p, nucleotide, nullptr, real(0.125), step);
    EXPECT_EQ(limited.shortage, real(0.75));
    damage.advance(yields, limited, 1, 1, real(0.125));
    EXPECT_NEAR(damage.lesions, 7.25, 1e-5);
}

TEST(DNADamage, FineSubstepsPreserveFreePlusIncorporatedAndAddNoShortageStress)
{
    const replication_parameters p{.target = 10, .rate = real(0.025), .shortage_stress = 5};
    for (const int count : {1, 8, 64})
    {
        replication_state state;
        real pool = 24;
        for (int t = 0; t < 402 && state.progress < p.target; ++t)
        {
            replication_withdrawals step;
            for (int i = 0; i < count && state.progress < p.target; ++i)
            {
                const real dt = real(1) / count;
                const auto dna = state.synthesize(p, pool, nullptr, dt, step);
                ASSERT_TRUE(state.advance_stress(p, dna, dt));
            }
            EXPECT_NEAR(pool + state.incorporated, 24, 2e-6);
        }
        EXPECT_EQ(state.progress, 10);
        EXPECT_EQ(state.stress, 0);
    }
}

TEST(Replication, BathClockCannotDiscardSmallPoolDebitsOrReplaceMissingSupply)
{
    const replication_parameters p{.target = real(0.01), .rate = real(0.002)};
    for (const auto subdivisions : {1, 2, 4, 8, 16})
        for (const real initial : {real(1), real(0.00999)})
        {
            replication_state state;
            replication_roundoff carry{};
            auto pool = initial;
            for (int minute = 0; minute < 5; ++minute)
            {
                ASSERT_TRUE(state.blocks_exit(p));
                replication_withdrawals step{carry};
                for (int i = 0; i < subdivisions && state.blocks_exit(p); ++i)
                {
                    const auto actual = state.synthesize(p, pool, nullptr, real(1) / subdivisions, step);
                    if (initial > p.target)
                        EXPECT_EQ(actual.shortage, 0);
                }
                carry = step;
                EXPECT_NEAR(pool + state.incorporated, initial, 2 * std::numeric_limits<real>::epsilon());
            }
            EXPECT_EQ(state.blocks_exit(p), initial < p.target) << subdivisions << " " << double(state.progress);
            if (initial < p.target) EXPECT_EQ(pool, 0);
        }
}

TEST(ReactionKinetics, RespondsToLocalFieldPressureDamageAndPhaseBeforeBinding)
{
    const std::array<real, 2> amounts{2, 4};
    const std::array<real, 4> field{0, 0, 0, 3};
    const std::array<chemical_term, 2> terms{{{0, 1}, {1, 1}}};
    reaction_inputs input{amounts.data(), real(0.5), field.data() + 1, 2, 4, 2, 1, 9};
    const std::array<chemical_regulator, 5> factors{{
        {regulator_source::species, true, 1, 2, 2},
        {regulator_source::substrate, true, 1, 3, 1},
        {regulator_source::pressure, false, 0, 2, 2},
        {regulator_source::dna_damage, true, 0, 2, 1},
        {regulator_source::replication_stress, false, 0, 1, 1},
    }};
    const chemical_reaction binding{.first = 0, .inhibitor = no_chemical_index,
        .law = chemical_rate::mass_action, .rate = 10, .phase = 9, .regulators = {0, 5}};
    // Unregulated extent is 20 fmol. Four factors halve it and pressure divides it by five.
    EXPECT_NEAR(input.request(binding, terms.data(), factors.data(), real(0.5)), 0.25, 1e-7);
    input.phase = 8;
    EXPECT_EQ(input.request(binding, terms.data(), factors.data(), 1), 0);
    input.phase = 9;
    input.voxel = field.data();
    EXPECT_EQ(input.request(binding, terms.data(), factors.data(), 1), 0);
}

TEST(OriginLicensing, LoadedSitesLimitBothInitiationAndSubsequentFiring)
{
    const origin_licensing loading{0, 1, real(molecules_per_fmol / 2), 0};
    real free = 2, bound = real(6 / molecules_per_fmol);
    const auto licensed = loading.available(bound, 20);
    EXPECT_NEAR(licensed, 3, 1e-6);
    EXPECT_EQ(loading.available(bound, 2), 2);
    replication_forks sites;
    sites.arm(0.5);
    EXPECT_FALSE(sites.initiate(0, 1, 1, 0));
    EXPECT_TRUE(sites.initiate(licensed, 1, 1, 1));
    const fork_parameters f{.origins = 20, .fmol_per_bp = real(0.125), .speed = 1};
    const replication_parameters r{.target = 100};
    replication_state dna;
    replication_withdrawals step;
    real pool = 10;
    sites.elongate(f, r, dna, pool, nullptr, licensed, 100, 1, 1, step);
    EXPECT_NEAR(sites.fired, 3, 1e-6);
    EXPECT_NEAR(sites.active, 6, 1e-6);
    free = bound;
    loading.unload(free, bound);
    EXPECT_NEAR(free * real(molecules_per_fmol), 12, 1e-5);
    EXPECT_EQ(bound, 0);
}

TEST(OriginFiring, AlternativeRoutesCanInitiateIndependentlyWithoutCreatingDNA)
{
    const std::array<real, 3> pools{1, 2, 0};
    fork_parameters p{.entry = 0, .licensing = 0, .early = 1, .late = 2, .origins = 10,
                      .phosphorylate = 2, .early_rate = 1, .late_rate = 3};
    replication_forks sites;
    const auto rate = sites.firing_rate(p, pools.data(), 1, 1);
    EXPECT_NEAR(sites.phosphorylated, 1 - std::exp(-2.0), 1e-6);
    sites.arm(0.5);
    EXPECT_TRUE(sites.initiate(p.origins, rate, 1, 5));
    EXPECT_NEAR(sites.firing_time, 5 + std::log(2.0) / (10 * rate), 1e-7);
    EXPECT_EQ(sites.fired, 1);
    EXPECT_EQ(sites.active, 2);
    EXPECT_FALSE(sites.initiate(p.origins, rate, 1, 6));
    EXPECT_EQ(sites.synthesis_time, -1);
    const std::array<real, 3> alternative{0, 2, 1};
    replication_forks late;
    EXPECT_EQ(late.firing_rate(p, alternative.data(), 1, 1), 3);
    p.late = no_chemical_index;
    EXPECT_EQ(late.firing_rate(p, alternative.data(), 1, 1), 0);
    EXPECT_FALSE(late.initiate(p.origins, 0, 1, 5));
}

TEST(ReplicationForks, OccupiedFactorsLimitStartsUntilActualIncorporation)
{
    const replication_parameters r{.target = 64};
    const fork_parameters f{.origins = 8, .fmol_per_bp = 1, .speed = 1, .max_concurrent_forks = 4};
    replication_forks forks{.fired = 1, .stalled = 2};
    replication_state dna;
    replication_withdrawals step;
    real pool = 0;
    forks.elongate(f, r, dna, pool, nullptr, f.origins, 100, 1, 0, step);
    EXPECT_EQ(forks.fired, 2);
    EXPECT_EQ(forks.active + forks.stalled, 4);
    EXPECT_EQ(forks.completed, 0);
    pool = 8;
    forks.elongate(f, r, dna, pool, nullptr, f.origins, 100, 1, 1, step);
    EXPECT_EQ(forks.completed, real(0.5));
    EXPECT_EQ(forks.fired, 2);
    forks.elongate(f, r, dna, pool, nullptr, f.origins, 100, 1, 2, step);
    EXPECT_EQ(forks.fired, real(2.25));
    EXPECT_EQ(forks.active + forks.stalled + forks.completed, 2 * forks.fired);
    EXPECT_EQ(dna.progress + pool, 8);
}

TEST(ReplicationForks, OccupiedFrontsFinishWhenNoMoreOriginsFire)
{
    const replication_parameters r{.target = 64};
    const fork_parameters f{.origins = 8, .initial_fired = 2, .fmol_per_bp = 1,
                            .speed = 1, .max_concurrent_forks = 4};
    auto forks = replication_forks::seed(f, true);
    replication_state dna;
    real pool = r.target;
    // Four moving forks each copy one unit per minute. There are no new
    // starts, stalls or shortages. The original four must copy all 64.
    for (int minute = 0; minute < 16; ++minute)
    {
        replication_withdrawals step;
        ASSERT_TRUE(forks.blocks_exit(f, r, dna));
        forks.elongate(f, r, dna, pool, nullptr, f.origins, 0, 1, minute, step);
        EXPECT_EQ(forks.fired, 2);
        EXPECT_EQ(forks.active + forks.completed, 4);
        EXPECT_EQ(dna.progress + pool, 64);
    }
    EXPECT_FALSE(forks.blocks_exit(f, r, dna));
    EXPECT_EQ(forks.completed, 4);
    EXPECT_EQ(dna.incorporated, r.target);
    EXPECT_EQ(pool, 0);
}

TEST(ReplicationForks, FiniteCapacityFinishesUnderTimestepRefinement)
{
    const replication_parameters r{.target = real(6e9 * 0.41 / molecules_per_fmol)};
    const fork_parameters f{.origins = 25000, .initial_fired = 1, .fmol_per_bp = real(0.41 / molecules_per_fmol),
                            .speed = 1200, .max_concurrent_forks = 12000};
    // A synthetic, drug-free round with constant firing and excess free
    // substrate. Holding the pool at a different scale must not set S exit.
    for (const real initial : {5, 20, 50})
    {
        double reference = 0;
        for (const int substeps : {1, 4, 8, 16})
        {
            SCOPED_TRACE(::testing::Message() << "pool " << initial << " substeps " << substeps);
            auto forks = replication_forks::seed(f, true);
            replication_state dna;
            real pool = initial;
            const real dt = real(1) / substeps;
            int steps = 0;
            // One upper bound in the absence of stalls is the time to fill
            // capacity plus the time to copy the entire template at capacity.
            const auto fill = -std::log1p(-f.max_concurrent_forks / (2. * f.origins)) / 0.012;
            const auto copying = r.target / (f.fmol_per_bp * f.speed * f.max_concurrent_forks);
            while (forks.blocks_exit(f, r, dna) && steps * dt <= fill + copying + 2)
            {
                replication_withdrawals step;
                for (int sub = 0; sub < substeps && forks.blocks_exit(f, r, dna); ++sub)
                {
                    forks.elongate(f, r, dna, pool, nullptr, f.origins, real(0.012), dt, steps * dt, step);
                    ++steps;
                    ASSERT_LE(forks.active + forks.stalled, f.max_concurrent_forks);
                }
            }
            ASSERT_FALSE(forks.blocks_exit(f, r, dna));
            EXPECT_GE(steps * dt, copying - dt);
            if (reference == 0)
                reference = steps * dt;
            EXPECT_NEAR(steps * dt, reference, 1);
            EXPECT_NEAR(forks.completed, 2 * forks.fired, 0.01);
            EXPECT_NEAR(initial - pool, r.target, 3e-5);
            EXPECT_NEAR(dna.incorporated, r.target, 3e-5);
        }
    }
}

TEST(ReplicationForks, TheScarcestBaseLimitsBothNormalAndAnalogSites)
{
    const replication_parameters r{.target = 2, .analog_weight = 1};
    const fork_parameters f{.origins = 1, .initial_fired = 1, .fmol_per_bp = real(0.5), .speed = 2};
    auto forks = replication_forks::seed(f, true);
    replication_state dna;
    // Each unit of C sites needs one G and two each of A and T.
    std::array<real, 3> extra{0, 2, 4}, closing{};
    const std::array<chemical_term, 3> terms{{{1, 2}, {2, 4}, {0, 4}}};
    replication_withdrawals step;
    step.additional = {terms.data(), extra.data(), closing.data(), 3, r.target};
    real normal = 3, analog = 1;
    const auto extend = [&](double time) {
        return forks.elongate(f, r, dna, normal, &analog, 1, 0, 1, time, step);
    };
    EXPECT_EQ(extend(0).shortage, 2);
    EXPECT_EQ(forks.synthesis_time, -1);
    EXPECT_EQ(normal, 3);
    EXPECT_EQ(analog, 1);
    EXPECT_EQ(extra[1], 2);
    extra[0] = 2;
    const auto partial = extend(1);
    EXPECT_EQ(partial.shortage, 1);
    EXPECT_EQ(partial.synthesized, real(0.75));
    EXPECT_EQ(partial.analog, real(0.25));
    EXPECT_EQ(dna.progress, 1);
    EXPECT_TRUE(forks.blocks_exit(f, r, dna));
    EXPECT_EQ(extra[0], 0);
    EXPECT_EQ(extra[1], 1);
    EXPECT_EQ(extra[2], 2);
    extra[0] = 2;
    EXPECT_EQ(extend(2).shortage, 0);
    EXPECT_FALSE(forks.blocks_exit(f, r, dna));
    for (auto remaining : extra)
        EXPECT_EQ(remaining, 0);
    EXPECT_EQ(normal + dna.incorporated, 3);
    EXPECT_EQ(analog + dna.analog_incorporated, 1);
    EXPECT_EQ(dna.progress, 2);
}

TEST(ReplicationForks, DormantStartsShareLicenseAndFactorBudgetsWithoutRepairingOldForks)
{
    const replication_parameters r{.target = 20};
    fork_parameters f{.origins = 8, .fmol_per_bp = 1, .speed = 1, .max_concurrent_forks = 4,
                      .dormant_origins = {.kinase = 0, .sites_per_stalled_fork = 2}};
    for (const real licensed : {real(1), real(2), real(8)})
    {
        replication_forks forks{.fired = 1, .stalled = 2};
        replication_state dna;
        replication_withdrawals step;
        real pool = 20, dormant = 0;
        const auto copy = [&](real rate) {
            return forks.elongate(f, r, dna, pool, nullptr, licensed, 0, 1, 0, step, {}, nullptr, {},
                                   {rate, &dormant}).synthesized;
        };
        EXPECT_EQ(copy(0), 0);
        const real expected = licensed == 1 ? 0 : licensed == 2 ? real(0.5) : 1;
        EXPECT_NEAR(copy(real(std::log(2.0))), 2 * expected, 1e-6);
        EXPECT_NEAR(dormant, expected, 1e-6);
        EXPECT_NEAR(forks.fired, 1 + expected, 1e-6);
        EXPECT_EQ(forks.stalled, 2);
        EXPECT_EQ(forks.restarted, 0);
        EXPECT_EQ(pool + dna.incorporated, 20);
        EXPECT_LE(forks.active + forks.stalled, 4);
    }
}

TEST(ReplicationForks, StalledForksWaitForRecoveryAndCanCollapseIndependently)
{
    const replication_parameters r{.target = 20};
    const fork_parameters f{.origins = 1, .fmol_per_bp = 1, .speed = 1,
                            .restart = real(std::log(2.0)), .collapse = real(std::log(2.0)), .bp_per_collapse = 2};
    replication_forks paused{.fired = 1, .stalled = 2};
    auto damaged = paused;
    replication_state dna, damaged_dna;
    replication_withdrawals step, damaged_step;
    real pool = 20, damaged_pool = 20;
    const auto capture = paused.elongate(f, r, dna, pool, nullptr, 1, 0, 1, 0, step, {0, 0});
    EXPECT_EQ(paused.stalled, 2);
    EXPECT_EQ(capture.synthesized, 0);
    EXPECT_EQ(capture.collapsed, 0);
    paused.elongate(f, r, dna, pool, nullptr, 1, 0, 1, 1, step, {1, 0});
    EXPECT_NEAR(paused.restarted, 1, 1e-6);
    EXPECT_EQ(paused.fired, 1);
    const auto resumed = paused.elongate(f, r, dna, pool, nullptr, 1, 0, 1, 2, step, {0, 0});
    EXPECT_NEAR(resumed.synthesized, 1, 1e-6);
    EXPECT_EQ(paused.unresolved_bp, 0);

    const auto broke = damaged.elongate(f, r, damaged_dna, damaged_pool, nullptr, 1, 0, 1, 0,
                                       damaged_step, {0, 1});
    EXPECT_NEAR(broke.collapsed, 1, 1e-6);
    EXPECT_NEAR(damaged.unresolved_bp, 2, 1e-6);
    EXPECT_EQ(damaged.restarted, 0);
    EXPECT_EQ(damaged_pool, 20);
}

TEST(ReplicationForks, ExcisionChargesEvenSubUlpDebitsAcrossDiffusionSteps)
{
    const fork_recovery_parameters p{.enabled = true, .analog_repair = real(0.001)};
    for (const int steps : {4000, 8000, 16000})
        for (const real initial : {real(0), real(50 / molecules_per_fmol), real(3)})
        {
            fork_recovery_state f{.analog_blocked = 5000};
            replication_state dna{.analog_incorporated = real(5000 / molecules_per_fmol)};
            real pool = initial, product = 0;
            double repairs = 0;
            for (int i = 0; i < steps; ++i)
            {
                f.residual.refresh(pool, product);
                repairs += f.recover(p, {&product}, 1, real(1000.) / steps, dna, pool).restarted;
            }
            const auto& low = f.residual;
            const auto expected = std::min(initial * molecules_per_fmol, 5000 * -std::expm1(-1.));
            for (double n : {repairs, (double(initial) - pool - low.nucleotide) * molecules_per_fmol,
                              (double(product) + low.product) * molecules_per_fmol,
                              (double(dna.incorporated) + low.incorporated) * molecules_per_fmol,
                              5000 - (double(dna.analog_incorporated) + low.analog) * molecules_per_fmol})
                EXPECT_NEAR(n, expected, 0.05);
            auto copy = f;
            copy.finish();
            const auto daughter = copy.residual.split(real(0.5), real(0.5));
            EXPECT_EQ(daughter.nucleotide + copy.residual.nucleotide, low.nucleotide);
        }
}

TEST(ReplicationForks, RefeedingRestartsIntactForksWhileAnalogRequiresExcision)
{
    const auto base = real(1 / molecules_per_fmol);
    const auto half = real(std::log(2.0));
    const fork_parameters f{.origins = 3, .initial_fired = 2, .fmol_per_bp = base, .speed = 2,
        .stall_per_analog = 1, .restart = 1, .max_concurrent_forks = 4,
        .recovery = {.enabled = true, .shortage_restart = half, .analog_repair = half}};
    const replication_parameters r{.target = 100 * base, .analog_weight = 1};
    replication_state dna;
    auto forks = replication_forks::seed(f, true);
    fork_recovery_state recovery;
    real natural = 0, analog = 2 * base, excised = 0;
    replication_withdrawals step;
    const auto advance = [&](real repair_activity, real firing = 0) {
        step = {};
        return forks.elongate(f, r, dna, natural, &analog, f.origins, firing, 1, 0, step, {},
                              &recovery, {&excised, repair_activity});
    };
    advance(0);
    EXPECT_EQ(analog, 0);
    ASSERT_GT(recovery.shortage, 0);
    ASSERT_GT(recovery.analog_blocked, 0);
    const auto blocked = recovery.analog_blocked;
    const auto starved = recovery.shortage;
    natural = 40 * base;
    advance(0, 100);
    EXPECT_EQ(forks.fired, 2);  // Stalled forks still occupy the limiting factors.
    EXPECT_NEAR(recovery.shortage, starved / 2, 1e-5);
    EXPECT_EQ(recovery.analog_blocked, blocked);
    EXPECT_EQ(excised, 0);
    const auto debit_before = natural;
    const auto next = advance(1);
    EXPECT_NEAR(recovery.analog_blocked, blocked / 2, 1e-5);
    EXPECT_NEAR(excised / base, blocked / 2, 1e-5);
    EXPECT_NEAR((natural + next.synthesized + excised) / base, debit_before / base, 1e-4);
    EXPECT_NEAR((dna.analog_incorporated + excised) / base, 2, 1e-5);
    EXPECT_NEAR(natural / base + dna.incorporated / base, 40, 1e-4);
}

TEST(ReplicationForks, PersistentNucleotideDepletionCanCollapseAStarvedFork)
{
    const fork_parameters f{.origins = 1, .initial_fired = 1, .fmol_per_bp = 1, .speed = 1,
        .bp_per_collapse = 4, .recovery = {.enabled = true, .shortage_restart = 1,
                                         .shortage_collapse = real(std::log(2.0))}};
    const replication_parameters r{.target = 20};
    auto forks = replication_forks::seed(f, true);
    fork_recovery_state recovery;
    replication_state dna;
    replication_withdrawals step;
    real nucleotide = 0;
    forks.elongate(f, r, dna, nucleotide, nullptr, 1, 0, 1, 0, step, {}, &recovery);
    EXPECT_EQ(recovery.shortage, 2);
    EXPECT_EQ(forks.collapsed, 0);
    const auto effect = forks.elongate(f, r, dna, nucleotide, nullptr, 1, 0, 1, 1, step, {}, &recovery);
    EXPECT_NEAR(effect.collapsed, 1, 1e-6);
    EXPECT_NEAR(forks.unresolved_bp, 4, 1e-6);
    EXPECT_EQ(forks.restarted, 0);
    EXPECT_EQ(dna.incorporated, 0);
}

TEST(ReplicationForks, AnalogCollapseLeavesTheDrugInDNAAndInheritsTheGap)
{
    const fork_parameters p{.origins = 1, .fmol_per_bp = 1, .speed = 1, .bp_per_collapse = 4,
        .daughter_fraction = real(0.25), .recovery = {.enabled = true, .analog_collapse = real(std::log(2.0))}};
    const replication_parameters r{.target = 20};
    replication_forks forks{.fired = 1, .stalled = 2};
    fork_recovery_state recovery{.analog_blocked = 2};
    replication_state dna{.analog_incorporated = real(2 / molecules_per_fmol)};
    real nucleotide = 20, excised = 0;
    replication_withdrawals step;
    const auto change = forks.elongate(p, r, dna, nucleotide, nullptr, 1, 0, 1, 0, step, {}, &recovery, {&excised});
    EXPECT_NEAR(change.collapsed, 1, 1e-6);
    EXPECT_NEAR(recovery.analog_blocked, 1, 1e-6);
    EXPECT_EQ(forks.restarted, 0);
    EXPECT_EQ(excised, 0);
    EXPECT_EQ(dna.analog_incorporated, real(2 / molecules_per_fmol));
    const auto sister = forks.split(p, false);
    EXPECT_NEAR(forks.inherited_bp + sister.inherited_bp, 4, 1e-6);
    EXPECT_EQ(forks.stalled, 0);
    EXPECT_EQ(sister.stalled, 0);
}

TEST(ReplicationForks, ExactTemplateSupplyFinishesAndARealDeficitPersists)
{
    constexpr double pairs = 6e9;
    const real purine = real(pairs * 0.59 / molecules_per_fmol);
    const replication_parameters r{.target = real(pairs * 0.41 / molecules_per_fmol)};
    const fork_parameters f{.origins = 25000, .initial_fired = 1, .fmol_per_bp = real(0.41 / molecules_per_fmol),
                            .speed = 1200, .max_concurrent_forks = 12000};
    const std::array<chemical_term, 3> terms{{{0, purine}, {1, purine}, {2, r.target}}};
    for (const auto supply : {real(0.5), real(0.99999), real(1), real(4)})
        for (const int substeps : {1, 4, 32})
        {
            SCOPED_TRACE(::testing::Message() << "supply " << supply << " substeps " << substeps);
            real primary = supply == 1 ? r.target : 2 * r.target;
            const real start = primary;
            std::array<real, 3> pools{purine * supply, 2 * purine, 2 * r.target}, closing{};
            auto forks = replication_forks::seed(f, true);
            replication_state dna;
            const real dt = real(1) / substeps;
            for (int minute = 0; minute < 450 && forks.blocks_exit(f, r, dna); ++minute)
            {
                replication_withdrawals step;
                step.additional = {terms.data(), pools.data(), closing.data(), 3, r.target};
                for (int k = 0; k < substeps && forks.blocks_exit(f, r, dna); ++k)
                    forks.elongate(f, r, dna, primary, nullptr, f.origins, real(0.012), dt, minute + k * dt, step);
            }
            EXPECT_EQ(forks.blocks_exit(f, r, dna), supply < 1);
            const auto fraction = dna.progress / r.target;
            EXPECT_NEAR(fraction, std::min(real(1), supply), 2e-6);
            EXPECT_NEAR(primary + dna.incorporated, start, 1e-5);
            EXPECT_NEAR(pools[0] + fraction * purine, supply * purine, 1e-5);
            EXPECT_NEAR(pools[1] + fraction * purine, 2 * purine, 1e-5);
            EXPECT_NEAR(pools[2] + dna.progress, 2 * r.target, 1e-5);
        }
}

TEST(ReplicationForks, InheritedGapsUseTheSameBasesAndDoNotSpendWithoutPayment)
{
    const fork_parameters f{.fmol_per_bp = real(0.25), .fill_speed = 8};
    replication_forks forks{.inherited_bp = 8};
    replication_state dna;
    real primary = 2, other = std::numeric_limits<real>::max(), closing = 0;
    const chemical_term term{0, 1};
    replication_withdrawals step;
    step.additional = {&term, &other, &closing, 1, 2};
    forks.fill_gaps(f, dna, primary, 1, step);
    EXPECT_EQ(primary, 2);
    EXPECT_EQ(forks.repaired_bp, 0);
    other = real(0.25);
    forks.fill_gaps(f, dna, primary, 1, step);
    EXPECT_EQ(other, 0);
    EXPECT_EQ(primary, real(1.5));
    EXPECT_EQ(forks.inherited_bp, 6);
    EXPECT_EQ(forks.repaired_bp, 2);
    EXPECT_EQ(dna.progress, 0);
    other = real(0.75);
    forks.fill_gaps(f, dna, primary, 1, step);
    EXPECT_EQ(forks.inherited_bp, 0);
    EXPECT_EQ(forks.repaired_bp, 8);
    EXPECT_EQ(primary, 0);
    EXPECT_EQ(other, 0);
    EXPECT_EQ(dna.incorporated, 2);
}

TEST(ReplicationForks, IdenticalIncorporationCanHaveDifferentRecoveryAfterWashout)
{
    const replication_parameters r{.target = 20, .analog_weight = 1};
    fork_parameters p{.origins = 2, .initial_fired = 1, .fmol_per_bp = real(0.125),
                      .speed = 4, .stall_per_analog = 1};
    for (const bool recovers : {false, true})
    {
        auto forks = replication_forks::seed(p, true);
        replication_state state;
        replication_withdrawals step;
        real nucleotide = 3, analog = 1;
        const auto pulse = forks.elongate(p, r, state, nucleotide, &analog, p.origins, 0, 1, 0, step);
        EXPECT_EQ(pulse.analog, real(0.25));
        EXPECT_EQ(state.progress, 1);
        EXPECT_EQ(forks.stalled, 2);
        EXPECT_EQ(forks.active, 0);
        EXPECT_EQ(analog + state.analog_incorporated, 1);
        EXPECT_EQ(nucleotide + state.incorporated, 3);
        p.restart = recovers ? real(std::log(2.0)) : 0;
        forks.elongate(p, r, state, nucleotide, nullptr, p.origins, 0, 1, 1, step);
        EXPECT_EQ(state.progress, 1);
        EXPECT_NEAR(forks.restarted, recovers ? 1 : 0, 1e-6);
        EXPECT_EQ(forks.fired, 1);
        forks.elongate(p, r, state, nucleotide, nullptr, p.origins, real(std::log(2.0)), 1, 2, step);
        EXPECT_NEAR(forks.fired, 1.5, 1e-6);
        EXPECT_NEAR(forks.active + forks.stalled, 3, 1e-6);
        EXPECT_NEAR(state.progress, recovers ? 2 : 1.5, 1e-6);
        EXPECT_NEAR(state.progress, state.incorporated + state.analog_incorporated, 1e-6);
    }
}

TEST(ReplicationForks, CarryoverCannotCreditUncopiedDNAAndBothDaughtersRetainIt)
{
    fork_parameters p{.origins = 1, .fmol_per_bp = real(0.25), .speed = 5, .collapse = 100,
                      .bp_per_collapse = 10, .fill_speed = 4, .daughter_fraction = real(0.25)};
    const replication_parameters r{.target = 4};
    for (bool reverse : {false, true})
    {
        replication_forks sites{.fired = 1, .stalled = 2};
        replication_state state;
        replication_withdrawals step;
        real pool = 1;
        EXPECT_TRUE(sites.blocks_exit(p, r, state));
        const auto delta = sites.elongate(p, r, state, pool, nullptr, p.origins, 0, 1, 0, step);
        EXPECT_EQ(delta.collapsed, 2);
        EXPECT_EQ(pool, 1);
        EXPECT_EQ(state.incorporated, 0);
        EXPECT_EQ(sites.unresolved_bp, 16);
        EXPECT_FALSE(sites.blocks_exit(p, r, state));
        const auto sister = sites.split(p, reverse);
        EXPECT_EQ(sister.inherited_bp + sites.inherited_bp, 16);
        EXPECT_EQ(sister.inherited_bp, reverse ? 12 : 4);
        EXPECT_FALSE(sites.initiate(p.origins, 100, 1, 1));
        sites.fill_gaps(p, state, pool, 1, step);
        EXPECT_EQ(sites.repaired_bp, 4);
        EXPECT_EQ(sites.inherited_bp + sites.repaired_bp + sister.inherited_bp, 16);
        EXPECT_EQ(pool, 0);
        EXPECT_EQ(state.incorporated, 1);
        EXPECT_EQ(state.progress, 0);
        sites.fill_gaps(p, state, pool, 1, step);
        EXPECT_EQ(sites.repaired_bp, 4);
    }
}

TEST(ReplicationForks, TinyUnrepresentableWithdrawalNeverCompletesARound)
{
    replication_state state;
    replication_withdrawals step;
    real pool = real(1e20);
    const replication_parameters p{.target = 1, .rate = 1};
    const auto delta = state.synthesize(p, pool, nullptr, 1, step);
    EXPECT_EQ(delta.synthesized, 0);
    EXPECT_TRUE(state.blocks_exit(p));

    const fork_parameters f{.origins = 2, .initial_fired = 1, .fmol_per_bp = 1, .speed = 1,
                            .max_concurrent_forks = 2};
    auto sites = replication_forks::seed(f, true);
    replication_withdrawals withdrawals;
    sites.elongate(f, p, state, pool, nullptr, f.origins, 1, 1, 0, withdrawals);
    EXPECT_TRUE(sites.blocks_exit(f, p, state));
    EXPECT_EQ(state.incorporated, 0);
    EXPECT_EQ(state.progress, 0);
    EXPECT_EQ(sites.completed, 0);
    pool = real(0.5);
    withdrawals = {};
    sites.elongate(f, p, state, pool, nullptr, f.origins, 1, 1, 1, withdrawals);
    EXPECT_TRUE(sites.blocks_exit(f, p, state));
    EXPECT_EQ(state.progress, real(0.5));
    EXPECT_EQ(state.incorporated, real(0.5));
}

TEST(IntrinsicApoptosis, PoreReleaseReequilibratesWithoutDuplicatingCytochrome)
{
    apoptosis_parameters p{.pore = 0, .mitochondrial_c = 1, .cytosolic_c = 2, .apaf = 3, .loaded_apaf = 4,
                           .pro9 = 5, .active9 = 6, .pro3 = 7, .active3 = 8,
                           .mitochondrial_fraction = real(0.25), .cytosolic_fraction = real(0.5),
                           .conductance = real(1 / molecules_per_fmol), .subunits = 7, .cleavage = 1};
    intrinsic_apoptosis state;
    std::array<real, 9> pools{0, 3, 0, 2, 0, 3, 0, 5, 0};
    ASSERT_TRUE(state.advance(p, pools.data(), 4, 1, 0));
    EXPECT_EQ(pools[2], 0);
    pools[0] = 1;
    ASSERT_TRUE(state.advance(p, pools.data(), 4, 1, 1));
    EXPECT_NEAR(pools[2], 2 * (1 - std::exp(-1.5)), 1e-6);
    EXPECT_NEAR(pools[2] + pools[1], 3, 1e-6);
    p.assembly = p.activate9 = p.activate3 = 1;
    ASSERT_TRUE(state.advance(p, pools.data(), 4, 1, 2));
    EXPECT_GT(pools[4], 0);
    EXPECT_EQ(pools[6], 0);
    for (int t = 3; t <= 5; ++t)
        ASSERT_TRUE(state.advance(p, pools.data(), 4, 1, t));
    EXPECT_NEAR(pools[2] + pools[1] + pools[4], 3, 1e-6);
    EXPECT_EQ(pools[3] + pools[4], 2);
    EXPECT_EQ(pools[5] + pools[6], 3);
    EXPECT_EQ(pools[7] + pools[8], 5);
    EXPECT_GT(state.cleaved_fraction(), 0);
    EXPECT_FALSE(state.pending());
    EXPECT_EQ(state.consume(p), no_chemical_index);
}

TEST(IntrinsicApoptosis, BoundCaspaseHasFiniteActivityAndReturnsTheScaffold)
{
    apoptosis_parameters p{.pore = 0, .mitochondrial_c = 1, .cytosolic_c = 2, .apaf = 3, .loaded_apaf = 4,
                           .pro9 = 5, .active9 = 6, .pro3 = 7, .active3 = 8,
                           .mitochondrial_fraction = real(0.25), .cytosolic_fraction = real(0.5),
                           .activate9 = 100, .activate3 = 1, .subunits = 7,
                           .released9 = 9, .release_per_min = real(std::log(2.0))};
    for (int steps : {1, 16})
    {
        intrinsic_apoptosis state;
        std::array<real, 10> pools{0, 0, 0, 0, 7, 1, 0, 1, 0, 0};
        ASSERT_TRUE(state.advance(p, pools.data(), 2000, 1, 0));
        EXPECT_EQ(pools[6], 1);
        EXPECT_EQ(pools[4], 0);
        EXPECT_EQ(pools[8], 0);
        for (int i = 0; i < steps; ++i)
            ASSERT_TRUE(state.advance(p, pools.data(), 2000, real(1) / steps, 1 + double(i) / steps));
        EXPECT_NEAR(pools[6], 0.5, 1e-6);
        EXPECT_NEAR(pools[9], 0.5, 1e-6);
        EXPECT_NEAR(pools[8], -std::expm1(-0.5 / std::log(2.0)), 1e-6);
        EXPECT_NEAR(pools[4] + 7 * pools[6], 7, 2e-6);
        EXPECT_NEAR(pools[5] + pools[6] + pools[9], 1, 1e-6);
        EXPECT_NEAR(pools[7] + pools[8], 1, 1e-6);
    }
}

TEST(IntrinsicApoptosis, PartialAssembliesConserveMaterialBeforeConducting)
{
    apoptosis_parameters p{.pore = 0, .mitochondrial_c = 1, .cytosolic_c = 2, .apaf = 3, .loaded_apaf = 4,
                           .pro9 = 5, .active9 = 6, .pro3 = 7, .active3 = 8,
                           .mitochondrial_fraction = real(0.25), .cytosolic_fraction = real(0.5),
                           .conductance = 1, .subunits = 7};
    for (const bool whole : {false, true})
    {
        p.whole_pores = whole;
        intrinsic_apoptosis state;
        std::array<real, 9> pools{real(0.75 / molecules_per_fmol), 1};
        ASSERT_TRUE(state.advance(p, pools.data(), 4, 1, 0));
        EXPECT_EQ(pools[2] == 0, whole);
        EXPECT_EQ(pools[0], real(0.75 / molecules_per_fmol));
        pools[0] += real(0.5 / molecules_per_fmol);
        ASSERT_TRUE(state.advance(p, pools.data(), 4, 1, 1));
        EXPECT_GT(pools[2], 0);
        EXPECT_NEAR(pools[1] + pools[2], 1, 1e-6);
    }
}

TEST(IntrinsicApoptosis, LastCleavageKeepsItsPhysicalTimeUntilConsumedExactlyOnce)
{
    const apoptosis_parameters p{.pore = 0, .mitochondrial_c = 1, .cytosolic_c = 2, .apaf = 3, .loaded_apaf = 4,
                                 .pro9 = 5, .active9 = 6, .pro3 = 7, .active3 = 8, .death_model = 1,
                                 .mitochondrial_fraction = real(0.1), .cytosolic_fraction = real(0.5),
                                 .subunits = 7, .sites = 2, .cleavage = 1};
    for (int steps : {1, 16})
    {
        intrinsic_apoptosis state;
        state.arm(p, 0.25);
        std::array<real, 9> pools{0, 0, 0, 0, 0, 0, 0, 0, 1};
        for (int i = 0; i < steps; ++i)
            ASSERT_TRUE(state.advance(p, pools.data(), 2000, real(1) / steps, 100 + double(i) / steps));
        EXPECT_NEAR(state.commitment_time, 100 + std::log(2.0), 1e-7);
        EXPECT_TRUE(state.pending());
        EXPECT_EQ(state.consume(p), 1);
        EXPECT_FALSE(state.pending());
        EXPECT_EQ(state.consume(p), no_chemical_index);
    }
}

TEST(ReactionKinetics, EnzymeTurnoverUsesActualCatalystAmountAndSubstrateConcentration)
{
    std::array<real, 2> pools{real(0.04), real(0.0005)};
    const chemical_reaction enzyme{.driver = 0, .inhibitor = no_chemical_index,
        .law = chemical_rate::enzyme, .rate = 40, .half = real(0.02), .catalyst = 1};
    const reaction_inputs input{pools.data(), real(0.5), nullptr, 0, 0, 0, 0, 0};
    EXPECT_NEAR(input.request(enzyme, nullptr, nullptr, real(0.25)), 0.0025, 1e-9);
    pools[1] *= real(0.5);
    EXPECT_NEAR(input.request(enzyme, nullptr, nullptr, real(0.25)), 0.00125, 1e-9);
    pools[1] = 0;
    EXPECT_EQ(input.request(enzyme, nullptr, nullptr, 1), 0);
}

TEST(ProteinSynthesis, ShortageFreesEnergyForOtherConsumersInEitherOrder)
{
    // AA, ATP, ADP, P, independent product
    const chemical_term terms[]{{0, 2}, {1, 4}, {2, 4}, {3, 1}, {1, 1}, {2, 1}, {4, 1}};
    const chemical_reaction protein{.first = 0,
                                    .products = 2,
                                    .end = 4,
                                    .law = chemical_rate::constant,
                                    .rate = 2,
                                    .action = production_action::synthesis,
                                    .residues = 2};
    const chemical_reaction other{.first = 4, .products = 5, .end = 7, .law = chemical_rate::constant, .rate = 4};
    const protein_synthesis_program program{
        .energy = 1, .spent = 2, .amino = 0, .reference_volume = 1000, .capacity = 4};
    for (const bool reverse : {false, true})
    {
        const chemical_reaction reactions[]{reverse ? other : protein, reverse ? protein : other};
        const reaction_batch batch{reactions, terms, 2, 5, {}, primitives::AllocationPolicy::redistribute};
        for (const auto aa : {0, 1, 4})
        {
            real data[22]{real(aa), 4};
            const auto w = chemical_workspace::row(data, 5);
            synthesis_step step;
            ASSERT_TRUE(step.allocate(batch, w, program, {.pools = data}, nullptr, 1, 1000, 0));
            ASSERT_TRUE(step.products(batch, w, program));
            const auto p = aa == 0 ? 0. : aa == 1 ? 0.5 : 2. / 3;
            EXPECT_NEAR(w.remaining[3], p, 1e-6);
            EXPECT_NEAR(w.remaining[4], 4 - 4 * p, 1e-6);
            EXPECT_NEAR(w.remaining[0] + 2 * w.remaining[3], aa, 1e-6);
            EXPECT_NEAR(w.remaining[1], 0, 1e-6);
            EXPECT_NEAR(w.remaining[2], 4, 1e-6);
        }
    }
}

TEST(ProteinSynthesis, CarrierCyclingSharesTheIntervalWithHydrolysis)
{
    for (int count : {1, 2, 10, 100})
    {
        const real dt = real(1) / count;
        real a = 1, d = 0, recharge = 0;
        for (int i = 0; i < count; ++i)
        {
            auto step = atp_budget::reserve(a, d, dt, dt, dt);
            ASSERT_TRUE(step.close(a, d, 0));
            recharge += step.recharged;
        }
        EXPECT_NEAR(recharge, 1, 1e-6);
        EXPECT_NEAR(a, 1, 1e-6);
        EXPECT_NEAR(d, 0, 1e-6);
    }
    auto step = atp_budget::reserve(0, 10, 6, 1, 2);
    real a = 0, d = 10;
    ASSERT_TRUE(step.close(a, d, 0));
    EXPECT_EQ(a, 4);
    EXPECT_EQ(d, 6);
    EXPECT_EQ(atp_budget::reserve(0, 0, 5, 2, 3).unmet, 3);
    EXPECT_EQ(atp_budget::reserve(0, 1, 5, 2, 3).unmet, 1);
    auto idle = atp_budget::reserve(1, 0, 1, 1, 0);
    a = 1;
    d = 0;
    ASSERT_TRUE(idle.close(a, d, 0));
    EXPECT_EQ(idle.recharged, 0);
}

TEST(ProteinSynthesis, TiesShareCapacityBeforeLowerPriorities)
{
    chemical_reaction reactions[3]{};
    for (auto& r : reactions)
        r.action = production_action::synthesis;
    reactions[0].residues = 2;
    reactions[1].residues = 4;
    reactions[2].residues = 1;
    reactions[2].priority = 1;
    real q[]{2, 1, 5};
    ASSERT_TRUE(reserve_translation(reactions, 3, q, 4));
    EXPECT_EQ(q[0], 1);
    EXPECT_EQ(q[1], 0.5);
    EXPECT_EQ(q[2], 0);
}

TEST(ProteinSynthesis, RegulatedTurnoverAndDelayedRecovery)
{
    const chemical_regulator regulators[]{{regulator_source::stalled_forks, false, 0, 5000, 2},
                                          {regulator_source::maintenance_shortfall, false, 0, real(0.5), 1}};
    const real amounts[]{2};
    reaction_inputs inputs{.pools = amounts};
    chemical_reaction reaction{
        .driver = 0, .rate = real(std::log(2.)), .regulators = {0, 1}, .action = production_action::turnover};
    EXPECT_NEAR(production_request(reaction, inputs, nullptr, regulators, 1, 1), 1, 1e-6);
    inputs.stalled = 5000;
    EXPECT_NEAR(production_request(reaction, inputs, nullptr, regulators, 1, 1), 2 - std::sqrt(2.), 1e-6);
    maintenance_history history;
    history.advance(atp_budget::reserve(0, 1, 0, 1, 1), 1, 1);
    EXPECT_NEAR(history.fraction, 1 - std::exp(-1.), 1e-6);
    inputs.maintenance_shortfall = history.fraction;
    EXPECT_LT(inputs.modulation(regulators, {1, 2}), 0.5);
    history.advance(atp_budget::reserve(1, 0, 1, 1, 1), 1, 1);
    EXPECT_NEAR(history.fraction, (1 - std::exp(-1.)) * std::exp(-1.), 1e-6);
}

TEST(ProteinSynthesis, SolidGrowthIsPartitionedAndCommittedOnce)
{
    protein_growth_state growth;
    growth.incorporate(2, 3);
    growth.incorporate(2, -1);
    auto daughter = growth.split();
    real nuclear = 1, cytoplasm = 2;
    ASSERT_TRUE(growth.apply(nuclear, cytoplasm, real(0.25)));
    ASSERT_TRUE(growth.apply(nuclear, cytoplasm, real(0.25)));
    ASSERT_TRUE(daughter.apply(nuclear, cytoplasm, real(0.25)));
    EXPECT_EQ(nuclear, 2);
    EXPECT_EQ(cytoplasm, 5);
    growth.incorporate(2, -8);
    EXPECT_FALSE(growth.apply(nuclear, cytoplasm, real(0.25)));
}


TEST(ProteinSynthesis, EmptyCarrierPoolAndCompetingTranslation)
{
    // ATP, ADP, precursor, nucleotide, protein. Synthetic amounts in fmol.
    const chemical_term terms[]{{0, 1}, {2, 1}, {1, 1}, {3, 1}, {0, 1}, {1, 1}, {4, 1}};
    chemical_reaction reactions[]{
        {.first = 0, .products = 2, .end = 4, .law = chemical_rate::mass_action, .rate = 1},
        {.first = 4, .products = 5, .end = 7, .law = chemical_rate::constant, .rate = 1,
         .action = production_action::synthesis, .residues = 1}};
    const reaction_batch batch{reactions, terms, 2, 5, {}, primitives::AllocationPolicy::redistribute};
    const protein_synthesis_program program{.energy = 0, .spent = 1, .amino = 2, .reference_volume = 1,
                                            .capacity = 1, .max_recharges = 1};
    for (const bool translation : {false, true})
        for (const real initial : {real(0), real(0.5)})
            for (const real supply : {real(0), real(1)})
            {
                std::array<real, 17> scratch{initial, 1 - initial, 1};
                auto w = chemical_workspace::row(scratch.data(), 5);
                reactions[1].rate = translation ? 1 : 0;
                for (unsigned int i = 0; i < 2; ++i)
                {
                    const reaction_inputs inputs{.pools = w.opening, .inverse_volume = 1};
                    synthesis_step step{};
                    ASSERT_TRUE(step.allocate(batch, w, program, inputs, nullptr, 1, 1, supply));
                    ASSERT_TRUE(step.products(batch, w, program));
                    EXPECT_NEAR(w.remaining[0] + w.remaining[1], 1, 1e-6);
                    EXPECT_NEAR(w.remaining[2] + w.remaining[3], 1, 1e-6);
                    EXPECT_NEAR(w.opening[0] + step.energy.recharged,
                                w.remaining[0] + w.requests[0] + w.requests[1], 1e-6);
                    if (initial == 0 && supply > 0)
                        EXPECT_EQ(w.remaining[3], i == 1 && !translation ? 1 : 0);
                    for (unsigned int j = 0; j < 5; ++j)
                        w.opening[j] = w.remaining[j];
                }
            }
}


TEST(ProteinSynthesis, AtpResponsiveTranslationAllowsNucleotideProductionAtFixedRecharge)
{
    const auto run = [](unsigned int steps, bool regulated, bool reverse) {
        const chemical_term terms[]{{0, 1}, {2, 1}, {1, 1}, {3, 1}, {0, 1}, {1, 1}, {4, 1}};
        const chemical_regulator atp{.source = regulator_source::species, .activates = true, .index = 0,
                                     .half = 1, .hill = 1};
        const chemical_reaction kinase{.first = 0, .products = 2, .end = 4, .law = chemical_rate::mass_action, .rate = 1};
        const chemical_reaction bulk{.first = 4, .products = 5, .end = 7, .law = chemical_rate::constant,
                                     .rate = 2, .regulators = {0, regulated ? 1u : 0u},
                                     .action = production_action::synthesis, .residues = 1};
        const std::array reactions{reverse ? bulk : kinase, reverse ? kinase : bulk};
        const reaction_batch batch{reactions.data(), terms, 2, 5, {}, primitives::AllocationPolicy::redistribute};
        const protein_synthesis_program program{.energy = 0, .spent = 1, .amino = 2, .reference_volume = 1,
                                                .capacity = 2, .max_recharges = 1};
        std::array<real, 17> storage{0, 1, 1};
        const auto w = chemical_workspace::row(storage.data(), 5);
        for (unsigned int i = 0; i < steps; ++i)
        {
            const reaction_inputs inputs{.pools = w.opening, .inverse_volume = 1};
            synthesis_step step{};
            EXPECT_TRUE(step.allocate(batch, w, program, inputs, &atp, real(1) / steps, 1, 1));
            EXPECT_TRUE(step.products(batch, w, program));
            std::copy_n(w.remaining, 5, w.opening);
        }
        EXPECT_NEAR(w.opening[0] + w.opening[1], 1, 1e-5);
        EXPECT_NEAR(w.opening[2] + w.opening[3], 1, 1e-5);
        EXPECT_NEAR(w.opening[0] + w.opening[3] + w.opening[4], 1, 1e-5);
        return w.opening[3];
    };
    EXPECT_EQ(run(64, false, false), 0);
    const auto coarse = run(16, true, false);
    const auto fine = run(64, true, false);
    EXPECT_GT(fine, 0);
    EXPECT_NEAR(fine, run(64, true, true), 1e-6);
    const auto refined = run(256, true, false);
    EXPECT_LT(std::abs(fine - refined), std::abs(coarse - fine));
    // RK4 reference for A' = 1 - AC - 2A/(1+A), C' = -AC, A(0) = 0, C(0) = 1.
    EXPECT_NEAR(refined, 0.22362161186878515, 5e-5);
}

TEST(ProteinProductionVariation, ActivityUsesStableLifetimeDrawsAndStationaryOccupancy)
{
    const production_variation_parameters p{
        .target_key = 0x6b2d91a23f0475c1ULL,
        .on_rate = real(1.5), .off_rate = real(2.5),
        .initial = production_initial_state::stationary,
        .activity = true};
    production_variation_state first, replay;
    ASSERT_TRUE(first.start(p, 91, 37, 0, false, false, false, 0));
    ASSERT_TRUE(replay.start(p, 91, 37, 0, false, false, false, 0));
    EXPECT_EQ(first.activity.active, replay.activity.active);
    EXPECT_DOUBLE_EQ(first.activity.remaining_min, replay.activity.remaining_min);
    EXPECT_EQ(first.activity.switch_index, replay.activity.switch_index);
    EXPECT_DOUBLE_EQ(first.activity.advance(p, real(8)), replay.activity.advance(p, real(8)));
    EXPECT_EQ(first.activity.active, replay.activity.active);
    EXPECT_DOUBLE_EQ(first.activity.remaining_min, replay.activity.remaining_min);
    production_variation_state coarse, fine;
    ASSERT_TRUE(coarse.start(p, 91, 39, 0, false, false, false, 0));
    ASSERT_TRUE(fine.start(p, 91, 39, 0, false, false, false, 0));
    const auto coarse_active = coarse.activity.advance(p, real(8));
    double fine_active = 0;
    for (unsigned int i = 0; i < 64; ++i)
        fine_active += fine.activity.advance(p, real(0.125));
    EXPECT_NEAR(coarse_active, fine_active, 1e-6);
    EXPECT_EQ(coarse.activity.active, fine.activity.active);
    EXPECT_NEAR(coarse.activity.remaining_min, fine.activity.remaining_min, 1e-6);
    first.activity.total_active_min = 2;
    first.requested_fmol = 5;
    production_variation_state inherited;
    ASSERT_TRUE(inherited.start(p, 91, 38, 0, true, true, false, 0));
    EXPECT_TRUE(inherited.activity.active);
    EXPECT_EQ(inherited.activity.total_active_min, 0);
    EXPECT_EQ(inherited.requested_fmol, 0);

    auto stationary = p;
    stationary.daughter = production_daughter_state::stationary;
    unsigned int active_daughters = 0;
    constexpr unsigned int daughter_samples = 2048;
    for (unsigned int i = 0; i < daughter_samples; ++i)
    {
        production_variation_state daughter;
        ASSERT_TRUE(daughter.start(stationary, 91, daughter_samples + i + 1, 0, true, false, false, 0));
        active_daughters += daughter.activity.active;
    }
    EXPECT_NEAR(double(active_daughters) / daughter_samples, 1.5 / (1.5 + 2.5), 0.035);

    constexpr unsigned int samples = 4096;
    double active_total = 0;
    for (unsigned int i = 0; i < samples; ++i)
    {
        production_variation_state state;
        ASSERT_TRUE(state.start(p, 91, i + 1, 0, false, false, false, 0));
        const auto active = state.activity.advance(p, real(8));
        ASSERT_GE(active, 0);
        active_total += active;
        EXPECT_NEAR(state.activity.total_active_min, active, 1e-6);
    }
    const double mean = active_total / samples;
    EXPECT_NEAR(mean, 8 * 1.5 / (1.5 + 2.5), 0.10);
}

TEST(ProteinProductionVariation, SavesPreReservationRequestAndCommitsOnlyAvailablePrecursor)
{
    production_variation_parameters variation{
        .target_key = 0x347a0d59cb621e83ULL,
        .on_rate = real(1), .off_rate = real(1), .column = 0,
        .initial = production_initial_state::on, .activity = true};
    production_variation_state state;
    ASSERT_TRUE(state.start(variation, 11, 5, 0, false, false, false, 0));
    state.activity.active = true;
    state.activity.remaining_min = 100;
    state.capacity.multiplier = 2;
    const chemical_term terms[]{{0, 1}, {1, 1}, {2, 1}, {3, 1}};
    const chemical_reaction reaction{
        .first = 0, .products = 2, .end = 4,
        .law = chemical_rate::constant, .rate = 2,
        .action = production_action::synthesis, .residues = 1,
        .variation = variation};
    const reaction_batch batch{&reaction, terms, 1, 4, {}, primitives::AllocationPolicy::redistribute};
    const protein_synthesis_program program{
        .energy = 1, .spent = 3, .amino = 0, .reference_volume = 1, .capacity = 10};
    std::array<real, 16> storage{3, 10, 0, 0};
    const auto w = chemical_workspace::row(storage.data(), 4);
    synthesis_step step;
    ASSERT_TRUE(step.allocate(batch, w, program, {.pools = w.opening}, nullptr, 1, 1, 0, 0, 0, 0, &state, 1));
    EXPECT_EQ(state.activity.total_active_min, 1);
    EXPECT_EQ(state.requested_fmol, 4);
    EXPECT_EQ(w.requests[0], 3);
    ASSERT_TRUE(step.products(batch, w, program));
    EXPECT_EQ(w.remaining[0], 0);
    EXPECT_EQ(w.remaining[2], 3);
    EXPECT_EQ(w.remaining[1], 7);
    EXPECT_EQ(w.remaining[3], 3);
}

TEST(ProteinProductionVariation, CapacityHasUnitMeanAndConfiguredLineageCorrelation)
{
    constexpr unsigned int samples = 8192;
    constexpr double sigma = 0.35;
    constexpr double rho = 0.6;
    const production_variation_parameters p{
        .capacity_key = 0x9138cd762fa5b401ULL,
        .log_sigma = sigma, .rho = rho,
        .capacity = true};
    std::array<double, samples> parent{}, sister_a{}, sister_b{}, grandchild{};
    double multiplier_mean = 0;
    double multiplier_second = 0;
    for (unsigned int i = 0; i < samples; ++i)
    {
        production_variation_state mother, a, b, grand;
        ASSERT_TRUE(mother.start(p, 719, i + 1, 0, false, false, false, 0));
        ASSERT_TRUE(a.start(p, 719, samples + i + 1, 0, true, false, true, mother.capacity.z));
        ASSERT_TRUE(b.start(p, 719, samples + i + 1, 1, true, false, true, mother.capacity.z));
        ASSERT_TRUE(grand.start(p, 719, 2 * samples + i + 1, 0, true, false, true, a.capacity.z));
        parent[i] = mother.capacity.z;
        sister_a[i] = a.capacity.z;
        sister_b[i] = b.capacity.z;
        grandchild[i] = grand.capacity.z;
        multiplier_mean += mother.capacity.multiplier;
        multiplier_second += mother.capacity.multiplier * mother.capacity.multiplier;
    }
    const auto correlation = [](const auto& lhs, const auto& rhs) {
        double mean_lhs = 0, mean_rhs = 0;
        for (std::size_t i = 0; i < lhs.size(); ++i)
        {
            mean_lhs += lhs[i];
            mean_rhs += rhs[i];
        }
        mean_lhs /= lhs.size();
        mean_rhs /= rhs.size();
        double covariance = 0, var_lhs = 0, var_rhs = 0;
        for (std::size_t i = 0; i < lhs.size(); ++i)
        {
            const auto x = lhs[i] - mean_lhs;
            const auto y = rhs[i] - mean_rhs;
            covariance += x * y;
            var_lhs += x * x;
            var_rhs += y * y;
        }
        return covariance / std::sqrt(var_lhs * var_rhs);
    };
    const auto mean_multiplier = multiplier_mean / samples;
    const auto variance_multiplier = multiplier_second / samples - mean_multiplier * mean_multiplier;
    EXPECT_NEAR(mean_multiplier, 1, 0.015);
    EXPECT_NEAR(variance_multiplier, std::exp(sigma * sigma) - 1, 0.025);
    EXPECT_NEAR(correlation(parent, sister_a), rho, 0.035);
    EXPECT_NEAR(correlation(sister_a, sister_b), rho * rho, 0.05);
    EXPECT_NEAR(correlation(sister_a, grandchild), rho, 0.035);
}

TEST(CountedProtein, PoissonProductionAndOpeningPoolBinomialLossMatchTheirLaws)
{
    constexpr unsigned int samples = 4096;
    double production_sum = 0, production_square_sum = 0;
    double loss_sum = 0, loss_square_sum = 0;
    for (unsigned int event = 0; event < samples; ++event)
    {
        std::uint64_t produced{};
        ASSERT_TRUE(molecule_events::poisson(5, 17, event, 123, 61, 991, produced));
        production_sum += produced;
        production_square_sum += double(produced) * produced;

        real loss_fmol{};
        std::uint64_t lost{};
        ASSERT_TRUE(molecule_events::degradation(real(120000 / molecules_per_fmol), real(0.2),
                                                 17, event, 123, 992, lost, loss_fmol));
        std::uint64_t recovered{};
        ASSERT_TRUE(molecule_events::molecules(loss_fmol, recovered));
        EXPECT_EQ(recovered, lost);
        loss_sum += lost;
        loss_square_sum += double(lost) * lost;
    }
    const double production_mean = production_sum / samples;
    const double production_variance = production_square_sum / samples - production_mean * production_mean;
    const double loss_mean = loss_sum / samples;
    const double loss_variance = loss_square_sum / samples - loss_mean * loss_mean;
    EXPECT_NEAR(production_mean, 5, 0.18);
    EXPECT_NEAR(production_variance, 5, 0.45);
    const double expected_loss_mean = 120000 * (1 - std::exp(-0.2));
    const double expected_loss_variance = 120000 * std::exp(-0.2) * (1 - std::exp(-0.2));
    EXPECT_NEAR(loss_mean, expected_loss_mean, 35);
    EXPECT_NEAR(loss_variance, expected_loss_variance, expected_loss_variance * 0.08);
}

TEST(CountedProtein, JointWholeEventAllocationUsesOneAvailableMoleculeAndStableNames)
{
    const auto run = [](bool reverse) {
        std::array<chemical_reaction, 2> reactions{};
        const unsigned int first_key = reverse ? 102 : 101;
        const unsigned int second_key = reverse ? 101 : 102;
        const unsigned int first_target = reverse ? 4 : 3;
        const unsigned int second_target = reverse ? 3 : 4;
        std::array<chemical_term, 8> terms{{{0, 1}, {1, 1}, {first_target, 1}, {2, 1},
                                            {0, 1}, {1, 1}, {second_target, 1}, {2, 1}}};
        reactions[0] = {.first = 0, .products = 2, .end = 4, .law = chemical_rate::constant,
                        .rate = real(100 / molecules_per_fmol), .action = production_action::synthesis,
                        .residues = 1, .counted = true, .count_key = first_key};
        reactions[1] = {.first = 4, .products = 6, .end = 8, .law = chemical_rate::constant,
                        .rate = real(100 / molecules_per_fmol), .action = production_action::synthesis,
                        .residues = 1, .counted = true, .count_key = second_key};
        std::array<real, 5> opening{real(10 / molecules_per_fmol), real(10 / molecules_per_fmol), 0, 0, 0};
        std::array<real, 5> remaining{}, demand{};
        std::array<real, 2> requests{}, counted_requested{};
        chemical_workspace workspace{opening.data(), remaining.data(), demand.data(), requests.data(),
                                     counted_requested.data(), nullptr};
        const reaction_batch batch{reactions.data(), terms.data(), 2, 5, {}, primitives::AllocationPolicy::redistribute};
        protein_synthesis_program program;
        program.energy = 1;
        program.spent = 2;
        program.amino = 0;
        program.reference_volume = 1000;
        program.capacity = real(1 / molecules_per_fmol);
        program.counted = true;
        const reaction_inputs inputs{opening.data(), real(1), nullptr, 0, 0, 0, 0, 0};
        synthesis_step step;
        EXPECT_TRUE(step.allocate(batch, workspace, program, inputs, nullptr, 1, 1000, 0, 17, 8, 42));
        EXPECT_TRUE(step.products(batch, workspace, program));
        const double first_count = requests[0] * molecules_per_fmol;
        const double second_count = requests[1] * molecules_per_fmol;
        EXPECT_NEAR(first_count + second_count, 1, 1e-5);
        return first_count > 0 ? reactions[0].count_key : reactions[1].count_key;
    };
    EXPECT_EQ(run(false), run(true));
}

TEST(CountedProtein, ReassignsTheRemainingBudgetWhenTwoExpensiveProductsCannotFit)
{
    std::array<chemical_reaction, 3> reactions{};
    std::array<chemical_term, 3> terms{{{0, 10}, {0, 10}, {0, 1}}};
    for (unsigned int i = 0; i < reactions.size(); ++i)
        reactions[i] = {.first = i, .products = i + 1, .end = i + 1, .law = chemical_rate::constant,
                        .action = production_action::synthesis, .residues = 1, .counted = true, .count_key = i};
    const reaction_batch batch{reactions.data(), terms.data(), 3, 1, {}, primitives::AllocationPolicy::redistribute};
    const protein_synthesis_program program{.energy = 0, .amino = 0, .counted = true};
    std::array<real, 9> data{real(8 / molecules_per_fmol)};
    auto w = chemical_workspace::row(data.data(), 1, 3, true);
    for (unsigned int i = 0; i < 3; ++i)
    {
        w.requests[i] = real(8 / (21 * molecules_per_fmol));
        w.counted_requested[i] = 10;
    }
    synthesis_step step;
    step.capacity = real(10 / molecules_per_fmol);
    ASSERT_TRUE(step.whole_counted_events(batch, w, program, 17, 1, 1));
    EXPECT_EQ(w.requests[0], 0);
    EXPECT_EQ(w.requests[1], 0);
    EXPECT_NEAR(w.requests[2] * molecules_per_fmol, 8, 1e-5);
    EXPECT_NEAR(w.remaining[0] * molecules_per_fmol, 0, 1e-5);
}

TEST(ReplicationForks, PulseTracksOriginalFrontsSeparatelyFromRestallsAndNewStarts)
{
    const fork_parameters p{.origins=8, .initial_fired=2, .fmol_per_bp=1, .speed=1, .stall=100, .restart=100,
                            .label_at_min=0};
    const replication_parameters r{.target=100};
    auto sites = replication_forks::seed(p, true);
    auto control = sites;
    real pool=100, other=100;
    replication_state dna, reference;
    replication_withdrawals step, baseline;
    fork_label label;
    for (int t=0; t<4; ++t)
    {
        const real rate = t == 1 ? 100 : 0;
        sites.elongate(p, r, dna, pool, nullptr, 8, rate, 1, t, step, {}, nullptr, {.label=&label});
        control.elongate(p, r, reference, other, nullptr, 8, rate, 1, t, baseline);
        EXPECT_EQ(pool, other);
        EXPECT_EQ(dna.progress, reference.progress);
        EXPECT_EQ(sites.active, control.active);
    }
    EXPECT_EQ(label.labeled, 4);
    EXPECT_EQ(label.first_stops, 4);
    EXPECT_EQ(label.first_resumed, 4);
    EXPECT_EQ(label.repeat_stops, 4);
    EXPECT_EQ(label.new_origins, 6);
}

TEST(ForkResponse, CompetitionDebitsOnlyRepairAndReturnsBoundPolymerase)
{
    constexpr real one = real(1 / molecules_per_fmol);
    for (real enzymes : {real(2), real(20)})
    {
        fork_parameters f{};
        auto& t = f.tolerance;
        t.polymerase = 0;
        t.bound_polymerase = 1;
        t.tract_bp = 2;
        t.speed_bp_per_min = 100;
        t.recruitment_per_mM_min = f.recovery.analog_repair = std::log(real(2)) / 2;
        f.fmol_per_bp = one;
        real pools[]{enzymes * one, 0};
        fork_response_state s{};
        fork_response_step response{&s, pools, nullptr, 1 / pools[0]};
        fork_recovery_state recovery{0, 10};
        response.balance = &recovery.residual;
        replication_state dna{};
        dna.analog_incorporated = 10 * one;
        real free = 100 * one, product{};
        auto exits = response.transitions(f, recovery, {&product}, 0, 0, 0, 1, 1, dna, free, 100, 0);
        const real engaged = std::min(enzymes, real(2.5));
        EXPECT_NEAR(exits.restarted, 2.5, 1e-5);
        EXPECT_NEAR(s.engaged, engaged, 1e-5);
        EXPECT_NEAR(pools[1] / one, engaged, 1e-5);
        EXPECT_NEAR(recovery.analog_blocked, 7.5 - engaged, 1e-5);
        EXPECT_NEAR(product / one, 2.5, 1e-5);
        EXPECT_NEAR(dna.analog_incorporated / one, 7.5, 1e-5);
        real speed{}, done{}, empty{};
        replication_withdrawals step{};
        repair_balance depleted{};
        response.balance = &depleted;
        response.synthesize(f, dna, empty, free, 1, step, speed, done);
        response.balance = &recovery.residual;
        EXPECT_EQ(done, 0);
        response.synthesize(f, dna, free, free, 1, step, speed, done);
        EXPECT_NEAR(done, engaged, 1e-5);
        EXPECT_NEAR(s.bypass_bp, 2 * engaged, 1e-5);
        EXPECT_NEAR(dna.analog_incorporated / one, 7.5, 1e-5);
        response.close(f);
        EXPECT_NEAR(pools[0] / one, enzymes, 1e-5);
        EXPECT_EQ(pools[1], 0);
    }
}

TEST(ForkResponse, ReprimingIsAReservationUntilBothBasesArePaid)
{
    fork_parameters f{};
    f.fmol_per_bp = 1;
    auto& g = f.repriming;
    g.primase = 0;
    g.fill_enzyme = 1;
    g.gap_bp = 10;
    g.recruitment_per_mM_min = 100;
    g.fill_bp_per_min = 10;
    real pools[]{1, 1, 0};
    fork_response_state s{};
    fork_response_step response{&s, pools, nullptr, 1};
    fork_recovery_state recovery{0, 1};
    response.balance = &recovery.residual;
    replication_state dna{};
    real free = 10;
    response.transitions(f, recovery, {}, 0, 0, 0, 1, 1, dna, free, 100, 0);
    EXPECT_EQ(s.gaps, 10);
    EXPECT_EQ(dna.progress, 0);
    real scratch{}, capacity{}, done{};
    chemical_term term{2, 100};
    replication_withdrawals step{};
    step.additional = {&term, pools, &scratch, 1, 100};
    response.synthesize(f, dna, free, 100, 1, step, capacity, done);
    EXPECT_EQ(free, 10);
    EXPECT_EQ(s.gaps, 10);
    pools[2] = 10;
    response.synthesize(f, dna, free, 100, 1, step, capacity, done);
    EXPECT_EQ(s.gaps, 0);
    EXPECT_EQ(dna.progress, 10);
    EXPECT_EQ(free, 0);
    EXPECT_EQ(pools[2], 0);
}

TEST(ForkResponse, OnlyExposedCurrentRoundTractsCanBeLost)
{
    for (int control : {0, 1, 2})
    {
        fork_parameters f{};
        f.fmol_per_bp = 1;
        auto& m = f.remodeling;
        m.primary_product = 0;
        m.degradation_bp_per_min = 10;
        real pools[]{0};
        fork_response_state s{};
        fork_response_step response{&s, pools};
        repair_balance low{};
        response.balance = &low;
        s.reversed = 1;
        s.protected_count = control == 1;
        s.nascent = s.accessible = 100;
        replication_state dna{300, 0, 100};
        for (int i = 0; i < 4; ++i)
        {
            real capacity = control == 2 ? 0 : largest_real;
            response.erode(f, 1, capacity, dna, s.cleared);
        }
        EXPECT_EQ(dna.progress, control ? 100 : 60);
        EXPECT_EQ(dna.incorporated + pools[0], 300);
        EXPECT_EQ(s.resected, pools[0]);
        EXPECT_EQ(s.degraded, control ? 0 : 40);
    }
}

TEST(Chromatin, FirstPassMaintenanceAndIndependentErasure)
{
    chromatin_parameters p{};
    p.maintenance = 1;
    p.reopen = std::log(real(2)) / 60;
    chromatin_state state{1, 0};
    state.advance(p, 0, 0, 60, 0);
    EXPECT_NEAR(state.reversible, 0.5, 1e-6);
    state = {0, 1};
    p.maintenance = real(0.25);
    for (real coverage : {real(0.25), real(0.5), real(0.25), real(0.5), real(1)})
        state.advance(p, 0, 0, 1, coverage);
    EXPECT_NEAR(state.persistent, 0.25, 1e-6);
    p.erase = p.reopen;
    state.advance(p, 0, 1, 60, 1);
    EXPECT_NEAR(state.persistent, 0.125, 1e-6);
    EXPECT_NEAR(state.accessible(), 0.875, 1e-6);
}

TEST(ForkResponse, FinalTenBaseGapUsesAllFourPoolsBelowFloatResolution)
{
    fork_parameters f{};
    f.fmol_per_bp = real(0.41 / molecules_per_fmol);
    f.repriming.primase = 0;
    f.repriming.fill_enzyme = 3;
    f.repriming.fill_bp_per_min = 1;
    f.recovery.enabled = true;
    replication_parameters r{};
    r.target = 4;
    real free = 6, pools[]{6, 6, 6, 1};
    chemical_term bases[]{{0, 4}, {1, 4}, {2, 4}};
    replication_withdrawals step{};
    step.additional = {bases, pools, nullptr, 3, r.target};
    fork_response_state s{};
    s.gaps = 10;
    fork_response_step response{&s, pools};
    replication_forks sites{};
    fork_recovery_state recovery{};
    replication_state dna{};
    repair_balance::store(dna.progress, s.progress_low, double(r.target) - 10.0 * f.fmol_per_bp);
    dna.incorporated = dna.progress;
    recovery.residual.incorporated = s.progress_low;
    EXPECT_TRUE(sites.blocks_exit(f, r, dna, &s));
    sites.elongate(f, r, dna, free, nullptr, 0, 0, 1, 0, step, {}, &recovery, {}, {}, response);
    EXPECT_EQ(s.gaps, 0);
    EXPECT_EQ(s.filled, 10);
    EXPECT_FALSE(sites.blocks_exit(f, r, dna, &s));
    EXPECT_NEAR((6.0 - free - recovery.residual.nucleotide) * molecules_per_fmol, 4.1, 0.001);
    for (int i = 0; i != 3; ++i)
        EXPECT_NEAR((6.0 - pools[i] - s.residual[i]) * molecules_per_fmol, 4.1, 0.001);
}

TEST(LesionRepair, SeparateSourcesAndIndependentDecay)
{
    lesion_parameters classes[2]{};
    classes[0].kinetics.collapse_yield = 2;
    classes[1].cleavage_yield = 1;
    classes[1].column = 3;
    lesion_value counts[6]{}, sister[6]{};
    lesion_ledger ledger{classes, nullptr, counts, 2};
    EXPECT_TRUE(ledger.advance({.collapsed = 7, .cleaved = 3}, {}, nullptr, nullptr, 1));
    EXPECT_EQ(counts[0].count, 8);
    EXPECT_EQ(counts[3].count, 3);
    classes[0].kinetics.repair = std::log(real(2));
    classes[1].kinetics.repair = std::log(real(4));
    classes[1].kinetics.daughter_fraction = real(0.25);
    EXPECT_TRUE(ledger.advance({}, {}, nullptr, nullptr, 1));
    EXPECT_NEAR(counts[0].count, 4, 2e-6);
    EXPECT_NEAR(counts[3].count, 0.75, 2e-6);
    EXPECT_NEAR(counts[0].count + counts[2].count, counts[1].count, 1e-6);
    ledger.divide(sister, false);
    EXPECT_NEAR(sister[3].count, 0.1875, 2e-6);
    EXPECT_NEAR(sister[3].count + counts[3].count, 0.75, 2e-6);
    EXPECT_EQ(sister[1].count + counts[1].count, 0);
}

TEST(LesionRepair, SharedCatalystAndEnergyPayOnceAcrossClasses)
{
    lesion_parameters classes[2]{};
    classes[0].route_end = classes[1].route_first = 1;
    classes[1].route_end = 2;
    classes[1].column = 3;
    repair_parameters routes[2]{};
    for (unsigned i = 0; i < 2; ++i)
        routes[i] = {.column = 6 + i, .enzyme = 0, .energy = 1, .spent = 2, .free_low = 8, .spent_low = 9,
                     .rate = 100, .turnover = 2, .cost = 1};
    for (real supply : {real(0), real(1 / molecules_per_fmol), real(3)})
    {
        real pools[]{real(1 / molecules_per_fmol), supply, 0};
        lesion_value counts[10]{};
        counts[0].count = counts[3].count = 10;
        lesion_ledger ledger{classes, routes, counts, 2};
        ASSERT_TRUE(ledger.advance({}, {}, nullptr, pools, 1));
        const double expected = std::min(2.0, supply * molecules_per_fmol);
        EXPECT_NEAR(counts[6].count, expected / 2, 1e-6);
        EXPECT_NEAR(counts[7].count, expected / 2, 1e-6);
        EXPECT_NEAR(counts[0].count + counts[3].count, 20 - expected, 1e-6);
        EXPECT_NEAR((double(supply) - pools[1] - counts[8].count) * molecules_per_fmol, expected, 1e-5);
        EXPECT_NEAR((double(pools[2]) + counts[9].count) * molecules_per_fmol, expected, 1e-5);
    }
}

TEST(ForkResponse, OnePaidNucleotideMasksAnalogWithoutRemovingIt)
{
    const real molecule = real(1 / molecules_per_fmol);
    fork_parameters p{};
    p.fmol_per_bp = p.primary_per_nt = molecule;
    p.delayed = true;
    p.extension_per_min = 100;
    p.recovery.enabled = true;
    p.stall_per_analog = 1;
    p.speed = 100;
    replication_parameters r{};
    r.target = 200 * molecule;
    r.analog_weight = 1;
    fork_response_state state{};
    fork_response_step response{&state};
    fork_recovery_state recovery{};
    replication_forks sites{};
    sites.active = 2;
    sites.fired = 1;
    replication_state dna{};
    replication_withdrawals step{};
    real free = 0, drug = 100 * molecule;
    auto tick = [&] {
        return sites.elongate(p, r, dna, free, &drug, 1, 0, 1, 0, step, {}, &recovery, {}, {}, response);
    };
    const auto first = tick();
    EXPECT_NEAR(first.analog / molecule, 2, 1e-5);
    EXPECT_NEAR(state.pending, 2, 1e-5);
    EXPECT_EQ(recovery.analog_blocked, 0);
    tick();
    EXPECT_EQ(state.masked, 0);
    free = 3;
    tick();
    EXPECT_NEAR(state.masked, 2, 1e-5);
    EXPECT_NEAR(recovery.analog_blocked, 2, 1e-5);
    EXPECT_NEAR((3.0 - free - recovery.residual.nucleotide) / molecule, 2, 1e-5);
    EXPECT_NEAR(dna.progress / molecule, 4, 1e-5);
    EXPECT_NEAR(dna.analog_incorporated / molecule, 2, 1e-5);
    EXPECT_EQ(sites.stalled + sites.active, 2);
}

TEST(ForkResponse, NucleaseCompetesWithCollapseAndCannotCutProtectedFronts)
{
    fork_parameters f{};
    auto& m = f.remodeling;
    m.remodeler = m.restorer = m.protector = m.bound_protector = m.nuclease = 0;
    f.cleavage.enzyme = 1;
    f.cleavage.rate = m.collapse_per_min = std::log(real(2)) / 2;
    f.cleavage.turnover = 10;
    for (real shield : {real(0), real(10)})
    {
        real pools[]{0, 1};
        fork_response_state s{};
        s.reversed = 10;
        s.protected_count = shield;
        fork_response_step response{&s, pools, nullptr, 1};
        fork_recovery_state recovery{};
        replication_state dna{};
        real free = 0;
        auto exits = response.transitions(f, recovery, {}, 0, 0, 0, 0, 1, dna, free, 10, 0);
        EXPECT_NEAR(s.cleaved, shield ? 0 : 2.5, 1e-5);
        EXPECT_NEAR(exits.collapsed + s.reversed, 10, 1e-5);
        EXPECT_EQ(exits.restarted, 0);
    }
}

TEST(ReplicationForks, SmallInheritedTractDebitsAllFourPoolsBeforeOriginFiring)
{
    const auto per_bp = real(0.41 / molecules_per_fmol);
    const fork_parameters f{.fmol_per_bp = per_bp, .fill_speed = 500};
    replication_forks sites{.inherited_bp = 6};
    replication_state dna{};
    const chemical_term terms[] = {{0, real(0.59)}, {1, real(0.41)}, {2, real(0.59)}};
    real primary = real(0.233), bases[] = {real(0.131), real(0.131), 0};
    real closing[3]{};
    replication_withdrawals step{};
    step.additional = {terms, bases, closing, 3, real(0.41)};
    repair_balance balance{};
    fork_response_state state{};
    fork_response_step response{.state = &state, .balance = &balance};
    const auto initial = double(primary);
    sites.fill_gaps(f, dna, primary, 1, step, response);
    EXPECT_FALSE(sites.initiate(1, 1, 1, 0));
    EXPECT_EQ(sites.inherited_bp, 6);
    EXPECT_EQ(double(primary) + balance.nucleotide, initial);
    bases[2] = real(0.271);
    const double before[] = {bases[0], bases[1], bases[2]};
    sites.fill_gaps(f, dna, primary, 1, step, response);
    EXPECT_EQ(sites.inherited_bp, 0);
    EXPECT_EQ(sites.repaired_bp, 6);
    EXPECT_EQ(dna.progress, 0);
    const double debit = 6 * double(per_bp);
    EXPECT_NEAR(initial - (double(primary) + balance.nucleotide), debit, 1e-14);
    EXPECT_NEAR(double(dna.incorporated) + balance.incorporated, debit, 1e-14);
    for (unsigned i = 0; i < 3; ++i)
        EXPECT_NEAR(before[i] - (double(bases[i]) + state.residual[i]),
                    debit * terms[i].coefficient / step.additional.target, 1e-14);
    EXPECT_TRUE(sites.initiate(1, 1, 1, 1));
}

TEST(ForkResponse, DelayedTerminalExcisionSharesNucleaseWithTractDegradation)
{
    constexpr real one = real(1 / molecules_per_fmol);
    for (int capacity : {0, 1, 3, 10})
    {
        fork_parameters f{};
        f.primary_per_nt = f.fmol_per_bp = one;
        f.delayed = f.recovery.enabled = true;
        f.recovery.analog_repair = 100;
        auto& m = f.remodeling;
        m.remodeler = m.restorer = m.protector = m.bound_protector = 0;
        m.nuclease = 1;
        m.primary_product = 2;
        m.nuclease_turnover_per_min = capacity;
        m.degradation_bp_per_min = 1;
        real pools[]{0, one, 0};
        fork_response_state s{};
        s.pending = 4;
        s.reversed = s.accessible = 1;
        s.nascent = 8 * one;
        s.nascent_analog = 4 * one;
        fork_recovery_state recovery{};
        replication_forks sites{.fired = 3, .stalled = 5};
        replication_state dna{8 * one, 4 * one, 12 * one};
        replication_parameters r{};
        r.target = 100 * one;
        replication_withdrawals step{};
        real free = 10 * one, product{};
        sites.elongate(f, r, dna, free, nullptr, 3, 0, 1, 0, step, {}, &recovery, {&product}, {}, {&s, pools});
        const int degraded = std::min(1, capacity);
        const int repaired = std::min(4, capacity - degraded);
        EXPECT_NEAR(s.degraded, degraded, 1e-5);
        EXPECT_NEAR(s.terminal_repairs, repaired, 1e-5);
        EXPECT_NEAR(s.pending, 4 - repaired, 1e-5);
        EXPECT_NEAR(sites.restarted, repaired, 1e-5);
        EXPECT_NEAR(sites.stalled, 5 - repaired, 1e-5);
        EXPECT_NEAR(product / one, repaired, 1e-5);
        EXPECT_NEAR((free + dna.incorporated + pools[2]) / one, 18, 1e-5);
        EXPECT_NEAR((product + dna.analog_incorporated) / one, 4, 1e-5);
    }
}

TEST(ForkPolymerase, SiteCapacityDependsOnAbsolutePoolsEvenAtFixedSubstrateRatio)
{
    constexpr real one = real(1 / molecules_per_fmol);
    fork_parameters f{.fmol_per_bp = one, .speed = 100};
    f.polymerase = {0, 1, 2, 12, 6};
    for (const real concentration : {real(0.25), real(1)})
    {
        // One catalytic site for two fronts. Both ligands have occupancy weight x.
        const auto flux = polymerase_flux::compete(f, 2, one, 1, concentration, 2 * concentration);
        EXPECT_NEAR(flux.analog_fraction, 1.0 / 3, 1e-6);
        EXPECT_NEAR(flux.bp_per_min, 18 * concentration / (1 + 2 * concentration), 1e-5);
    }
    EXPECT_EQ(polymerase_flux::compete(f, 2, 0, 1, 1, 2).bp_per_min, 0);
    f.polymerase.analog_kcat = 0;
    const auto inhibitor = polymerase_flux::compete(f, 2, 2 * one, 1, 1, 2);
    EXPECT_EQ(inhibitor.analog_fraction, 0);
    EXPECT_NEAR(inhibitor.bp_per_min, 8, 1e-5);
}

TEST(ForkPolymerase, FundedBypassHoldsEnzymeAndLabelUntilExchange)
{
    constexpr real one = real(1 / molecules_per_fmol);
    fork_parameters f{.fmol_per_bp = one, .speed = 10};
    f.polymerase = {2, 1, 2, 12, 6};
    auto& t = f.tolerance;
    t.polymerase = 0;
    t.bound_polymerase = 1;
    t.tract_bp = 2;
    t.speed_bp_per_min = 100;
    t.handoff = true;
    t.handoff_per_mM_min = std::log(real(2));
    real pools[]{0, 4 * one, 4 * one};
    fork_response_state s{};
    s.engaged = s.polymerase_label.first = 4;
    fork_handoff_state handoff{};
    fork_response_step response{&s, pools, nullptr, 1 / pools[2]};
    response.handoff = &handoff;
    fork_label trace{.labeled = 4};
    fork_recovery_state recovery{};
    replication_forks sites{.fired = 2, .stalled = 4};
    replication_state dna{};
    replication_parameters r{.target = 100 * one};
    real free = 100 * one, drug{};
    replication_withdrawals step{};
    auto run = [&](int time) {
        sites.elongate(f, r, dna, free, &drug, 2, 0, 1, time, step, {}, &recovery,
                        {.label = &trace}, {}, response);
        EXPECT_NEAR(sites.active + sites.stalled, 4, 1e-5);
        EXPECT_NEAR((pools[0] + pools[1]) / one, 4, 1e-5);
        EXPECT_NEAR(pools[1] / one, s.engaged + handoff.waiting, 1e-5);
        EXPECT_NEAR((free + dna.incorporated) / one, 100, 1e-4);
    };
    run(0);
    EXPECT_NEAR(s.bypasses, 4, 1e-5);
    EXPECT_NEAR(handoff.waiting, 4, 1e-5);
    EXPECT_EQ(sites.active, 0);
    EXPECT_EQ(trace.first_resumed, 0);
    pools[2] = 0;
    run(1);
    EXPECT_EQ(sites.active, 0);
    EXPECT_NEAR(dna.progress / one, 8, 1e-5);
    pools[2] = 4 * one;
    run(2);
    EXPECT_NEAR(sites.active, 2, 1e-5);
    EXPECT_NEAR(handoff.returned, 2, 1e-5);
    EXPECT_NEAR(trace.first_resumed, 2, 1e-5);
    EXPECT_NEAR(dna.progress / one, 8, 1e-5);
    run(3);
    EXPECT_GT(dna.progress / one, 8);
    response.close(f);
    EXPECT_EQ(handoff.waiting, 0);
    EXPECT_EQ(pools[1], 0);
    EXPECT_NEAR(pools[0] / one, 4, 1e-5);
}

TEST(CountedBinding, PairNeedsTwoPartnersAndDissociationWaitsForAnOpeningComplex)
{
    constexpr real one = real(1 / molecules_per_fmol);
    // Two copies of pool 0 are needed for one complex in pool 1.
    const chemical_term terms[]{{0, 1}, {0, 1}, {1, 1}, {1, 1}, {0, 2}};
    const chemical_reaction reactions[]{
        {.first=0, .products=2, .end=3, .law=chemical_rate::mass_action, .rate=100, .counted=true, .count_key=9},
        {.first=3, .products=4, .end=5, .driver=1, .law=chemical_rate::first_order, .rate=100,
         .counted=true, .count_key=9}};
    const reaction_batch batch{reactions, terms, 2, 2, {}, primitives::AllocationPolicy::redistribute};
    const protein_synthesis_program program{.counted=true};
    for (real stock : {real(1), real(1.75), real(2), real(3), real(9)})
    {
        std::array<real, 10> data{stock * one, one};
        auto w = chemical_workspace::row(data.data(), 2, 2, true);
        const reaction_inputs inputs{.pools=w.opening, .inverse_volume=1 / one};
        synthesis_step step;
        ASSERT_TRUE(step.allocate(batch, w, program, inputs, nullptr, 1, 1, 0, 42, 7, 33));
        ASSERT_TRUE(step.products(batch, w, program));
        EXPECT_NEAR(w.remaining[1] / one, std::floor(stock / 2), 1e-5);
        EXPECT_NEAR(w.requests[1] / one, 1, 1e-5);
        EXPECT_NEAR((w.remaining[0] + 2 * w.remaining[1]) / one, stock + 2, 1e-5);
    }
}

TEST(CountedBinding, RareAssociationsDoNotDisappearBelowOneExpectedComplex)
{
    constexpr real one = real(1 / molecules_per_fmol);
    const chemical_term terms[]{{0, 1}, {0, 1}};
    const chemical_reaction reaction{.first=0, .products=2, .end=3, .law=chemical_rate::mass_action,
                                     .counted=true, .count_key=9};
    const real opening[]{10 * one};
    constexpr unsigned cells = 8192;
    unsigned opened = 0;
    for (unsigned cell = 0; cell < cells; ++cell)
    {
        real amount = one / 4;
        std::uint64_t count{};
        ASSERT_TRUE(counted_binding::sample(reaction, terms, opening, amount, 17, 0, cell, count));
        opened += count > 0;
        EXPECT_NEAR(amount / one, count, 1e-5);
    }
    // For N=10, correcting self-pairs gives a mean of 0.25 * 9/10.
    const auto expected = 1 - std::exp(-0.225);
    EXPECT_NEAR(double(opened) / cells, expected, 5 * std::sqrt(expected * (1 - expected) / cells));
}

TEST(CountedBinding, RoundingAnAssemblyDoesNotChargeUnrelatedDepletedPoolsAgain)
{
    const auto tiny = std::numeric_limits<real>::denorm_min();
    if (tiny == 0 || 3 * tiny == 0) GTEST_SKIP() << "Subnormal numbers disabled";
    // A pair of continuous reactions share the last three units of a pool.
    // Each individually rounded extent is two units. The joint debit is three.
    constexpr real one = real(1 / molecules_per_fmol);
    const chemical_term terms[]{{0, 1}, {0, 1}, {1, 1}, {1, 1}, {2, 1}};
    const chemical_reaction reactions[]{
        {.first=0, .products=1, .end=1}, {.first=1, .products=2, .end=2},
        {.first=2, .products=4, .end=5, .law=chemical_rate::mass_action, .counted=true, .count_key=9}};
    const reaction_batch batch{reactions, terms, 3, 3, {}, primitives::AllocationPolicy::redistribute};
    const protein_synthesis_program program{.counted=true};
    std::array<real, 15> data{3 * tiny, real(3.5) * one};
    auto w = chemical_workspace::row(data.data(), 3, 3, true);
    w.remaining[0] = w.opening[0];
    w.remaining[1] = w.opening[1];
    w.requests[0] = w.requests[1] = 2 * tiny;
    w.requests[2] = 2 * one;
    w.counted_requested[2] = 2;
    ASSERT_TRUE(batch.requests().share(w));
    EXPECT_EQ(w.remaining[0], 0);
    synthesis_step step;
    ASSERT_TRUE(step.whole_counted_events(batch, w, program, 17, 1, 1));
    ASSERT_TRUE(step.products(batch, w, program));
    EXPECT_EQ(w.remaining[0], 0);
    EXPECT_NEAR(w.remaining[1] / one, 1.5, 1e-5);
    EXPECT_NEAR(w.remaining[2] / one, 1, 1e-5);
}

TEST(PlateAttachment, TimeAboveTheFloorCannotBind)
{
    plate_parameters p{15, 10, 2, 1, true, false, true, true};
    auto cell = plate_attachment::seed(p);
    EXPECT_EQ(cell.transition(p, 1), 0);
    EXPECT_EQ(cell.gap_um, 5);
    const auto binds = cell.transition(p, 1);
    EXPECT_EQ(cell.gap_um, 0);
    EXPECT_NEAR(binds, (1 - std::exp(-1.5)) * 2 / 3, 1e-7);
    cell.attached = true;
    EXPECT_NEAR(cell.transition(p, 1), (1 - std::exp(-3.0)) / 3, 1e-7);
    plate_attachment daughter{};
    cell.divide(daughter, p);
    EXPECT_FALSE(cell.attached);
    EXPECT_FALSE(daughter.attached);
    cell.attached = true;
    cell.on_death(p);
    EXPECT_FALSE(cell.attached);
}

TEST(PlateAttachment, CountsConvergeToTheSameReversibleBindingLaw)
{
    const plate_parameters p{10, 8, real(0.4), real(0.1), true, false, false, false};
    constexpr unsigned count = 25000;
    const plate_wash wash{4, 1, 1, 0};
    for (const unsigned subdivisions : {1u, 4u, 16u})
    {
        unsigned retained = 0;
        for (unsigned id = 0; id < count; ++id)
        {
            auto cell = plate_attachment::seed(p);
            for (unsigned i = 0; i < 4 * subdivisions; ++i)
                cell.advance(p, real(1) / subdivisions, 17, i, id);
            retained += !cell.discarded(wash, 17, 4 * subdivisions, id);
        }
        const double expected = 0.8 * (1 - std::exp(-0.5 * (4 - 1.25)));
        EXPECT_NEAR(double(retained) / count, expected, 0.016);
    }
}

TEST(CellFootprint, IntegratesEqualTimeConstantsAndSplitsForceAtFixedHeight)
{
    spreading_parameters p{120, 400, 2, 2, 20};
    p.traction_min = 2;
    p.traction_pN_per_um2 = 100;
    auto cell = cell_footprint::seed(p, 1000, 6, true);
    for (int i = 0; i < 8; ++i)
        cell.advance(p, real(0.25), 1000, 6, true);
    const auto area = 400 - 280 / std::exp(1.);
    const auto force = 100 * (400 - 680 / std::exp(1.));
    EXPECT_NEAR(cell.area, area, area * 2e-6);
    EXPECT_NEAR(cell.traction, force, force * 2e-6);
    cell_footprint other;
    cell.divide(other, p, 500, 5, true);
    EXPECT_EQ(other.area, cell.area);
    EXPECT_EQ(other.traction, cell.traction);
    EXPECT_NEAR(cell.area + other.area, area, area * 2e-6);
    EXPECT_NEAR(cell.traction + other.traction, force, force * 2e-6);
    cell.advance(p, 100, 500, 5, true);
    EXPECT_EQ(cell.area, 250);
    cell.advance(p, 100, 500, 5, false);
    EXPECT_EQ(cell.traction, 0);
    EXPECT_NEAR(cell.radius(), 5, 1e-5);
    p.round_on_release = true;
    other.adjust(p, 500, 5, false);
    EXPECT_NEAR(other.radius(), 5, 1e-5);
    EXPECT_EQ(other.traction, 0);
}

TEST(LiveExtrusion, FirstReleaseCompetesWithUnbindingAndRebinding)
{
    // With equal attachment and release rates and no ordinary detachment,
    // an unbound cell must complete two successive exponential waits.
    const auto equal = floor_competition::rates(2, 0, 2, false);
    EXPECT_NEAR(equal.at(1, false).extruded, 1 - 3 * std::exp(-2.), 1e-14);
    EXPECT_NEAR(equal.at(1, false).unbound, std::exp(-2.), 1e-14);
    const auto wait = equal.onset(1 - 3 * std::exp(-2.), 3, false);
    EXPECT_NEAR(wait, 1, 4e-7);
    const auto competing = floor_competition::rates(0, 3, 2, true).at(1, true);
    EXPECT_NEAR(competing.extruded, 0.4 * (1 - std::exp(-5.)), 1e-14);
    EXPECT_NEAR(competing.unbound, 0.6 * (1 - std::exp(-5.)), 1e-14);
}

TEST(LiveExtrusion, OneStrokeSurvivesLossOfTheTriggerAndThenSettles)
{
    plate_parameters p{0, 4, 1000, 0, true, true, false, true};
    p.extrusion = {1000, 1, 2, 6, 3};
    auto cell = plate_attachment::seed(p);
    live_extrusion stroke{};
    EXPECT_LT(stroke.advance(cell, p, 0, 1, 17, 0, 1), 0);
    EXPECT_TRUE(cell.attached);
    const auto onset = stroke.advance(cell, p, 1, 1, 17, 1, 1);
    ASSERT_GE(onset, 0);
    ASSERT_LT(onset, 1);
    EXPECT_FALSE(cell.attached);
    EXPECT_NEAR(cell.gap_um, 3 * (1 - onset), 1e-6);
    EXPECT_NEAR(cell.gap_um + stroke.remaining_um, 6, 1e-6);
    EXPECT_LT(stroke.advance(cell, p, 0, 2, 17, 2, 1), 0);
    EXPECT_NEAR(cell.gap_um, 6 - 4 * (1 - onset), 2e-6);
    EXPECT_EQ(stroke.remaining_um, 0);
    EXPECT_LT(stroke.advance(cell, p, 0, 1, 17, 3, 1), 0);
    EXPECT_TRUE(cell.attached);
    EXPECT_EQ(cell.gap_um, 0);
}

TEST(ReactionPrimitives, ConservedProductsPreserveBothSupplyPolicies)
{
    static_assert(!std::is_convertible_v<primitives::FieldId, primitives::PoolColumn>);
    static_assert(!std::is_convertible_v<primitives::SpeciesId, primitives::PoolColumn>);
    const chemical_term terms[]{{0, 1}, {2, 1}, {0, 1}, {1, 1}, {3, 1}};
    const chemical_reaction routes[]{{.first=0, .products=1, .end=2}, {.first=2, .products=4, .end=5}};
    for (bool reverse : {false, true})
        for (bool redistribute : {false, true})
            for (real available : {real(0), real(0.1), real(1)})
            {
                const chemical_reaction ordered[]{routes[reverse], routes[!reverse]};
                const reaction_batch batch{ordered, terms, 2, 4, {}, primitives::AllocationPolicy::redistribute};
                std::array<real, 14> data{1, available};
                const auto row = chemical_workspace::row(data.data(), 4, 2);
                row.remaining[0] = 1;
                row.remaining[1] = available;
                row.requests[0] = row.requests[1] = 1;
                const auto requests = batch.requests();
                ASSERT_TRUE(redistribute ? requests.share(row) : requests.legacy(row));
                const real q = std::min(real(0.5), available);
                const real p = redistribute ? 1 - q : real(0.5);
                EXPECT_NEAR(row.requests[reverse], p, 1e-6);
                EXPECT_NEAR(row.requests[!reverse], q, 1e-6);
                synthesis_step step{};
                ASSERT_TRUE(step.products(batch, row, {}));
                EXPECT_NEAR(row.remaining[2], p, 1e-6);
                EXPECT_NEAR(row.remaining[3], q, 1e-6);
                EXPECT_NEAR(row.remaining[0] + row.remaining[2] + row.remaining[3], 1, 1e-6);
                EXPECT_NEAR(row.remaining[1] + row.remaining[3], available, 1e-6);
            }
}

static_assert(!std::is_default_constructible_v<reaction_batch>);
static_assert(!std::is_constructible_v<reaction_batch, chemical_reaction*, chemical_term*, unsigned, unsigned, origin_licensing>);
static_assert(std::is_const_v<std::remove_reference_t<decltype(std::declval<chemistry_program&>().reactions()[0])>>);

TEST(ReactionAllocation, OnlySharedOpeningResourcesPropagateRedistribution)
{
    using primitives::AllocationPolicy;
    enum class Extra { none, translation, counted, connected };
    for (auto extra : {Extra::none, Extra::translation, Extra::counted, Extra::connected})
    {
        chemistry_program chemistry;
        auto& profile = chemistry.profiles.emplace_back();
        profile.species_count = 5;
        // Two unit requests for A. Only the first requires scarce B.
        using namespace PhysiCell::chemistry_setup;
        Microenvironment field;
        PhysiCell::Intracellular_Chemistry network;
        network.species.resize(5);
        Species_Indices indices;
        Chemistry_Inputs inputs{field, network, indices};
        Reaction_Builder builder{chemistry, inputs};
        builder.emit("limited", {.law = chemical_rate::constant, .rate = 1}, {{0, 1}, {1, 1}}, {});
        builder.emit("other", {.law = chemical_rate::constant, .rate = 1}, {{0, 1}}, {});
        if (extra == Extra::translation || extra == Extra::connected)
        {
            profile.synthesis = {.energy = 2, .spent = 3, .amino = extra == Extra::connected ? 1u : 4u,
                                 .reference_volume = 1, .capacity = 1};
            builder.emit("translation", {.law = chemical_rate::constant,
                .rate = extra == Extra::connected ? real(0) : real(1), .action = production_action::synthesis,
                .residues = 1}, {{profile.synthesis.amino, 1}, {2, 1}}, {});
        }
        if (extra == Extra::counted)
        {
            profile.synthesis.counted = true;
            builder.emit("counted", {.law = chemical_rate::constant,
                .rate = real(5 / molecules_per_fmol), .action = production_action::transcription, .counted = true},
                {}, {{4, 1}});
        }
        profile.reaction_count = chemistry.reactions().size();
        Reaction_Builder::resolve_allocation(chemistry, profile);
        const bool connected = extra == Extra::connected;
        EXPECT_EQ(profile.allocation, connected ? AllocationPolicy::redistribute :
                  extra == Extra::none ? AllocationPolicy::proportional : AllocationPolicy::mixed);
        std::array<real, 21> data{1, real(0.1), 1, 0, 1};
        auto w = chemical_workspace::row(data.data(), 5, profile.reaction_count, profile.synthesis.counted);
        reaction_batch batch{chemistry.reactions().data(), chemistry.terms().data(), profile.reaction_count,
                             5, {}, profile.allocation};
        synthesis_step step;
        ASSERT_TRUE(step.allocate(batch, w, profile.synthesis, {w.opening, 1}, nullptr, 1, 1, 0));
        ASSERT_TRUE(step.products(batch, w, profile.synthesis));
        EXPECT_NEAR(w.requests[0], 0.1, 1e-6);
        EXPECT_NEAR(w.requests[1], connected ? 0.9 : 0.5, 1e-6);
        EXPECT_NEAR(w.remaining[0], connected ? 0 : 0.4, 1e-6);
        EXPECT_NEAR(w.remaining[1], 0, 1e-6);
        if (extra == Extra::translation) EXPECT_EQ(w.requests[2], 1);
        if (profile.allocation == AllocationPolicy::mixed)
            EXPECT_NE(PhysiCell::Chemistry_Layout(chemistry).profiles.find("\"allocation\":\"mixed\""), std::string::npos);
    }
}

TEST(ReactionAllocation, GeneratedOpeningGraphsAndPackedProfiles)
{
    using namespace PhysiCell::chemistry_setup;
    using primitives::AllocationPolicy;
    Microenvironment field;
    PhysiCell::Intracellular_Chemistry network;
    network.species.resize(6);
    network.record_fluxes = true;
    Species_Indices indices;
    Chemistry_Inputs inputs{field, network, indices};

    // Three consumers independently choose any subset of three opening pools.
    // All make the same product. The zero-rate middle edge still connects pools.
    for (unsigned graph = 0; graph < 512; ++graph)
    {
        const unsigned masks[]{graph & 7, (graph >> 3) & 7, graph >> 6};
        for (unsigned seed : {1u, 2u, 8u})
        {
            // Independent breadth-first search over consumer adjacency.
            std::array<bool, 3> reached{};
            std::vector<unsigned> queue;
            for (unsigned i = 0; i < 3; ++i)
                if (seed == 8 ? i == 0 : (masks[i] & seed) != 0)
                {
                    queue.push_back(i);
                    reached[i] = true;
                }
            for (std::size_t head = 0; head < queue.size(); ++head)
                for (unsigned i = 0; i < 3; ++i)
                    if (!reached[i] && (masks[i] & masks[queue[head]]))
                    {
                        reached[i] = true;
                        queue.push_back(i);
                    }

            chemistry_program program;
            std::set<std::string> labels;
            for (unsigned type : {0u, 1u})
            {
                auto& profile = program.profiles.emplace_back();
                profile.species_count = 6;
                profile.reaction_first = type * 3;
                profile.reaction_count = 3;
                if (seed == 8) profile.synthesis.counted = true;
                else profile.synthesis = {.energy = seed == 1 ? 0u : 4u, .spent = 5, .amino = seed == 2 ? 1u : 4u};
                Reaction_Builder builder{program, inputs};
                for (unsigned r = 0; r < 3; ++r)
                {
                    const auto i = type ? 2 - r : r;
                    Reaction_Builder::Terms reactants;
                    for (unsigned pool = 0; pool < 3; ++pool)
                        if (masks[i] & (1u << pool)) reactants.emplace_back(pool, 1);
                    builder.emit(std::to_string(i), {.law = chemical_rate::constant, .rate = real(i != 1),
                                 .counted = seed == 8 && i == 0}, reactants, {{3, 1}});
                }
                Reaction_Builder::resolve_allocation(program, profile);
                builder.finish(profile, std::to_string(type), labels);
                EXPECT_EQ(profile.allocation, queue.size() == 3 ? AllocationPolicy::redistribute : AllocationPolicy::mixed);
                ASSERT_EQ(program.flux_names().size(), profile.flux_first + 3 + (seed == 8 ? 0 : 5));
                for (unsigned r = 0; r < 3; ++r)
                {
                    const auto i = type ? 2 - r : r;
                    const auto& reaction = program.reactions().at(profile.reaction_first + r);
                    EXPECT_EQ(program.flux_names().at(profile.flux_first + r), std::to_string(type) + "." + std::to_string(i));
                    EXPECT_EQ(reaction.redistribute, reached[i]);
                    EXPECT_LE(reaction.first, reaction.products);
                    EXPECT_EQ(reaction.products + 1, reaction.end);
                    ASSERT_LE(reaction.end, program.terms().size());
                    EXPECT_LE(reaction.regulators.first, reaction.regulators.end);
                    EXPECT_LE(reaction.regulators.end, program.regulators.size());
                    for (auto j = reaction.first; j < reaction.end; ++j)
                    {
                        const auto term = program.terms()[j];
                        EXPECT_LT(term.species.value, profile.species_count);
                        EXPECT_EQ(term.coefficient, 1);
                    }
                }
            }
        }
    }
}

TEST(ReactionAllocation, ProductsAreNotOpeningSupply)
{
    const chemical_term terms[]{{0, 1}, {1, 1}, {1, 1}, {2, 1}};
    const chemical_reaction routes[]{
        {.first=0, .products=1, .end=2, .law=chemical_rate::constant, .rate=1},
        {.first=2, .products=3, .end=4, .law=chemical_rate::constant, .rate=1}};
    for (auto policy : {primitives::AllocationPolicy::proportional, primitives::AllocationPolicy::redistribute})
    {
        const reaction_batch batch{routes, terms, 2, 3, {}, policy};
        std::array<real, 11> data{1};
        auto w = chemical_workspace::row(data.data(), 3, 2);
        for (int tick = 0; tick != 2; ++tick)
        {
            synthesis_step step{};
            ASSERT_TRUE(step.allocate(batch, w, {}, {w.opening, 1}, nullptr, 1, 1, 0));
            ASSERT_TRUE(step.products(batch, w, {}));
            EXPECT_EQ(w.remaining[0], 0);
            EXPECT_EQ(w.remaining[1], 1 - tick);
            EXPECT_EQ(w.remaining[2], tick);
            std::copy_n(w.remaining, 3, w.opening);
        }
    }
}

TEST(ReactionBuilder, RejectsIdentityCollisionsEvenWithoutReadoutsAndInvalidAuxiliaryTerms)
{
    using namespace PhysiCell::chemistry_setup;
    Microenvironment field;
    PhysiCell::Intracellular_Chemistry network;
    Species_Indices indices;
    Chemistry_Inputs inputs{field, network, indices};
    for (bool enabled : {false, true})
    {
        network.record_fluxes = enabled;
        chemistry_program program;
        Reaction_Builder builder{program, inputs};
        PhysiCell::Intracellular_Reaction authored{};
        authored.name = "synthesize_P";
        builder.emit(authored.name, {}, {}, {}, &authored);
        EXPECT_THROW(builder.emit("synthesize_P", {}, {}, {}), std::invalid_argument);
        EXPECT_THROW(Reaction_Builder::append_replication_term(program, 0, 1), std::invalid_argument);
        program.pool_names.emplace_back("base");
        EXPECT_THROW(Reaction_Builder::append_replication_term(program, 0, 0), std::invalid_argument);
        EXPECT_THROW(Reaction_Builder::append_replication_term(program, 0, NAN), std::invalid_argument);
        EXPECT_TRUE(program.terms().empty());
    }
}
