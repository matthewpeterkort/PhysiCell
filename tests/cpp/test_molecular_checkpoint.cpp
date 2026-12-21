#include "simulation/cell/dna_damage.h"
#include "simulation/cell/molecular_checkpoint.h"
#include "simulation/cell/reaction_kinetics.h"
#include "simulation/cell/replication_forks.h"
#include "simulation/cell/intrinsic_apoptosis.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>

using namespace BioFVM;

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

TEST(OriginFiring, AlternativeRoutesCanInitiateIndependentlyWithoutCreatingDNA)
{
    const std::array<real, 3> pools{1, 2, 0};
    fork_parameters p{.entry = 0, .licensing = 0, .early = 1, .late = 2, .origins = 10,
                      .phosphorylate = 2, .early_rate = 1, .late_rate = 3};
    replication_forks sites;
    const auto rate = sites.firing_rate(p, pools.data(), 1, 1);
    EXPECT_NEAR(sites.phosphorylated, 1 - std::exp(-2.0), 1e-6);
    sites.arm(0.5);
    EXPECT_TRUE(sites.initiate(p, rate, 1, 5));
    EXPECT_NEAR(sites.firing_time, 5 + std::log(2.0) / (10 * rate), 1e-7);
    EXPECT_EQ(sites.fired, 1);
    EXPECT_EQ(sites.active, 2);
    EXPECT_FALSE(sites.initiate(p, rate, 1, 6));
    EXPECT_EQ(sites.synthesis_time, -1);
    const std::array<real, 3> alternative{0, 2, 1};
    replication_forks late;
    EXPECT_EQ(late.firing_rate(p, alternative.data(), 1, 1), 3);
    p.late = no_chemical_index;
    EXPECT_EQ(late.firing_rate(p, alternative.data(), 1, 1), 0);
    EXPECT_FALSE(late.initiate(p, 0, 1, 5));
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
        const auto pulse = forks.elongate(p, r, state, nucleotide, &analog, 0, 1, 0, step);
        EXPECT_EQ(pulse.analog, real(0.25));
        EXPECT_EQ(state.progress, 1);
        EXPECT_EQ(forks.stalled, 2);
        EXPECT_EQ(forks.active, 0);
        EXPECT_EQ(analog + state.analog_incorporated, 1);
        EXPECT_EQ(nucleotide + state.incorporated, 3);
        p.restart = recovers ? real(std::log(2.0)) : 0;
        forks.elongate(p, r, state, nucleotide, nullptr, 0, 1, 1, step);
        EXPECT_EQ(state.progress, 1);
        EXPECT_NEAR(forks.restarted, recovers ? 1 : 0, 1e-6);
        EXPECT_EQ(forks.fired, 1);
        forks.elongate(p, r, state, nucleotide, nullptr, real(std::log(2.0)), 1, 2, step);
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
        const auto delta = sites.elongate(p, r, state, pool, nullptr, 0, 1, 0, step);
        EXPECT_EQ(delta.collapsed, 2);
        EXPECT_EQ(pool, 1);
        EXPECT_EQ(state.incorporated, 0);
        EXPECT_EQ(sites.unresolved_bp, 16);
        EXPECT_FALSE(sites.blocks_exit(p, r, state));
        const auto sister = sites.split(p, reverse);
        EXPECT_EQ(sister.inherited_bp + sites.inherited_bp, 16);
        EXPECT_EQ(sister.inherited_bp, reverse ? 12 : 4);
        EXPECT_FALSE(sites.initiate(p, 100, 1, 1));
        sites.fill_gaps(p, state, pool, 1, step.nucleotide);
        EXPECT_EQ(sites.repaired_bp, 4);
        EXPECT_EQ(sites.inherited_bp + sites.repaired_bp + sister.inherited_bp, 16);
        EXPECT_EQ(pool, 0);
        EXPECT_EQ(state.incorporated, 1);
        EXPECT_EQ(state.progress, 0);
        sites.fill_gaps(p, state, pool, 1, step.nucleotide);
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
