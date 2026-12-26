#include "simulation/intracellular/records/profile.h"
#include "simulation/intracellular/records/reaction_inputs.h"
#include "simulation/cell/rules/evaluate.h"
#include "simulation/primitives/regulation/factor_product.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

using namespace BioFVM;

TEST(Regulation, OrderedFactorsDifferFromBehaviorRules)
{
    const chemical_regulator chemicals[]{{regulator_source::pressure, true, 0, 1, 1},
                                         {regulator_source::pressure, true, 0, 1, 1}};
    const reaction_inputs inputs{.pressure = 1};
    EXPECT_EQ(inputs.modulation(nullptr, {}), 1);
    EXPECT_EQ(inputs.modulation(chemicals, {0, 2}), real(0.25));
    const gpu_rule_signal signals[]{{1, 1, 1, 0, true, false}, {1, 1, 1, 0, true, false}};
    const gpu_rule rule{0, 0, 1, 0, 2};
    EXPECT_EQ(evaluate_rule(signals, rule, false, [](auto) { return real(1); }), real(2) / 3);
}

TEST(Regulation, SignalValueAndDirection)
{
    for (const bool activates : {false, true})
        for (const real hill : {real(1), real(2), real(2.3)})
            for (const real value : {real(-1), real(0), real(0.5), real(1), real(10)})
            {
                const chemical_regulator factor{regulator_source::pressure, activates, 0, 1, hill};
                const reaction_inputs inputs{.pressure = value};
                const double raised = value > 0 ? std::pow(double(value), double(hill)) : 0;
                const double expected = (activates ? raised : 1) / (1 + raised);
                EXPECT_NEAR(inputs.modulation(&factor, {0, 1}), expected, 4 * std::numeric_limits<real>::epsilon());
            }
}

TEST(Regulation, StopsReadingAfterAbsentActivator)
{
    const chemical_regulator factors[]{{regulator_source::species, false, 0, 1, 1},
                                       {regulator_source::species, true, 1, 1, 1},
                                       {regulator_source::species, false, 2, 1, 1}};
    struct Reader
    {
        unsigned int& reads;

        real signal(const chemical_regulator& factor) const
        {
            EXPECT_EQ(factor.index, reads++);
            return 0;
        }
    };
    unsigned int reads = 0;
    const real product = primitives::factor_product(factors, 0, 3, Reader{reads});
    EXPECT_EQ(product, 0);
    EXPECT_EQ(reads, 2u);
}

static_assert(sizeof(chemical_regulator) == (sizeof(real) == 4 ? 16 : 24));
static_assert(sizeof(chemical_profile) == (sizeof(real) == 4 ? 888 : 1344));
