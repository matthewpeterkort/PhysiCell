#pragma once

#include "simulation/population_setup.h"
#include "simulation/population.h"

#include <cstddef>
#include <vector>

namespace PhysiCell
{
struct Behavior_Descriptor;

BioFVM::rule_target interaction_target(const Behavior_Descriptor& behavior);
void enable_variable_attacks(BioFVM::Population_Setup& initial);

// CSV columns and distributions arrive in different orders. Stage by column
// until all source types have their final rate layout, then pack in slot order.
class Initial_Rates
{
    std::vector<std::vector<BioFVM::real>> columns;

public:
    void set(BioFVM::Population_Setup& initial, std::size_t slot, BioFVM::rule_target target,
             BioFVM::real value, BioFVM::real base);
    void pack(BioFVM::Population_Setup& initial);
};
}
