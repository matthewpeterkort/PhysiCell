#pragma once

#include "simulation/cell/expression/parameters.h"
#include "simulation/primitives/reactions/term.h"
#include "simulation/primitives/quantities/compartment.h"

namespace BioFVM
{
using chemical_term = primitives::StoichiometricTerm;
using primitives::chemical_rate;

enum class reaction_cycle_state : unsigned char { any, cycling, quiescent };

struct chemical_reaction
{
    unsigned int first, products, end;
    unsigned int driver = no_chemical_index, inhibitor = no_chemical_index;
    chemical_rate law;
    reaction_cycle_state cycle_state{};
    primitives::Compartment measure{}, inhibition_measure{};
    real rate, half, inhibition_half;
    unsigned int phase = no_chemical_index;
    regulator_range regulators;
    unsigned int catalyst = no_chemical_index;
    production_action action{};
    unsigned int priority{};
    real residues{};
    bool structural{};
    unsigned int generation = no_chemical_index;
    production_variation_parameters variation{};
    bool counted{}, redistribute{};
    unsigned int count_key{};
    unsigned int locus = no_chemical_index;
};
}
