#pragma once

#include "simulation/intracellular/setup/reaction_builder.h"
#include "simulation/population/setup_data.h"

#include <vector>

namespace PhysiCell::chemistry_setup
{
// Only opening reactants connect competitors. Products become available after commit.
inline void Reaction_Builder::resolve_allocation(BioFVM::chemistry_program& program, BioFVM::chemical_profile& profile)
{
    using namespace BioFVM;
    using primitives::AllocationPolicy;
    const auto& plan = profile.synthesis;
    if (!plan.enabled() && !plan.counted)
        return;
    std::vector<bool> shared(profile.species_count);
    if (plan.enabled())
        shared.at(plan.energy) = true;
    if (plan.translates())
        shared.at(plan.amino) = true;

    unsigned int competing = 0;
    bool changed;
    do
    {
        changed = false;
        for (unsigned int i = 0; i < profile.reaction_count; ++i)
        {
            auto& reaction = program.reactions_.at(profile.reaction_first + i);
            if (reaction.redistribute)
                continue;
            bool participates = reaction.counted || reaction.action == production_action::synthesis;
            for (auto j = reaction.first; j < reaction.products; ++j)
                participates |= shared.at(program.terms()[j].species.value);
            if (!participates)
                continue;
            reaction.redistribute = true;
            ++competing;
            for (auto j = reaction.first; j < reaction.products; ++j)
            {
                const auto pool = program.terms()[j].species.value;
                changed |= !shared[pool];
                shared[pool] = true;
            }
        }
    } while (changed);
    profile.allocation = competing == profile.reaction_count ? AllocationPolicy::redistribute : AllocationPolicy::mixed;
}
}
