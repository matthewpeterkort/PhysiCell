#include "simulation/intracellular/setup/pack.h"
#include "simulation/cell/model/cell_definitions.h"
#include "simulation/cell/model/constants.h"
#include "simulation/intracellular/model/network.h"
#include "simulation/field/host/microenvironment.h"
#include "simulation/population/setup_data.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace PhysiCell::chemistry_setup
{
using namespace BioFVM;

void pack_chromatin(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile)
{
    const auto& reactions = inputs.chemistry.reactions;
    profile.locus_first = checked_index(program.loci.size(), "Locus offset");
    for (const auto& c : inputs.chemistry.chromatin)
    {
        auto& names = program.locus_names;
        const auto found = std::find(names.begin(), names.end(), c.name);
        const auto column = checked_index(found - names.begin(), "Chromatin column");
        if (found == names.end()) names.push_back(c.name);
        const auto index = checked_index(program.loci.size(), "Locus index");
        program.loci.push_back({column, real(c.initial_reversible), real(c.initial_persistent),
            real(c.write_per_min), real(c.lock_per_min), real(c.reopen_per_min), real(c.erase_per_min),
            real(c.accessible_output), real(c.reversible_output), real(c.persistent_output), real(c.maintenance),
            inputs.pack(program, c.writer), inputs.pack(program, c.eraser)});
        for (const auto& target : c.transcription)
        {
            const auto it = std::find_if(reactions.begin(), reactions.end(),
                                         [&](const auto& r) { return r.name == target; });
            if (it == reactions.end() || it->products.empty())
                throw std::invalid_argument("Chromatin must control message production " + target);
            for (const auto& product : it->products)
            {
                inputs.internal(product.first);
                for (const auto* group : {&c.writer, &c.eraser})
                    for (const auto& signal : *group)
                        if (signal.source == "species" && signal.name == product.first)
                            throw std::invalid_argument("Circular chromatin control of " + product.first);
            }
            auto& reaction = program.reactions[profile.reaction_first + (it - reactions.begin())];
            if (reaction.variation.capacity || reaction.locus != no_chemical_index)
                throw std::invalid_argument("Duplicate transcription control " + target);
            reaction.locus = index;
        }
    }
    profile.locus_end = checked_index(program.loci.size(), "Locus count");
}
}
