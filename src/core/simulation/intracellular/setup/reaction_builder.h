#pragma once

#include "simulation/intracellular/setup/inputs.h"
#include "simulation/population/setup_data.h"

#include <cmath>
#include <utility>
#include <vector>

namespace PhysiCell::chemistry_setup
{
struct Reaction_Id
{
    unsigned int index;
    const Intracellular_Reaction* authored;
};

// Scoped to a cell type. Device indices are absolute, readouts follow emission order.
struct Reaction_Builder
{
    using Terms = std::vector<std::pair<unsigned int, BioFVM::real>>;

    BioFVM::chemistry_program& program;
    const Chemistry_Inputs& inputs;
    std::map<std::string, Reaction_Id> identities;
    std::vector<std::string> names;

    unsigned int species(const std::string& name) const
    {
        const auto found = inputs.indices.find(name);
        if (found == inputs.indices.end() || found->second.value >= inputs.chemistry.species.size())
            throw std::invalid_argument("Unknown species " + name + " in reaction");
        return found->second.value;
    }

    Reaction_Id emit(const std::string& name, BioFVM::chemical_reaction reaction,
                     const Terms& reactants, const Terms& products, const Intracellular_Reaction* authored = nullptr)
    {
        const Reaction_Id id{checked_index(program.reactions.size(), "Chemical reaction count"), authored};
        if (name.empty() || !identities.emplace(name, id).second)
            throw std::invalid_argument("Duplicate reaction readout " + name);
        for (auto index : {reaction.driver, reaction.inhibitor, reaction.catalyst})
            if (index != BioFVM::no_chemical_index && index >= inputs.chemistry.species.size())
                throw std::invalid_argument("Invalid species in " + name);
        if (reaction.regulators.first > reaction.regulators.end || reaction.regulators.end > program.regulators.size())
            throw std::invalid_argument("Invalid regulator range in " + name);
        const auto append = [&](const Terms& terms) {
            for (const auto& [index, coefficient] : terms)
            {
                if (index >= inputs.chemistry.species.size() || !std::isfinite(coefficient) || coefficient <= 0)
                    throw std::invalid_argument("Invalid chemical term in " + name);
                checked_index(program.terms.size(), "Chemical term count");
                program.terms.push_back({index, coefficient});
            }
            return checked_index(program.terms.size(), "Chemical term end");
        };
        reaction.first = checked_index(program.terms.size(), "Chemical term offset");
        reaction.products = append(reactants);
        reaction.end = append(products);
        program.reactions.push_back(reaction);
        names.push_back(name);
        return id;
    }
};
}
