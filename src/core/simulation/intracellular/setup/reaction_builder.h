#pragma once

#include "simulation/intracellular/setup/inputs.h"
#include "simulation/population/setup_data.h"

#include <cmath>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace PhysiCell::chemistry_setup
{
// Scoped to a cell type. Device indices are absolute, readouts follow emission order.
struct Reaction_Builder
{
    using Terms = std::vector<std::pair<unsigned int, BioFVM::real>>;

    BioFVM::chemistry_program& program;
    const Chemistry_Inputs& inputs;

  private:
    struct Reaction_Id
    {
        unsigned int index;
        const Intracellular_Reaction* authored;
    };
    std::map<std::string, Reaction_Id> identities;
    std::vector<std::string> names;

  public:
    Reaction_Builder(BioFVM::chemistry_program& output, const Chemistry_Inputs& source)
        : program(output), inputs(source) {}
    Reaction_Builder(const Reaction_Builder&) = delete;

    void pack_gene_expression(BioFVM::chemical_profile& profile);
    void pack_chromatin(BioFVM::chemical_profile& profile);
    static void pack_pore_assembly(BioFVM::chemistry_program&, const Chemistry_Inputs&, BioFVM::chemical_profile&);
    static void resolve_allocation(BioFVM::chemistry_program&, BioFVM::chemical_profile&);

    // Replication uses global pool columns, unlike local reaction species.
    static void append_replication_term(BioFVM::chemistry_program& output, unsigned int column, BioFVM::real amount)
    {
        if (column >= output.pool_names.size() || !std::isfinite(amount) || amount <= 0)
            throw std::invalid_argument("Invalid replication term");
        checked_index(output.terms_.size() + 1, "Replication term end");
        output.terms_.push_back({column, amount});
    }

    void finish(BioFVM::chemical_profile& profile, const std::string& cell, std::set<std::string>& labels) const
    {
        if (names.size() != profile.reaction_count || program.reactions_.size() - profile.reaction_first != names.size())
            throw std::logic_error("Packed reaction identity count mismatch for " + cell);
        if (!inputs.chemistry.record_fluxes || (names.empty() && !profile.synthesis.enabled())) return;
        profile.flux_first = checked_index(program.flux_names_.size(), "Chemical flux offset");
        const auto add = [&](const std::string& name) {
            const auto label = cell + "." + name;
            if (!labels.insert(label).second)
                throw std::invalid_argument("Duplicate reaction readout " + label);
            checked_index(program.flux_names_.size(), "Chemical flux count");
            program.flux_names_.push_back(label);
        };
        for (const auto& name : names) add(name);
        if (profile.synthesis.enabled())
            for (const auto suffix : {"atp_recharged", "atp_unused", "maintenance_paid", "maintenance_unmet",
                                      "translation_capacity"})
                add(suffix);
    }

    unsigned int species(const std::string& name) const
    {
        const auto found = inputs.indices.find(name);
        if (found == inputs.indices.end() || found->second.value >= inputs.chemistry.species.size())
            throw std::invalid_argument("Unknown species " + name + " in reaction");
        return found->second.value;
    }

    void emit(const std::string& name, BioFVM::chemical_reaction reaction,
              const Terms& reactants, const Terms& products, const Intracellular_Reaction* authored = nullptr)
    {
        const Reaction_Id id{checked_index(program.reactions_.size(), "Chemical reaction count"), authored};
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
                checked_index(program.terms_.size(), "Chemical term count");
                program.terms_.push_back({index, coefficient});
            }
            return checked_index(program.terms_.size(), "Chemical term end");
        };
        reaction.first = checked_index(program.terms_.size(), "Chemical term offset");
        reaction.products = append(reactants);
        reaction.end = append(products);
        program.reactions_.push_back(reaction);
        names.push_back(name);
    }
};
}
