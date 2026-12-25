#include "simulation/intracellular/setup/pack.h"
#include "simulation/intracellular/setup/expression/packing.h"
#include "simulation/intracellular/setup/inventory.h"
#include "simulation/cell/model/cell_definitions.h"
#include "simulation/intracellular/model/network.h"
#include "simulation/field/host/microenvironment.h"
#include "simulation/population/setup_data.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace PhysiCell::chemistry_setup
{
using namespace BioFVM;

static void pack_reactions(Reaction_Builder& builder, const Protein_Packing& proteins)
{
    const auto& inputs = builder.inputs;
    const auto& chemistry = inputs.chemistry;
    for (const auto& source : chemistry.reactions)
    {
        chemical_reaction reaction{};
        const auto law = source.law;
        if (law == "constant") reaction.law = chemical_rate::constant;
        else if (law == "first_order") reaction.law = chemical_rate::first_order;
        else if (law == "saturation") reaction.law = chemical_rate::saturation;
        else if (law == "permeation") reaction.law = chemical_rate::permeation;
        else if (law == "enzyme")
        {
            reaction.law = chemical_rate::enzyme;
            reaction.catalyst = inputs.internal(source.catalyst);
        }
        else if (law == "mass_action") reaction.law = chemical_rate::mass_action;
        else throw std::invalid_argument("Unknown chemical rate law " + law);
        reaction.generation = source.generation.value_or(no_chemical_index);
        if (source.phase)
            reaction.phase = inputs.phase(*source.phase);
        if (source.quiescent.has_value())
        {
            const auto& gate = chemistry.molecular_checkpoint;
            if (!gate || (*source.quiescent && source.phase && *source.phase != gate->phase))
                throw std::invalid_argument("Reaction cycle_state requires a compatible molecular checkpoint in " + source.name);
            reaction.cycle_state = *source.quiescent ? reaction_cycle_state::quiescent : reaction_cycle_state::cycling;
        }
        reaction.regulators = inputs.pack(builder.program, source.regulators);
        reaction.driver = source.driver.empty() ? no_chemical_index : builder.species(source.driver);
        reaction.inhibitor = source.inhibitor.empty() ? no_chemical_index : builder.species(source.inhibitor);
        if (reaction.driver == no_chemical_index && (reaction.law == chemical_rate::saturation ||
            reaction.law == chemical_rate::enzyme || reaction.law == chemical_rate::permeation ||
            reaction.law == chemical_rate::first_order))
            throw std::invalid_argument("Missing driver in " + source.name);
        if (reaction.inhibitor != no_chemical_index)
            reaction.inhibition_measure = chemistry.species[reaction.inhibitor].compartment;
        if (reaction.law == chemical_rate::saturation || reaction.law == chemical_rate::enzyme)
            reaction.measure = chemistry.species[reaction.driver].compartment;
        if (reaction.law == chemical_rate::mass_action)
        {
            reaction.measure = chemistry.species[builder.species(source.reactants.front().first)].compartment;
            if (chemistry.species[builder.species(source.reactants.back().first)].compartment != reaction.measure)
                throw std::invalid_argument("Mass-action reactants must share one compartment in " + source.name);
        }
        reaction.rate = source.rate;
        if (reaction.law == chemical_rate::permeation)
        {
            const auto& origin = chemistry.species[reaction.driver];
            const auto& destination = chemistry.species[builder.species(source.products.front().first)];
            using primitives::Compartment;
            if (origin.compartment == Compartment::cell || destination.compartment == Compartment::cell ||
                origin.compartment == destination.compartment || origin.inventory.empty())
                throw std::invalid_argument("Permeation requires distinct local compartments and a conserved inventory in " +
                                            source.name);
            reaction.measure = origin.compartment;
            // P (um/min) * A (um2) * concentration (mM) * 1e-3 gives fmol/min.
            const auto coefficient = source.rate * source.area_um2 * 1e-3;
            if (coefficient > largest_real || (source.rate && !std::isnormal(real(coefficient))))
                throw std::invalid_argument("Unrepresentable permeation coefficient in " + source.name);
            reaction.rate = real(coefficient);
        }
        reaction.half = source.half;
        reaction.inhibition_half = source.inhibition_half;
        std::map<std::string, std::pair<double, double>> balance;
        const auto resolve = [&](const Chemical_Terms& terms, bool products) {
            Reaction_Builder::Terms resolved;
            for (const auto& [name, coefficient] : terms)
            {
                const auto index = builder.species(name);
                // Expand identical binding partners once so the kernel evaluates k [A] [A].
                const bool dimer = !products && reaction.law == chemical_rate::mass_action && coefficient == 2;
                if (dimer)
                    resolved.emplace_back(index, 1);
                resolved.emplace_back(index, dimer ? real(1) : real(coefficient));
                for (const auto& [inventory, weight] : inventory_of(chemistry, index, proteins.config))
                    (products ? balance[inventory].second : balance[inventory].first) += coefficient * weight;
            }
            return resolved;
        };
        const auto reactants = resolve(source.reactants, false);
        auto products = resolve(source.products, true);
        if (const auto found = proteins.bound_turnover.find(source.name); found != proteins.bound_turnover.end())
        {
            const auto& turnover = found->second;
            if (turnover.recovered > 0)
                products.emplace_back(turnover.amino, real(turnover.recovered));
            reaction.action = production_action::bound_turnover;
            reaction.residues = real(turnover.residues);
            reaction.structural = turnover.structural;
        }
        if (!source.external)
            for (const auto& [inventory, amount] : balance)
                if ((!proteins.bound_turnover.contains(source.name) ||
                     inventory != proteins.bound_turnover.at(source.name).protein) &&
                    (!std::isfinite(amount.first) || !std::isfinite(amount.second) ||
                     std::abs(amount.first - amount.second) > 1e-10 * std::max(amount.first, amount.second)))
                    throw std::invalid_argument("Reaction " + source.name + " does not conserve " + inventory);
        builder.emit(source.name, reaction, reactants, products, &source);
    }
}

std::vector<std::string> pack_cell_reactions(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs,
                                              const Cell_Definition& definition, BioFVM::chemical_profile& profile)
{
    auto proteins = prepare_protein_synthesis(program, inputs, definition, profile);
    Reaction_Builder builder{program, inputs};
    pack_reactions(builder, proteins);
    append_protein_reactions(builder, proteins, profile);
    pack_gene_expression(builder, profile);
    pack_chromatin(builder, profile);
    return std::move(builder.names);
}
}
