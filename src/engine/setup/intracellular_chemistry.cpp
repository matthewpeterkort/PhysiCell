#include "intracellular_chemistry.h"

#include "cell_model/cell_definitions.h"
#include "cell_model/constants.h"
#include "cell_model/intracellular_chemistry.h"
#include "field/microenvironment.h"
#include "simulation/population_setup.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace PhysiCell
{
namespace
{
using namespace BioFVM;

void pack_reactions(chemistry_program& program, const Intracellular_Chemistry& chemistry,
                    const std::map<std::string, unsigned int>& indices)
{
    for (const auto& source : chemistry.reactions)
    {
        chemical_reaction reaction{};
        reaction.first = program.terms.size();
        const auto law = source.law;
        reaction.law = law == "constant" ? chemical_rate::constant :
                       law == "first_order" ? chemical_rate::first_order : chemical_rate::saturation;
        const auto lookup = [&](const std::string& name) {
            const auto found = indices.find(name);
            if (found == indices.end())
                throw std::invalid_argument("Unknown species " + name + " in reaction " + source.name);
            return found->second;
        };
        reaction.driver = source.driver.empty() ? no_chemical_index : lookup(source.driver);
        reaction.inhibitor = source.inhibitor.empty() ? no_chemical_index : lookup(source.inhibitor);
        reaction.rate = source.rate;
        reaction.half = source.half;
        reaction.inhibition_half = source.inhibition_half;
        std::map<std::string, std::pair<double, double>> balance;
        const auto append = [&](const Chemical_Terms& terms, bool products) {
            for (const auto& [name, coefficient] : terms)
            {
                const auto index = lookup(name);
                program.terms.push_back({index, real(coefficient)});
                for (const auto& [inventory, weight] : chemistry.species[index].inventory)
                {
                    const auto amount = coefficient * weight;
                    auto& side = balance[inventory];
                    (products ? side.second : side.first) += amount;
                }
            }
        };
        append(source.reactants, false);
        reaction.products = program.terms.size();
        append(source.products, true);
        reaction.end = program.terms.size();
        if (!source.external)
            for (const auto& [inventory, amount] : balance)
                if (!std::isfinite(amount.first) || !std::isfinite(amount.second) ||
                    std::abs(amount.first - amount.second) > 1e-10 * std::max(amount.first, amount.second))
                    throw std::invalid_argument("Reaction " + source.name + " does not conserve " + inventory);
        program.reactions.push_back(reaction);
    }
}

replication_parameters pack_replication(const Replication_Config& source, Cell_Definition& definition,
                                         const Population_Setup& initial, unsigned int type,
                                         const std::map<std::string, unsigned int>& indices)
{
    const auto& cycle = definition.phenotype.cycle.model();
    if (source.phase >= cycle.phases.size() || source.exit_phase >= cycle.phases.size() ||
        source.phase == source.exit_phase)
        throw std::invalid_argument("Invalid replication phase in " + definition.name);
    if (source.initial_progress > 0 && definition.phenotype.cycle.data.current_phase_index != static_cast<int>(source.phase))
        throw std::invalid_argument("Initial replication progress requires seeding in the replication phase in " + definition.name);
    const auto phase = initial.types[type].live_phase + source.phase;
    const auto& links = initial.phases[phase].cycle;
    if (links.end_link - links.first_link != 1 ||
        initial.links[links.first_link].destination != static_cast<int>(source.exit_phase))
        throw std::invalid_argument("Replication requires a phase with one configured exit in " + definition.name);
    const auto lookup = [&](const std::string& name) {
        const auto found = indices.find(name);
        if (found == indices.end())
            throw std::invalid_argument("Unknown replication pool " + name + " in " + definition.name);
        return found->second;
    };
    const auto death = definition.phenotype.death.find_death_model_index(PhysiCell_constants::apoptosis_death_model);
    return {
        phase, links.first_link, lookup(source.nucleotide),
        source.analog.empty() ? no_chemical_index : lookup(source.analog), static_cast<unsigned int>(death),
        real(source.target), real(source.rate), real(source.analog_weight),
        real(source.stress_per_fmol), real(source.shortage_stress_per_fmol), real(source.repair_rate),
        real(source.arrest_threshold), real(source.recovery_threshold), real(source.death_rate_per_stress),
        real(source.initial_progress), real(source.initial_stress),
    };
}
}

void pack_intracellular_chemistry(const Cell_Definitions& definitions, const BioFVM::Microenvironment& field,
                                  std::string_view time_units, std::string_view space_units, BioFVM::Population_Setup& initial)
{
    using namespace BioFVM;
    auto& program = initial.chemistry;
    if (std::none_of(definitions.ordered.begin(), definitions.ordered.end(),
                    [](const auto& type) { return type->phenotype.intracellular_chemistry != nullptr; }))
        return;
    if (time_units != "min" || (space_units != "micron" && space_units != "um" &&
                               space_units != "µm" && space_units != "μm"))
        throw std::invalid_argument("Intracellular chemistry requires minute and micron units");
    program.profiles.resize(definitions.ordered.size());
    for (unsigned int type = 0; type < definitions.ordered.size(); ++type)
    {
        auto& definition = *definitions.ordered[type];
        const auto& chemistry = definition.phenotype.intracellular_chemistry;
        if (!chemistry)
            continue;
        if (chemistry->species.size() > chemistry_species_limit || chemistry->reactions.size() > chemistry_reaction_limit)
            throw std::invalid_argument("Intracellular chemistry exceeds the per-type limit of 32 species or 64 reactions");
        auto& profile = program.profiles[type];
        profile.species_first = program.species.size();
        profile.species_count = chemistry->species.size();
        profile.reaction_first = program.reactions.size();
        profile.reaction_count = chemistry->reactions.size();
        profile.substeps = chemistry->substeps;
        std::map<std::string, unsigned int> indices;
        std::set<unsigned int> aliases;
        for (const auto& species : chemistry->species)
        {
            indices.emplace(species.name, program.species.size() - profile.species_first);
            if (!species.substrate.empty())
            {
                const auto index = field.find_density_index(species.substrate);
                if (index < 0 || !definition.phenotype.metabolism.has_membrane(index) || !aliases.insert(index).second)
                    throw std::invalid_argument("Invalid or repeated membrane alias " + species.substrate + " in " + definition.name);
                program.species.push_back({static_cast<unsigned int>(index), true, 0});
                continue;
            }
            const auto found = std::find(program.pool_names.begin(), program.pool_names.end(), species.name);
            const auto column = static_cast<unsigned int>(found - program.pool_names.begin());
            if (found == program.pool_names.end())
                program.pool_names.push_back(species.name);
            program.species.push_back({column, false, real(species.initial_amount)});
        }
        pack_reactions(program, *chemistry, indices);
        if (chemistry->record_fluxes && profile.reaction_count)
        {
            profile.flux_first = program.flux_names.size();
            for (const auto& reaction : chemistry->reactions)
            {
                const auto label = definition.name + "." + reaction.name;
                if (std::find(program.flux_names.begin(), program.flux_names.end(), label) != program.flux_names.end())
                    throw std::invalid_argument("Duplicate reaction readout " + label);
                program.flux_names.push_back(label);
            }
        }
        if (chemistry->replication)
        {
            profile.replication = pack_replication(*chemistry->replication, definition, initial, type, indices);
            program.replicates = true;
        }
    }

    if (std::any_of(initial.interaction_rates.begin(), initial.interaction_rates.end(),
                    [](const auto& rates) { return rates.fusion > 0 || rates.phagocytosis > 0; }) ||
        std::any_of(initial.rule_program.rules.begin(), initial.rule_program.rules.end(), [](const auto& rule) {
            return rule.target.behavior == resident_behavior::fusion ||
                   rule.target.behavior == resident_behavior::live_phagocytosis ||
                   rule.target.behavior == resident_behavior::dead_phagocytosis;
        }))
        throw std::invalid_argument("Intracellular chemistry requires explicit pool transfer for fusion or phagocytosis");
    if (program.replicates && (initial.transformations_enabled || initial.asymmetric_enabled ||
        std::any_of(initial.rule_program.rules.begin(), initial.rule_program.rules.end(), [](const auto& rule) {
            return rule.target.behavior == resident_behavior::transformation ||
                   rule.target.behavior == resident_behavior::asymmetric_division;
        })))
        throw std::invalid_argument("Replication requires explicit DNA inheritance for cell type changes");
}
}
