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

using Species_Indices = std::map<std::string, unsigned int>;

struct Chemistry_Inputs
{
    const Microenvironment& field;
    const Intracellular_Chemistry& chemistry;
    const Species_Indices& indices;
    unsigned int live_phase;
    std::size_t phase_count;

    unsigned int phase(unsigned int index) const
    {
        if (index >= phase_count)
            throw std::invalid_argument("Unknown intracellular chemistry phase " + std::to_string(index));
        return live_phase + index;
    }

    unsigned int internal(const std::string& name) const
    {
        const auto item = indices.find(name);
        if (item == indices.end() || !chemistry.species[item->second].substrate.empty())
            throw std::invalid_argument("Expected an internal chemical pool: " + name);
        return item->second;
    }

    chemical_regulator resolve(const Reaction_Regulator& source) const
    {
        chemical_regulator result{regulator_source::pressure, source.activates, 0, real(source.half), real(source.hill)};
        std::string_view units = "none";
        if (source.source == "species")
        {
            const auto found = indices.find(source.name);
            if (found == indices.end())
                throw std::invalid_argument("Unknown regulatory species " + source.name);
            result.source = regulator_source::species;
            result.index = found->second;
            units = "mM";
        }
        else if (source.source == "substrate")
        {
            const auto index = field.find_density_index(source.name);
            if (index < 0)
                throw std::invalid_argument("Unknown regulatory substrate " + source.name);
            result.source = regulator_source::substrate;
            result.index = index;
            units = field.density_units[index];
        }
        else if (source.source == "membrane_contacts")
        {
            result.source = regulator_source::membrane_contacts;
            units = "cells";
        }
        else if (source.source == "dna_damage")
        {
            if (!chemistry.dna_damage)
                throw std::invalid_argument("DNA damage regulator requires dna_damage");
            result.source = regulator_source::dna_damage;
            units = "lesions";
        }
        else if (source.source == "stalled_forks" || source.source == "inherited_loci")
        {
            const bool stalled = source.source == "stalled_forks";
            if (!chemistry.replication || !chemistry.replication->forks ||
                (!stalled && !chemistry.replication->forks->collapse))
                throw std::invalid_argument("Missing replication forks or tract carryover for " + source.source);
            result.source = stalled ? regulator_source::stalled_forks : regulator_source::inherited_loci;
            units = stalled ? "forks" : "loci";
        }
        else if (source.source == "replication_stress")
        {
            if (!chemistry.replication)
                throw std::invalid_argument("Replication stress regulator requires replication");
            result.source = regulator_source::replication_stress;
        }
        else if (source.source != "pressure")
            throw std::invalid_argument("Unknown regulator source " + source.source);
        if (source.units != units)
            throw std::invalid_argument("Regulator for " + source.source + " " + source.name +
                                        " requires units " + std::string(units));
        return result;
    }

    regulator_range pack(chemistry_program& program, const Reaction_Regulators& regulators) const
    {
        const auto first = static_cast<unsigned int>(program.regulators.size());
        for (const auto& regulator : regulators)
        {
            const auto packed = resolve(regulator);
            program.tracks_contacts |= packed.source == regulator_source::membrane_contacts;
            program.regulators.push_back(packed);
        }
        return {first, static_cast<unsigned int>(program.regulators.size())};
    }
};

void pack_reactions(chemistry_program& program, const Chemistry_Inputs& inputs)
{
    const auto& chemistry = inputs.chemistry;
    const auto& indices = inputs.indices;
    for (const auto& source : chemistry.reactions)
    {
        chemical_reaction reaction{};
        reaction.first = program.terms.size();
        const auto law = source.law;
        if (law == "constant") reaction.law = chemical_rate::constant;
        else if (law == "first_order") reaction.law = chemical_rate::first_order;
        else if (law == "saturation") reaction.law = chemical_rate::saturation;
        else if (law == "enzyme")
        {
            reaction.law = chemical_rate::enzyme;
            reaction.catalyst = inputs.internal(source.catalyst);
        }
        else if (law == "mass_action") reaction.law = chemical_rate::mass_action;
        else throw std::invalid_argument("Unknown chemical rate law " + law);
        if (source.phase)
            reaction.phase = inputs.phase(*source.phase);
        if (source.quiescent.has_value())
        {
            const auto& gate = chemistry.molecular_checkpoint;
            if (!gate || (*source.quiescent && source.phase && *source.phase != gate->phase))
                throw std::invalid_argument("Reaction cycle_state requires a compatible molecular checkpoint in " + source.name);
            reaction.cycle_state = *source.quiescent ? reaction_cycle_state::quiescent : reaction_cycle_state::cycling;
        }
        reaction.regulators = inputs.pack(program, source.regulators);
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

dna_damage_parameters pack_damage(chemistry_program& program, const Chemistry_Inputs& inputs,
                                   const DNA_Damage_Config& damage)
{
    const auto& replication = inputs.chemistry.replication;
    if ((damage.synthesis_yield || damage.shortage_yield || damage.analog_yield) && !replication)
        throw std::invalid_argument("Replication-linked DNA damage requires replication");
    if (damage.collapse_yield && (!replication || !replication->forks || !replication->forks->collapse))
        throw std::invalid_argument("Lesions per collapse require a fork collapse mechanism");
    if (damage.analog_yield && replication->analog.empty())
        throw std::invalid_argument("Analog damage requires a replication analog");
    return {real(damage.initial), real(damage.induction), real(damage.repair), real(damage.daughter_fraction),
            real(damage.synthesis_yield), real(damage.analog_yield), real(damage.shortage_yield),
            inputs.pack(program, damage.induction_regulators), inputs.pack(program, damage.repair_regulators),
            real(damage.collapse_yield)};
}

checkpoint_parameters pack_checkpoint(const Chemistry_Inputs& inputs, const Molecular_Checkpoint_Config& entry,
                                      const Population_Setup& initial, unsigned int type)
{
    const auto phase = inputs.phase(entry.phase);
    const auto& cycle = initial.phases[phase].cycle;
    if (cycle.divide || cycle.remove || cycle.end_link - cycle.first_link != 1 ||
        initial.links[cycle.first_link].destination != static_cast<int>(entry.next_phase))
        throw std::invalid_argument("Molecular checkpoint requires one non-dividing live transition to next_phase");
    if (inputs.chemistry.replication && inputs.chemistry.replication->phase != entry.next_phase)
        throw std::invalid_argument("Molecular checkpoint must lead into the replication phase");
    const auto& packed = initial.types[type];
    if (entry.molecular)
    {
        const auto& growth = packed.growth;
        if (!entry.phase && (growth.nutrient.half || growth.crowding.half || growth.biomass.half))
            throw std::invalid_argument("Molecular entry overrides growth control. Use gated_clock");
        for (auto i = packed.first_rule; i < packed.last_rule; ++i)
        {
            const auto target = initial.rule_program.rules[i].target;
            if (target.behavior == resident_behavior::cycle_entry && target.index == entry.phase)
                throw std::invalid_argument("Molecular entry overrides a cycle rule. Use gated_clock");
        }
    }
    const auto found = inputs.indices.find(entry.activity);
    if (found == inputs.indices.end() || !inputs.chemistry.species[found->second].substrate.empty())
        throw std::invalid_argument("Checkpoint activity requires an internal species: " + entry.activity);
    const auto index = initial.chemistry.profiles[type].species_first + found->second;
    return {phase, cycle.first_link, initial.chemistry.species[index].column, real(entry.pause),
            real(entry.resume), real(entry.commit), entry.molecular};
}

fork_parameters pack_forks(const Chemistry_Inputs& inputs, const Replication_Forks_Config& f,
                           const Population_Setup& initial, unsigned int type)
{
    const auto& replication = *inputs.chemistry.replication;
    const auto entry = inputs.phase(f.entry_phase);
    const auto& cycle = initial.phases[entry].cycle;
    if (inputs.chemistry.molecular_checkpoint || cycle.divide || cycle.remove ||
        cycle.end_link - cycle.first_link != 1 ||
        initial.links[cycle.first_link].destination != static_cast<int>(replication.phase))
        throw std::invalid_argument("Origin firing requires sole control of a single non-dividing transition into S");
    const auto& packed = initial.types[type];
    const auto& growth = packed.growth;
    if (!f.entry_phase && (growth.nutrient.half || growth.crowding.half || growth.biomass.half))
        throw std::invalid_argument("Origin firing conflicts with growth control");
    for (auto i = packed.first_rule; i < packed.last_rule; ++i)
    {
        const auto target = initial.rule_program.rules[i].target;
        if (target.behavior == resident_behavior::cycle_entry && target.index == f.entry_phase)
            throw std::invalid_argument("Origin firing conflicts with a cycle rule");
    }
    const auto resolve = [&](const std::string& name) {
        return name.empty() ? no_chemical_index : inputs.internal(name);
    };
    return {entry, cycle.first_link, resolve(f.licensing_kinase), resolve(f.early_kinase), resolve(f.late_kinase),
            real(f.licensed_origins), real(f.initial_fired), real(f.nucleotides_per_bp / molecules_per_fmol),
            real(f.speed), real(f.phosphorylate), real(f.dephosphorylate), real(f.initial_phosphorylated),
            real(f.early_rate), real(f.late_rate), real(f.stall), real(f.stall_per_analog), real(f.restart),
            real(f.collapse), real(f.bp_per_collapse), real(f.fill_speed), real(f.daughter_fraction)};
}

apoptosis_parameters pack_apoptosis(const Chemistry_Inputs& inputs, const Intrinsic_Apoptosis_Config& a,
                                     const Population_Setup& initial, unsigned int type, Cell_Definition& definition)
{
    const auto& program = initial.chemistry;
    std::set<unsigned int> assigned;
    const auto column = [&](const std::string& name) {
        const auto index = inputs.internal(name);
        if (!assigned.insert(index).second || inputs.chemistry.species[index].inventory.empty())
            throw std::invalid_argument("Intrinsic apoptosis requires distinct, inventoried protein pools: " + name);
        return program.species[program.profiles[type].species_first + index].column;
    };
    const auto inventory = [&](const std::string& name) {
        std::map<std::string, double> weights;
        for (const auto& [key, value] : inputs.chemistry.species[inputs.internal(name)].inventory)
            weights[key] += value;
        return weights;
    };
    auto complex = inventory(a.apaf);
    for (const auto& [key, value] : inventory(a.cytosolic_c))
        complex[key] += value;
    if (inventory(a.mitochondrial_c) != inventory(a.cytosolic_c) || inventory(a.loaded_apaf) != complex ||
        inventory(a.pro9) != inventory(a.active9) || inventory(a.pro3) != inventory(a.active3))
        throw std::invalid_argument("Intrinsic apoptosis transfer would violate protein inventory");
    unsigned int death_model = no_chemical_index;
    if (a.irreversible)
    {
        const int index = definition.phenotype.death.find_death_model_index(PhysiCell_constants::apoptosis_death_model);
        if (index < 0 || static_cast<unsigned int>(index) >= resident_death_models ||
            (inputs.chemistry.replication && inputs.chemistry.replication->death_rate_per_stress))
            throw std::invalid_argument("Execution requires an apoptosis model without a competing stress hazard");
        death_model = index;
    }
    return {column(a.pore), column(a.mitochondrial_c), column(a.cytosolic_c), column(a.apaf), column(a.loaded_apaf),
            column(a.pro9), column(a.active9), column(a.pro3), column(a.active3), death_model,
            real(a.mitochondrial_fraction), real(a.cytosolic_fraction), real(a.conductance), real(a.assembly),
            real(a.activate9), real(a.activate3), real(a.subunits), real(a.sites), real(a.cleavage)};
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
            throw std::invalid_argument("Intracellular chemistry exceeds the per-type limit of 48 species or 64 reactions");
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
        const Chemistry_Inputs inputs{field, *chemistry, indices, initial.types[type].live_phase,
                                      definition.phenotype.cycle.model().phases.size()};
        pack_reactions(program, inputs);
        if (chemistry->dna_damage)
        {
            profile.damage = pack_damage(program, inputs, *chemistry->dna_damage);
            program.tracks_damage = true;
        }
        if (chemistry->molecular_checkpoint)
        {
            profile.checkpoint = pack_checkpoint(inputs, *chemistry->molecular_checkpoint, initial, type);
            program.gates_entry = true;
        }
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
            if (chemistry->replication->forks)
            {
                profile.forks = pack_forks(inputs, *chemistry->replication->forks, initial, type);
                program.tracks_forks = true;
            }
        }
        if (chemistry->apoptosis)
        {
            profile.apoptosis = pack_apoptosis(inputs, *chemistry->apoptosis, initial, type, definition);
            program.tracks_apoptosis = true;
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
    if ((program.replicates || program.tracks_damage || program.gates_entry || program.tracks_apoptosis) &&
        (initial.transformations_enabled || initial.asymmetric_enabled ||
        std::any_of(initial.rule_program.rules.begin(), initial.rule_program.rules.end(), [](const auto& rule) {
            return rule.target.behavior == resident_behavior::transformation ||
                   rule.target.behavior == resident_behavior::asymmetric_division;
        })))
        throw std::invalid_argument("Replication, DNA damage and molecular checkpoints require explicit inheritance for cell type changes");
}
}
