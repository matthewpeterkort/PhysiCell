#include "intracellular_chemistry.h"
#include "chemistry_inputs.h"

#include "cell_model/cell_definitions.h"
#include "cell_model/constants.h"
#include "cell_model/intracellular_chemistry.h"
#include "field/microenvironment.h"
#include "simulation/population_setup.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace PhysiCell
{
namespace chemistry_setup
{
using namespace BioFVM;

unsigned int Chemistry_Inputs::phase(unsigned int index) const
{
    if (index >= phase_count || index > std::numeric_limits<unsigned int>::max() - live_phase)
        throw std::invalid_argument("Unknown intracellular chemistry phase " + std::to_string(index));
    return live_phase + index;
}

unsigned int Chemistry_Inputs::internal(const std::string& name) const
{
    const auto item = indices.find(name);
    if (item == indices.end() || !chemistry.species[item->second].substrate.empty())
        throw std::invalid_argument("Expected an internal chemical pool: " + name);
    return item->second;
}

chemical_regulator Chemistry_Inputs::resolve(const Reaction_Regulator& source) const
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
    else if (source.source == "unattached_units" || source.source == "chromosome_imbalance" ||
             source.source == "missegregated_units")
    {
        if (!chemistry.mitosis) throw std::invalid_argument(source.source + " requires mitosis");
        result.source = source.source == "unattached_units" ? regulator_source::unattached_units :
                        source.source == "chromosome_imbalance" ? regulator_source::chromosome_imbalance :
                        regulator_source::missegregated_units;
        units = "groups";
    }
    else if (source.source == "basal_traction")
    {
        if (!has_traction)
            throw std::invalid_argument("basal_traction requires spreading.traction");
        result.source = regulator_source::basal_traction;
        units = "pN";
    }
    else if (source.source == "membrane_contacts")
    {
        result.source = regulator_source::membrane_contacts;
        units = "cells";
    }
    else if (source.source == "lesion")
    {
        const auto& classes = chemistry.lesion_classes;
        const auto it = std::find_if(classes.begin(), classes.end(),
                                     [&](const auto& c) { return c.lesion_class == source.name; });
        if (it == classes.end()) throw std::invalid_argument("Unknown lesion class " + source.name);
        result.source = regulator_source::lesion;
        result.index = checked_index(it - classes.begin(), "Lesion index");
        units = "lesions";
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
            (!stalled && !chemistry.replication->forks->can_collapse()))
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
    else if (source.source == "maintenance_shortfall")
    {
        if (!coupling || !coupling->maintenance_memory_min || coupling->maintenance_fmol_per_min <= 0)
            throw std::invalid_argument("maintenance_shortfall requires coupled ATP maintenance and memory");
        result.source = regulator_source::maintenance_shortfall;
    }
    else if (source.source != "pressure")
        throw std::invalid_argument("Unknown regulator source " + source.source);
    if (source.units != units)
        throw std::invalid_argument("Regulator for " + source.source + " " + source.name +
                                    " requires units " + std::string(units));
    return result;
}

regulator_range Chemistry_Inputs::pack(chemistry_program& program, const Reaction_Regulators& regulators) const
{
    const auto first = checked_index(program.regulators.size(), "Chemical regulator offset");
    for (const auto& regulator : regulators)
    {
        const auto packed = resolve(regulator);
        program.tracks_contacts |= packed.source == regulator_source::membrane_contacts;
        checked_index(program.regulators.size(), "Chemical regulator count");
        program.regulators.push_back(packed);
    }
    return {first, checked_index(program.regulators.size(), "Chemical regulator end")};
}
}

namespace
{
using namespace BioFVM;
using namespace chemistry_setup;

unsigned int stable_partition_key(std::string_view name)
{
    std::uint32_t hash = 2166136261u;
    for (const unsigned char byte : name)
        hash = (hash ^ byte) * 16777619u;
    return hash;
}

dna_damage_parameters pack_damage(chemistry_program& program, const Chemistry_Inputs& inputs,
                                   const DNA_Damage_Config& damage)
{
    const auto& replication = inputs.chemistry.replication;
    if ((damage.synthesis_yield || damage.shortage_yield || damage.analog_yield) && !replication)
        throw std::invalid_argument("Replication-linked DNA damage requires replication");
    if (damage.collapse_yield && (!replication || !replication->forks || !replication->forks->can_collapse()))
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
    if (const auto& replication = inputs.chemistry.replication)
    {
        const bool post = entry.phase == replication->exit_phase && entry.next_phase != replication->phase;
        if (!post && (replication->forks || entry.next_phase != replication->phase))
            throw std::invalid_argument("Molecular checkpoint conflicts with replication entry or exit");
    }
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
    if ((inputs.chemistry.molecular_checkpoint && inputs.chemistry.molecular_checkpoint->phase == f.entry_phase) ||
        cycle.divide || cycle.remove ||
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
    fork_parameters result{entry, cycle.first_link, resolve(f.licensing_kinase), resolve(f.early_kinase), resolve(f.late_kinase),
            real(f.licensed_origins), real(f.initial_fired), real(f.nucleotides_per_bp / molecules_per_fmol),
            real(f.speed), real(f.phosphorylate), real(f.dephosphorylate), real(f.initial_phosphorylated),
            real(f.early_rate), real(f.late_rate), real(f.stall), real(f.stall_per_analog), real(f.restart),
            real(f.collapse), real(f.bp_per_collapse), real(f.fill_speed), real(f.daughter_fraction)};
    result.max_concurrent_forks = real(f.max_concurrent_forks);
    if (f.origin_licensing)
    {
        const auto& loading = *f.origin_licensing;
        const auto free = inputs.internal(loading.free_helicase);
        const auto bound = inputs.internal(loading.loaded_helicase);
        const auto& species = inputs.chemistry.species;
        if (free == bound || species[free].inventory.empty() ||
            !std::is_permutation(species[free].inventory.begin(), species[free].inventory.end(),
                                 species[bound].inventory.begin(), species[bound].inventory.end()))
            throw std::invalid_argument("Origin licensing requires distinct pools with equal helicase inventories");
        for (const auto& reaction : inputs.chemistry.reactions)
        {
            const auto loads = [&](const auto& term) { return term.first == loading.loaded_helicase; };
            if (std::any_of(reaction.reactants.begin(), reaction.reactants.end(), loads) ||
                (std::any_of(reaction.products.begin(), reaction.products.end(), loads) &&
                 (reaction.phase != f.entry_phase || reaction.external)))
                throw std::invalid_argument("Loaded helicase requires conserved loading in the entry phase");
        }
        const auto offset = initial.chemistry.profiles[type].species_first;
        result.loading = {initial.chemistry.species[offset + free].column,
                          initial.chemistry.species[offset + bound].column,
                          real(molecules_per_fmol / loading.helicases_per_origin), real(loading.minimum_loaded_origins)};
        if (loading.limit_loading)
        {
            auto& limit = result.loading;
            limit.loaded_pool = bound;
            limit.limit_fmol = result.origins / limit.sites_per_fmol;
            if (real(species[bound].initial_amount) > limit.limit_fmol)
                throw std::invalid_argument("Initial loading exceeds physical origin capacity");
            for (unsigned int r = 0; r < inputs.chemistry.reactions.size(); ++r)
                for (const auto& [pool, coefficient] : inputs.chemistry.reactions[r].products)
                    if (pool == loading.loaded_helicase)
                    {
                        if (limit.loading_reaction != no_chemical_index)
                            throw std::invalid_argument("Physical origin capacity requires a single loading reaction");
                        limit.loading_reaction = r;
                        limit.yield = real(coefficient);
                    }
            if (limit.loading_reaction == no_chemical_index)
                throw std::invalid_argument("Missing physical origin loading reaction");
        }
        if (result.loading.available(real(species[bound].initial_amount), result.origins) < result.initial_fired)
            throw std::invalid_argument("Initial fired origins exceed the loaded helicase supply");
    }
    return result;
}

// A conducting complex is the product of one binary association. The
// original reactions retain their regulators, flux columns and inventory.
void pack_pore_assembly(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile)
{
    const auto& name = inputs.chemistry.apoptosis->pore;
    const auto index = inputs.internal(name);
    auto& pore = program.species[profile.species_first + index];
    const double initial = inputs.chemistry.species[index].initial_amount * molecules_per_fmol;
    if (initial > maximum_counted_molecules || std::abs(initial - std::nearbyint(initial)) > 1e-8 ||
        pore.partition.group || pore.counted)
        throw std::invalid_argument("Stochastic pores require whole initial molecules and automatic binomial partition");
    const auto key = stable_partition_key("pore:" + name);
    chemical_reaction* assembly{};
    chemical_reaction* loss{};
    for (unsigned i = 0; i < profile.reaction_count; ++i)
    {
        auto& r = program.reactions[profile.reaction_first + i];
        if (r.counted && r.count_key == key)
            throw std::invalid_argument("Duplicate stochastic molecule stream for " + name);
        for (auto j = r.first; j < r.end; ++j)
        {
            if (program.terms[j].species != index) continue;
            const bool binds = j >= r.products;
            auto& channel = binds ? assembly : loss;
            const bool valid = binds ? r.law == chemical_rate::mass_action && r.end == r.products + 1 :
                r.law == chemical_rate::first_order && r.driver == index && r.products == r.first + 1;
            if (channel || !valid || r.action != production_action::none || program.terms[j].coefficient != 1)
                throw std::invalid_argument("Stochastic pores need one binary association and its first-order reverse");
            channel = &r;
        }
    }
    if (!assembly || !loss)
        throw std::invalid_argument("Stochastic pores need one binary association and its first-order reverse");
    const auto& a = program.terms[assembly->first];
    const auto& b = program.terms[assembly->first + 1];
    const auto returned = [&](unsigned pool) {
        double amount = 0;
        for (auto i = loss->products; i < loss->end; ++i)
            if (program.terms[i].species == pool) amount += program.terms[i].coefficient;
        return amount;
    };
    const bool homodimer = a.species == b.species;
    const unsigned distinct = homodimer ? 1 : 2;
    const unsigned copies = homodimer ? 2 : 1;
    if (a.species == index || b.species == index || loss->end - loss->products != distinct ||
        returned(a.species) != copies || returned(b.species) != copies)
        throw std::invalid_argument("Pore dissociation must return both binding partners");
    for (auto* r : {assembly, loss})
    {
        r->counted = true;
        r->count_key = key;
    }
    pore.counted = true;
    pore.partition = {.group = 1, .mode = chemical_partition_mode::binomial, .draw_key = key};
    profile.synthesis.counted = true;
    profile.partitions = true;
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
    auto active9 = inventory(a.pro9);
    if (a.caspase9_timer)
    {
        if (inventory(a.caspase9_timer->released9) != active9)
            throw std::invalid_argument("Released caspase-9 must preserve the procaspase inventory");
        for (const auto& [key, value] : complex)
            active9[key] += a.subunits * value;
    }
    if (inventory(a.mitochondrial_c) != inventory(a.cytosolic_c) || inventory(a.loaded_apaf) != complex ||
        active9 != inventory(a.active9) || inventory(a.pro3) != inventory(a.active3))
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
            real(a.activate9), real(a.activate3), real(a.subunits), real(a.sites), real(a.cleavage), a.pore_counting == Pore_Counting::whole,
            a.caspase9_timer ? column(a.caspase9_timer->released9) : no_chemical_index,
            a.caspase9_timer ? real(a.caspase9_timer->release_per_min) : real(0)};
}

void pack_fork_recovery(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile)
{
    const auto& replication = *inputs.chemistry.replication;
    const auto& config = replication.forks->recovery;
    if (!config)
        return;
    auto& recovery = profile.forks.recovery;
    recovery = {.enabled = true, .shortage_restart = real(config->shortage_restart),
                .shortage_collapse = real(config->shortage_collapse), .analog_repair = real(config->analog_repair),
                .analog_collapse = real(config->analog_collapse)};
    if (config->analog_repair)
    {
        const auto product = inputs.internal(config->excised_analog);
        const auto analog = inputs.internal(replication.analog);
        const auto& species = inputs.chemistry.species;
        if (product == analog || product == profile.replication.nucleotide ||
            std::any_of(replication.forks->additional_nucleotides_per_bp.begin(),
                        replication.forks->additional_nucleotides_per_bp.end(),
                        [&](const auto& term) { return term.first == config->excised_analog; }) ||
            species[analog].inventory.empty() ||
            !std::is_permutation(species[analog].inventory.begin(), species[analog].inventory.end(),
                                 species[product].inventory.begin(), species[product].inventory.end()))
            throw std::invalid_argument("Excised analog requires a distinct internal pool with the analog inventory");
        recovery.excised_analog = product;
        const auto& free = program.species[profile.species_first + profile.replication.nucleotide];
        recovery.free_column = free.column;
        recovery.membrane_free = free.membrane;
        recovery.product_column = program.species[profile.species_first + product].column;
        recovery.repair_regulators = inputs.pack(program, config->repair_regulators);
    }
    program.tracks_fork_recovery = true;
}

void pack_lesions(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile, const std::string& type)
{
    auto& names = program.lesion_columns;
    const auto append = [&](const std::string& name) {
        const auto column = checked_index(names.size(), "Lesion column");
        if (std::find(names.begin(), names.end(), name) != names.end())
            throw std::invalid_argument("Conflicting lesion readout " + name);
        names.push_back(name);
        return column;
    };
    const auto column = [&](const std::string& name) {
        const auto& pool = program.species[profile.species_first + inputs.internal(name)];
        if (pool.counted || pool.partition.mode == chemical_partition_mode::binomial)
            throw std::invalid_argument("Lesion repair needs continuous internal pools");
        return pool.column;
    };
    std::map<std::string, double> turnover;
    std::map<unsigned int, unsigned int> remainder;
    const auto balance = [&](unsigned int pool) {
        auto [it, inserted] = remainder.try_emplace(pool, 0);
        if (inserted) it->second = append("repair_carrier_" + std::to_string(pool) + "." + type);
        return it->second;
    };
    std::map<std::string, std::string> products;
    std::set<std::string> spent;
    bool collapse = false, cleavage = false, analog = false, shortage = false, synthesis = false;
    profile.lesion_first = checked_index(program.lesion_classes.size(), "Lesion offset");
    for (const auto& source : inputs.chemistry.lesion_classes)
    {
        if ((source.collapse_yield && collapse) || (source.cleavage_yield && cleavage) ||
            (source.synthesis_yield && synthesis) || (source.analog_yield && analog) ||
            (source.shortage_yield && shortage))
            throw std::invalid_argument("Repeated lesion source");
        collapse |= source.collapse_yield > 0;
        cleavage |= source.cleavage_yield > 0;
        synthesis |= source.synthesis_yield > 0;
        analog |= source.analog_yield > 0;
        shortage |= source.shortage_yield > 0;
        const auto& r = inputs.chemistry.replication;
        if (source.cleavage_yield && (!r || !r->forks || !r->forks->cleavage))
            throw std::invalid_argument("Cleavage yield requires a fork cleavage route");
        auto& p = program.lesion_classes.emplace_back();
        p.kinetics = pack_damage(program, inputs, source);
        p.cleavage_yield = real(source.cleavage_yield);
        p.column = append("dna_lesions_" + type + "." + source.lesion_class);
        append("dna_formed_" + type + "." + source.lesion_class);
        append("dna_repaired_" + type + "." + source.lesion_class);
        p.route_first = checked_index(program.repairs.size(), "Repair offset");
        for (const auto& route : source.routes)
        {
            if (turnover.emplace(route.enzyme, route.turnover).first->second != route.turnover)
                throw std::invalid_argument("Shared repair enzyme requires one turnover rate");
            auto& out = program.repairs.emplace_back();
            out.column = append("dna_repair_" + type + "." + source.lesion_class + "_" + route.name);
            out.enzyme = column(route.enzyme);
            out.turnover = real(route.turnover);
            out.rate = real(route.rate);
            out.regulators = inputs.pack(program, route.regulators);
            if (route.phase) out.phase = inputs.phase(*route.phase);
            if (!route.cost) continue;
            const auto& a = inputs.chemistry.species[inputs.internal(route.energy_pool)].inventory;
            const auto& b = inputs.chemistry.species[inputs.internal(route.spent_energy_pool)].inventory;
            if (a.empty() || !std::is_permutation(a.begin(), a.end(), b.begin(), b.end()) ||
                products.emplace(route.energy_pool, route.spent_energy_pool).first->second != route.spent_energy_pool)
                throw std::invalid_argument("Repair carriers require matching inventories and one product");
            spent.insert(route.spent_energy_pool);
            out.energy = column(route.energy_pool);
            out.spent = column(route.spent_energy_pool);
            out.cost = real(route.cost);
            out.free_low = balance(out.energy);
            out.spent_low = balance(out.spent);
        }
        p.route_end = checked_index(program.repairs.size(), "Repair count");
    }
    for (const auto& pair : products)
        if (spent.contains(pair.first) || turnover.contains(pair.first) || turnover.contains(pair.second))
            throw std::invalid_argument("Overlapping enzyme and carrier roles in lesion repair");
    profile.lesion_end = checked_index(program.lesion_classes.size(), "Lesion count");
}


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

void pack_response(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile)
{
    const auto& r = *inputs.chemistry.replication;
    const auto& f = *r.forks;
    std::set<std::string> used{r.nucleotide, r.analog};
    for (const auto& term : f.additional_nucleotides_per_bp) used.insert(term.first);
    if (f.recovery) used.insert(f.recovery->excised_analog);
    const auto column = [&](const std::string& pool) {
        if (!used.insert(pool).second)
            throw std::invalid_argument("Expected distinct internal fork pool " + pool);
        return program.species[profile.species_first + inputs.internal(pool)].column;
    };
    if (const auto& c = f.polymerase)
        profile.forks.polymerase = {column(c->enzyme), real(c->nucleotide_km_mM), real(c->analog_km_mM),
                                    real(c->nucleotide_kcat_per_min), real(c->analog_kcat_per_min)};
    if (!f.tolerance && !f.repriming && !f.remodeling && !f.termination) return;
    program.tracks_response = true;
    auto& packed = profile.forks;
    if (f.termination)
    {
        double nt_per_bp = f.nucleotides_per_bp;
        for (const auto& term : f.additional_nucleotides_per_bp) nt_per_bp += term.second;
        packed.primary_per_nt = real(f.nucleotides_per_bp / nt_per_bp / molecules_per_fmol);
        packed.delayed = f.termination->extension_nt == 1;
        packed.extension_per_min = real(f.termination->extension_per_min);
    }
    if (packed.nucleotide_count > 3)
        throw std::invalid_argument("Fork response supports up to four natural DNA bases");
    for (unsigned i = 0; i < packed.nucleotide_count; ++i)
        packed.auxiliary[i] = program.terms[packed.nucleotide_first + i].species;
    if (!r.analog.empty())
        packed.auxiliary[3] = program.species[profile.species_first + inputs.internal(r.analog)].column;
    const auto& primary = program.species[profile.species_first + profile.replication.nucleotide];
    packed.recovery.free_column = primary.column;
    packed.recovery.membrane_free = primary.membrane;
    const auto pair = [&](const std::string& source, const std::string& product, bool bound) {
        const auto& a = inputs.chemistry.species[inputs.internal(source)];
        const auto& b = inputs.chemistry.species[inputs.internal(product)];
        if (!std::is_permutation(a.inventory.begin(), a.inventory.end(), b.inventory.begin(), b.inventory.end()))
            throw std::invalid_argument("Fork transfer must preserve inventory for " + source);
        if (!bound) return;
        const auto touches = [&](const Chemical_Terms& terms) {
            return std::any_of(terms.begin(), terms.end(), [&](const auto& term) { return term.first == product; });
        };
        if (b.initial_amount) throw std::invalid_argument("Bound fork pool must start empty");
        for (const auto& reaction : inputs.chemistry.reactions)
            if (touches(reaction.reactants) || touches(reaction.products))
                throw std::invalid_argument("Bound pool belongs exclusively to fork transitions");
    };
    if (const auto& c = f.tolerance)
    {
        auto& p = profile.forks.tolerance;
        p.polymerase = column(c->polymerase);
        p.bound_polymerase = column(c->bound_polymerase);
        p.recruitment_per_mM_min = real(c->recruitment_per_mM_min);
        p.release_per_min = real(c->release_per_min);
        p.tract_bp = real(c->tract_bp);
        p.speed_bp_per_min = real(c->speed_bp_per_min);
        p.regulators = inputs.pack(program, c->regulators);
        p.extension_regulators = inputs.pack(program, c->extension_regulators);
        if (c->handoff_per_mM_min)
        {
            program.tracks_handoff = p.handoff = true;
            p.handoff_per_mM_min = real(*c->handoff_per_mM_min);
        }
        pair(c->polymerase, c->bound_polymerase, true);
    }
    if (const auto& c = f.repriming)
    {
        auto& p = profile.forks.repriming;
        p.primase = column(c->primase);
        p.fill_enzyme = column(c->fill_enzyme);
        p.recruitment_per_mM_min = real(c->recruitment_per_mM_min);
        p.gap_bp = real(c->gap_bp);
        p.fill_bp_per_min = real(c->fill_bp_per_min);
        p.regulators = inputs.pack(program, c->regulators);
        p.carry = c->exit_policy == "carry";
    }
    if (const auto& c = f.cleavage)
        profile.forks.cleavage = {column(c->nuclease), real(c->rate), real(c->turnover),
                                  inputs.pack(program, c->regulators)};
    if (const auto& c = f.remodeling)
    {
        auto& p = profile.forks.remodeling;
        p.remodeler = column(c->remodeler);
        p.restorer = column(c->restorer);
        p.protector = column(c->protector);
        p.bound_protector = column(c->bound_protector);
        p.nuclease = column(c->nuclease);
        p.energy_pool = column(c->energy_pool);
        packed.auxiliary[4] = p.energy_pool;
        p.spent_energy_pool = column(c->spent_energy_pool);
        p.reversal_per_mM_min = real(c->reversal_per_mM_min);
        p.restore_per_mM_min = real(c->restore_per_mM_min);
        p.binding_per_mM_min = real(c->binding_per_mM_min);
        p.release_per_min = real(c->release_per_min);
        p.collapse_per_min = real(c->collapse_per_min);
        p.degradation_bp_per_min = real(c->degradation_bp_per_min);
        p.accessible_bp = real(c->accessible_bp);
        p.atp_per_reversal = real(c->atp_per_reversal);
        p.atp_per_restoration = real(c->atp_per_restoration);
        p.nuclease_turnover_per_min = real(c->nuclease_turnover_per_min);
        p.regulators = inputs.pack(program, c->regulators);
        p.obstruction = c->obstruction == "basal" ? fork_obstruction::basal :
                        c->obstruction == "analog" ? fork_obstruction::analog : fork_obstruction::shortage;
        pair(c->protector, c->bound_protector, true);
        pair(c->energy_pool, c->spent_energy_pool, false);
        const auto product = [&](const std::string& source) {
            for (const auto& [key, name] : c->products)
                if (source == key)
                {
                    pair(key, name, false);
                    return column(name);
                }
            throw std::invalid_argument("Missing degradation product for " + source);
        };
        p.primary_product = product(r.nucleotide);
        if (!r.analog.empty()) p.analog_product = product(r.analog);
        p.extra_products = checked_index(program.terms.size(), "Tract products");
        for (const auto& term : f.additional_nucleotides_per_bp)
            program.terms.push_back({product(term.first), real(term.second / molecules_per_fmol)});
        if (c->products.size() != f.additional_nucleotides_per_bp.size() + 1 + !r.analog.empty())
            throw std::invalid_argument("Unexpected tract product");
    }
}

void pack_nucleotides(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile)
{
    const auto& replication = *inputs.chemistry.replication;
    const auto& forks = *replication.forks;
    if (forks.additional_nucleotides_per_bp.empty())
        return;
    std::set<std::string> pools{replication.nucleotide, replication.analog};
    profile.forks.nucleotide_first = checked_index(program.terms.size(), "Replication term offset");
    for (const auto& [pool, per_bp] : forks.additional_nucleotides_per_bp)
    {
        if (!pools.insert(pool).second)
            throw std::invalid_argument("Replication requires distinct nucleotide and analog pools");
        const auto index = inputs.internal(pool);
        const auto column = program.species[profile.species_first + index].column;
        checked_index(program.terms.size(), "Replication term count");
        const real amount = real(forks.template_bp * per_bp / molecules_per_fmol);
        if (!std::isnormal(amount))
            throw std::invalid_argument("Unrepresentable DNA amount for " + pool);
        program.terms.push_back({column, amount});
    }
    profile.forks.nucleotide_count = checked_index(forks.additional_nucleotides_per_bp.size(), "Nucleotide count");
}

mitosis_parameters pack_mitosis(chemistry_program& program, const Chemistry_Inputs& inputs,
                                    const Population_Setup& initial, const chemical_profile& profile)
{
    const auto& c = *inputs.chemistry.mitosis;
    const auto& s = inputs.chemistry.replication;
    if (!s || s->phase == 0 || c.phase < s->exit_phase || s->exit_phase != s->phase + 1 ||
        c.phase + 1 != inputs.phase_count || (inputs.chemistry.molecular_checkpoint &&
        inputs.chemistry.molecular_checkpoint->phase == c.phase))
        throw std::invalid_argument("Mitosis needs an ordered G1, S and final division phase with its own gate");
    mitosis_parameters p;
    p.phase = inputs.phase(c.phase);
    p.g1 = inputs.live_phase;
    for (unsigned int i = 0; i <= c.phase; ++i)
    {
        const auto& phase = initial.phases[p.g1 + i].cycle;
        const int destination = i == c.phase ? 0 : static_cast<int>(i + 1);
        if (phase.end_link != phase.first_link + 1 || phase.divide != (i == c.phase) ||
            phase.remove || initial.links[phase.first_link].destination != destination)
            throw std::invalid_argument("Mitosis requires one ordered cycle with a single final division exit to G1");
    }
    p.link = initial.phases[p.phase].cycle.first_link;
    p.g1_link = initial.phases[p.g1].cycle.first_link;
    p.reference_units = c.reference_units;
    p.attachment = real(c.attachment_per_min);
    p.detachment = real(c.detachment_per_min);
    p.merotely = real(c.merotelic_probability);
    p.correction = real(c.correction_per_min);
    p.nondisjunction = real(c.nondisjunction_probability);
    p.daughter_gain = real(c.daughter_gain_probability);
    p.failure = real(c.cytokinesis_failure_probability);
    p.attachment_regulators = inputs.pack(program, c.attachment_regulators);
    p.merotely_regulators = inputs.pack(program, c.merotely_regulators);
    p.correction_regulators = inputs.pack(program, c.correction_regulators);
    p.failure_regulators = inputs.pack(program, c.failure_regulators);
    if (!c.cyclin.empty())
    {
        p.cyclin_column = program.species[profile.species_first + inputs.internal(c.cyclin)].column;
        p.slip_below = real(c.slip_below_mM);
    }
    return p;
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
                    [](const auto& type) {
                        const auto& p = type->phenotype;
                        return p.intracellular_chemistry || p.protein_synthesis || (p.metabolism.atp && p.metabolism.atp->coupling);
                    }))
        return;
    if (time_units != "min" || (space_units != "micron" && space_units != "um" &&
                               space_units != "µm" && space_units != "μm"))
        throw std::invalid_argument("Intracellular chemistry requires minute and micron units");
    checked_index(definitions.ordered.size(), "Cell type count");
    program.profiles.resize(definitions.ordered.size());
    for (unsigned int type = 0; type < definitions.ordered.size(); ++type)
    {
        auto& definition = *definitions.ordered[type];
        const auto& chemistry = definition.phenotype.intracellular_chemistry;
        const bool has_coupling = definition.phenotype.metabolism.atp &&
                                  definition.phenotype.metabolism.atp->coupling.has_value();
        if (!chemistry)
        {
            if (has_coupling || definition.phenotype.protein_synthesis)
                throw std::invalid_argument("Protein synthesis and ATP coupling require intracellular chemistry in " +
                                            definition.name);
            continue;
        }
        auto& profile = program.profiles[type];
        profile.species_first = checked_index(program.species.size(), "Chemical species offset");
        profile.species_count = checked_index(chemistry->species.size(), "Per-type chemical species count");
        profile.reaction_first = checked_index(program.reactions.size(), "Chemical reaction offset");
        profile.substeps = chemistry->substeps;
        std::map<std::string, unsigned int> indices;
        std::set<unsigned int> aliases;
        for (const auto& species : chemistry->species)
        {
            const auto local_index = checked_index(program.species.size() - profile.species_first,
                                                   "Profile-local chemical species index");
            if (!indices.emplace(species.name, local_index).second)
                throw std::invalid_argument("Duplicate intracellular species " + species.name + " in " + definition.name);
            if (!species.substrate.empty())
            {
                const auto index = field.find_density_index(species.substrate);
                if (index < 0 || !definition.phenotype.metabolism.has_membrane(index) || !aliases.insert(index).second)
                    throw std::invalid_argument("Invalid or repeated membrane alias " + species.substrate + " in " + definition.name);
                checked_index(program.species.size(), "Chemical species count");
                program.species.push_back({static_cast<unsigned int>(index), true, 0});
                continue;
            }
            const auto found = std::find(program.pool_names.begin(), program.pool_names.end(), species.name);
            const auto column = checked_index(static_cast<std::size_t>(found - program.pool_names.begin()),
                                              "Chemical pool column");
            if (found == program.pool_names.end())
            {
                checked_index(program.pool_names.size(), "Chemical pool column");
                program.pool_names.push_back(species.name);
            }
            checked_index(program.species.size(), "Chemical species count");
            program.species.push_back({column, false, real(species.initial_amount)});
        }
        const auto* coupling = has_coupling ? &*definition.phenotype.metabolism.atp->coupling : nullptr;
        const Chemistry_Inputs inputs{field, *chemistry, indices, coupling, initial.types[type].live_phase,
                                      definition.phenotype.cycle.model().phases.size(),
                                      definition.phenotype.plate.spreading.traction_min > 0};
        const auto generated_reaction_names = pack_cell_reactions(program, inputs, definition, profile);
        pack_chromatin(program, inputs, profile);
        profile.reaction_count = checked_index(program.reactions.size() - profile.reaction_first,
                                               "Per-type chemical reaction count");
        for (auto r = profile.reaction_first; r < program.reactions.size(); ++r)
            if (program.reactions[r].generation != no_chemical_index && !initial.track_lineage)
                throw std::invalid_argument("Generation selectors require track_lineage");
        const auto require_free_count_pool = [&](const std::string& name) {
            if (const auto& replication = chemistry->replication; replication)
            {
                bool used = name == replication->nucleotide ||
                            (!replication->analog.empty() && name == replication->analog);
                if (replication->forks)
                    used |= std::any_of(replication->forks->additional_nucleotides_per_bp.begin(),
                                        replication->forks->additional_nucleotides_per_bp.end(),
                        [&](const auto& entry) { return entry.first == name; });
                if (used)
                    throw std::invalid_argument("Binomial division requires a pool outside replication: " + name);
            }
            if (const auto& apoptosis = chemistry->apoptosis; apoptosis &&
                (name == apoptosis->pore || name == apoptosis->mitochondrial_c ||
                 name == apoptosis->cytosolic_c || name == apoptosis->apaf || name == apoptosis->loaded_apaf ||
                 name == apoptosis->pro9 || name == apoptosis->active9 || name == apoptosis->pro3 ||
                 name == apoptosis->active3 || name == apoptosis->substrate ||
                 (apoptosis->caspase9_timer && name == apoptosis->caspase9_timer->released9)))
                throw std::invalid_argument("Binomial division requires a pool outside intrinsic apoptosis: " + name);
            if (const auto& rep = chemistry->replication; rep && rep->forks && rep->forks->origin_licensing)
            {
                const auto& loading = *rep->forks->origin_licensing;
                if (name == loading.free_helicase || name == loading.loaded_helicase)
                    throw std::invalid_argument("Counted pool cannot supply helicase loading: " + name);
            }
        };
        for (const auto& gene : chemistry->gene_expression)
            require_free_count_pool(gene.transcript);
        if (profile.synthesis.counted && definition.phenotype.protein_synthesis)
            for (const auto& protein : definition.phenotype.protein_synthesis->proteins)
                if (protein.initial_molecules)
                    require_free_count_pool(protein.name);
        unsigned int group = 0;
        std::set<unsigned int> stable_keys;
        for (const auto& rule : chemistry->division_partition)
        {
            ++group;
            unsigned int share_first = 0;
            if (rule.mode == "empirical")
            {
                share_first = checked_index(program.partition_shares.size(), "Division share offset");
                for (const auto share : rule.shares)
                {
                    if (!std::isfinite(share) || share < 0 || share > 1)
                        throw std::invalid_argument("Invalid empirical division share in " + rule.name);
                    program.partition_shares.push_back(real(share));
                }
            }
            const auto draw_key = rule.mode == "fixed_fraction" ? 0 : stable_partition_key(rule.name);
            if (rule.mode != "fixed_fraction" && !stable_keys.insert(draw_key).second)
                throw std::invalid_argument("Division partition names have a stable draw-key collision in " +
                                            definition.name);
            for (unsigned int pool_order = 0; pool_order < rule.pools.size(); ++pool_order)
            {
                const auto& name = rule.pools[pool_order];
                const auto local = inputs.internal(name);
                auto& pool = program.species[profile.species_first + local];
                const auto& s = profile.synthesis;
                if (local == s.energy || local == s.spent || local == s.amino)
                    throw std::invalid_argument("Cannot repartition shared synthesis resources");
                if (pool.counted)
                    throw std::invalid_argument("Counted pools use binomial division and cannot have division_partition");
                if (const auto& protein = definition.phenotype.protein_synthesis; protein && protein->solid_growth)
                {
                    const auto& structural = protein->solid_growth->proteins;
                    if (std::find(structural.begin(), structural.end(), name) != structural.end())
                        throw std::invalid_argument("Structural protein partition must follow cell volume");
                }
                if (const auto& rep = chemistry->replication; rep && rep->forks && rep->forks->origin_licensing)
                {
                    const auto& loading = *rep->forks->origin_licensing;
                    if (name == loading.free_helicase || name == loading.loaded_helicase)
                        throw std::invalid_argument("Cannot override helicase partition");
                }
                if (rule.mode == "binomial")
                {
                    require_free_count_pool(name);
                    const auto molecules = chemistry->species[local].initial_amount * molecules_per_fmol;
                    const auto max_representable = 0.25 / std::numeric_limits<real>::epsilon();
                    if (!std::isfinite(molecules) || molecules < 0 ||
                        molecules > std::min(9007199254740991.0, max_representable) ||
                        std::abs(molecules - std::nearbyint(molecules)) > 1e-8)
                        throw std::invalid_argument("Binomial division requires integral, representable initial molecules for " +
                                                    name);
                    for (auto r = profile.reaction_first; r < profile.reaction_first + profile.reaction_count; ++r)
                    {
                        const auto& reaction = program.reactions[r];
                        bool touched = reaction.driver == local || reaction.inhibitor == local ||
                                       reaction.catalyst == local;
                        for (auto term = reaction.first; term < reaction.end; ++term)
                            touched |= program.terms[term].species == local;
                        if (touched)
                            throw std::invalid_argument("Binomial division requires an independent pool without continuous reactions: " +
                                                        name);
                    }
                }
                pool.partition.group = group;
                pool.partition.mode = rule.mode == "empirical" ? chemical_partition_mode::empirical :
                                      rule.mode == "binomial" ? chemical_partition_mode::binomial :
                                      chemical_partition_mode::fixed_fraction;
                pool.partition.fraction = real(rule.fraction.value_or(0));
                pool.partition.draw_key = draw_key;
                pool.partition.share_first = share_first;
                pool.partition.pool_order = pool_order;
                pool.partition.pool_count = checked_index(rule.pools.size(), "Division pool count");
                pool.partition.share_count = rule.share_count;
                profile.partitions = true;
            }
        }
        if (chemistry->apoptosis && chemistry->apoptosis->pore_counting == Pore_Counting::stochastic)
            pack_pore_assembly(program, inputs, profile);
        pack_lesions(program, inputs, profile, definition.name);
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
        if (chemistry->record_fluxes && (profile.reaction_count || profile.synthesis.enabled()))
        {
            profile.flux_first = checked_index(program.flux_names.size(), "Chemical flux offset");
            const auto add_flux_name = [&](const std::string& label) {
                if (std::find(program.flux_names.begin(), program.flux_names.end(), label) != program.flux_names.end())
                    throw std::invalid_argument("Duplicate reaction readout " + label);
                checked_index(program.flux_names.size(), "Chemical flux count");
                program.flux_names.push_back(label);
            };
            for (const auto& reaction : chemistry->reactions)
                add_flux_name(definition.name + "." + reaction.name);
            for (const auto& reaction_name : generated_reaction_names)
                add_flux_name(definition.name + "." + reaction_name);
            if (profile.synthesis.enabled())
                for (const auto suffix : {"atp_recharged", "atp_unused", "maintenance_paid", "maintenance_unmet",
                                          "translation_capacity"})
                    add_flux_name(definition.name + "." + suffix);
        }
        if (chemistry->replication)
        {
            profile.replication = pack_replication(*chemistry->replication, definition, initial, type, indices);
            program.replicates = true;
            if (chemistry->replication->forks)
            {
                profile.forks = pack_forks(inputs, *chemistry->replication->forks, initial, type);
                profile.forks.firing_regulators = inputs.pack(program, chemistry->replication->forks->firing_regulators);
                profile.forks.restart_regulators = inputs.pack(program, chemistry->replication->forks->restart_regulators);
                profile.forks.collapse_regulators = inputs.pack(program, chemistry->replication->forks->collapse_regulators);
                if (const auto& dormant = chemistry->replication->forks->dormant_origins)
                {
                    profile.forks.dormant_origins = {inputs.internal(dormant->kinase),
                        real(dormant->sites_per_stalled_fork), real(dormant->firing_per_mM_min),
                        inputs.pack(program, dormant->regulators)};
                    program.tracks_dormant_origins = true;
                }
                if (const auto at = chemistry->replication->forks->label_at_min)
                {
                    profile.forks.label_at_min = *at;
                    program.tracks_labels = true;
                }
                pack_nucleotides(program, inputs, profile);
                pack_fork_recovery(program, inputs, profile);
                pack_response(program, inputs, profile);
                program.tracks_forks = true;
            }
        }
        if (chemistry->mitosis)
        {
            profile.mitosis = pack_mitosis(program, inputs, initial, profile);
            program.tracks_mitosis = true;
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
    const bool uses_production = std::any_of(program.profiles.begin(), program.profiles.end(),
        [](const auto& profile) { return profile.synthesis.enabled(); });
    const bool partitions = std::any_of(program.profiles.begin(), program.profiles.end(),
        [](const auto& profile) { return profile.partitions; });
    if ((partitions || uses_production || !program.lesion_classes.empty() || program.replicates || program.tracks_damage || program.gates_entry || program.tracks_apoptosis) &&
        (initial.transformations_enabled || initial.asymmetric_enabled ||
        std::any_of(initial.rule_program.rules.begin(), initial.rule_program.rules.end(), [](const auto& rule) {
            return rule.target.behavior == resident_behavior::transformation ||
                   rule.target.behavior == resident_behavior::asymmetric_division;
        })))
        throw std::invalid_argument(uses_production ? "Protein synthesis and ATP coupling require explicit inheritance for cell type changes" :
            "Replication, DNA damage and molecular checkpoints require explicit inheritance for cell type changes");
}
}
