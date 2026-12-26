#include "io/input/model_fields.h"
#include "physicell_api/chemistry_generated.h"
#include "simulation/cell/input/cell_config.h"

#include "simulation/cell/model/cell_definitions.h"
#include "simulation/intracellular/model/network.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/records/profile.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include "simulation/intracellular/input/read.h"

namespace PhysiCell
{
using namespace chemistry_input;

void configure_intracellular_chemistry(Cell_Definition& cell, const physicell_api::IntracellularChemistryT* node)
{
    if (!node)
        return;

    auto model = std::make_shared<Intracellular_Chemistry>();
    model->record_fluxes = node->record_fluxes.value_or(false);
    model->substeps = integer(node->substeps, "substeps", 1, 1024);
    if (!model->substeps)
        throw std::invalid_argument("Intracellular chemistry substeps must be positive");
    std::set<std::string> species_names, reaction_names;
    for (const auto& item : node->species)
    {
        Intracellular_Species species{name(item->name, "name"), item->substrate,
                                      number(item->initial_fmol, "initial_fmol"), terms(item->inventory)};
        if (!species_names.insert(species.name).second || (!species.substrate.empty() && item->initial_fmol))
            throw std::invalid_argument("Duplicate intracellular species or initial amount specified on membrane alias");
        if (const auto& scope = item->compartment; item->has_compartment())
        {
            using BioFVM::primitives::Compartment;
            if (!species.substrate.empty())
                throw std::invalid_argument("Membrane aliases cannot redefine their compartment");
            const std::string_view measure = scope;
            if (measure == "nucleus") species.compartment = Compartment::nucleus;
            else if (measure == "cytoplasm") species.compartment = Compartment::cytoplasm;
            else if (measure != "cell")
                throw std::invalid_argument("Unknown compartment for " + species.name);
        }
        model->species.push_back(std::move(species));
    }
    std::set<std::string> rules, assigned;
    for (const auto& item : node->division_partition)
    {
        Division_Partition_Config rule;
        rule.name = name(item->name, "name");
        rule.mode = item->has_mode() ? item->mode : "fixed_fraction";
        if (!rules.insert(rule.name).second ||
            (item->has_orientation() && item->orientation != "random_sister"))
            throw std::invalid_argument("Invalid or repeated division_partition rule");
        for (const auto& pool : item->pools)
        {
            const std::string key = pool;
            if (!species_names.contains(key) || !assigned.insert(key).second)
                throw std::invalid_argument("Unknown or repeated division_partition pool " + key);
            rule.pools.push_back(key);
        }
        if (rule.pools.empty())
            throw std::invalid_argument("Empty division_partition rule");
        if (rule.mode == "fixed_fraction")
        {
            rule.fraction = required_rate(item->fraction, "fraction");
            if (*rule.fraction > 1 || item->has_shares())
                throw std::invalid_argument("Invalid fixed division fraction");
        }
        else if (rule.mode == "empirical")
        {
            if (item->fraction || !item->has_shares())
                throw std::invalid_argument("Empirical division partition requires shares and no fraction");
            for (const auto& row : item->shares)
            {
                std::map<std::string, double> values;
                for (const auto& share_entry : row->entries)
                {
                    const auto& pool = share_entry->key;
                    const auto& share = share_entry->value;
                    const auto fraction = required(share, "value");
                    if (!std::isfinite(fraction) || fraction < 0 || fraction > 1 ||
                        !values.emplace(pool, fraction).second)
                        throw std::invalid_argument("Invalid empirical daughter share");
                }
                if (values.size() != rule.pools.size())
                    throw std::invalid_argument("Each empirical share row must define every partition pool");
                for (const auto& pool : rule.pools)
                {
                    const auto found = values.find(pool);
                    if (found == values.end())
                        throw std::invalid_argument("Each empirical share row must define every partition pool");
                    rule.shares.push_back(found->second);
                }
                ++rule.share_count;
            }
            if (!rule.share_count)
                throw std::invalid_argument("Empirical division partition requires at least one share row");
        }
        else if (rule.mode == "binomial")
        {
            if (rule.pools.size() != 1 || item->fraction || item->has_shares())
                throw std::invalid_argument("Binomial division partition accepts one pool and no share fractions");
        }
        else
            throw std::invalid_argument("Unknown division_partition mode " + rule.mode);
        model->division_partition.push_back(std::move(rule));
    }
    if (const auto& mitosis = node->mitosis)
        model->mitosis = read_mitosis(*mitosis);
    std::set<std::string> counted_reactions;
    for (const auto& item : node->gene_expression)
    {
        auto& gene = model->gene_expression.emplace_back();
        gene.transcript = name(item->transcript, "transcript");
        gene.synthesis = name(item->synthesis, "synthesis");
        gene.decay = name(item->decay, "decay");
        gene.initial = name(item->initial, "initial");
        gene.daughter = name(item->daughter, "daughter");
        required(item->initial_molecules, "initial_molecules");
        gene.initial_molecules = integer(item->initial_molecules, "initial_molecules", 0, BioFVM::maximum_counted_molecules);
        gene.on_rate_per_min = required_rate(item->on_rate_per_min, "on_rate_per_min");
        gene.off_rate_per_min = required_rate(item->off_rate_per_min, "off_rate_per_min");
        gene.daughter_fraction = required_rate(item->daughter_fraction, "daughter_fraction");
        if (gene.on_rate_per_min + gene.off_rate_per_min > BioFVM::largest_real ||
            !assigned.insert(gene.transcript).second || !counted_reactions.insert(gene.synthesis).second ||
            !counted_reactions.insert(gene.decay).second || gene.daughter_fraction > 1 ||
            (gene.initial != "on" && gene.initial != "off" && gene.initial != "stationary") ||
            (gene.daughter != "inherit" && gene.daughter != "stationary") ||
            ((gene.initial == "stationary" || gene.daughter == "stationary") &&
             gene.on_rate_per_min + gene.off_rate_per_min == 0))
            throw std::invalid_argument("Invalid gene_expression promoter, inheritance or repeated pool or reaction");
    }
    for (const auto& item : node->reactions)
    {
        Intracellular_Reaction reaction;
        reaction.name = name(item->name, "name");
        if (counted_reactions.contains(reaction.name)) required(item->rate, "rate");
        reaction.law = item->has_law() ? item->law : "constant";
        reaction.driver = item->driver;
        reaction.inhibitor = item->inhibitor;
        reaction.catalyst = item->catalyst;
        reaction.rate = number(item->rate, "rate");
        reaction.half = number(item->half_mM, "half_mM");
        reaction.inhibition_half = number(item->inhibition_half_mM, "inhibition_half_mM");
        reaction.reactants = terms(item->reactants);
        reaction.products = terms(item->products);
        reaction.external = item->external.value_or(false);
        reaction.regulators = read_regulators(item->regulators);
        if (item->phase)
            reaction.phase = integer(item->phase, "phase", 0, 255);
        if (item->generation)
            reaction.generation = integer(item->generation, "generation", 0, 1U << 24);
        if (item->has_cycle_state())
        {
            const auto state = name(item->cycle_state, "cycle_state");
            if (state != "cycling" && state != "quiescent")
                throw std::invalid_argument("Expected cycling or quiescent in " + reaction.name);
            reaction.quiescent = state == "quiescent";
        }
        const bool transport = reaction.law == "permeation";
        if (transport)
        {
            reaction.area_um2 = number(item->area_um2, "area_um2");
            if (!item->rate || !reaction.area_um2 || item->half_mM || reaction.external ||
                reaction.reactants.size() != 1 || reaction.products.size() != 1 ||
                reaction.reactants.front().first != reaction.driver ||
                reaction.reactants.front().second != 1 || reaction.products.front().second != 1)
                throw std::invalid_argument("Permeation requires rate, positive area_um2 and a unit transfer in " +
                                            reaction.name);
        }
        else if (item->area_um2)
            throw std::invalid_argument("area_um2 requires permeation in " + reaction.name);
        const bool binding = reaction.law == "mass_action";
        const bool enzyme = reaction.law == "enzyme";
        const auto contains = [](const auto& terms, const auto& key) {
            return std::any_of(terms.begin(), terms.end(), [&](const auto& term) { return term.first == key; });
        };
        if (enzyme == reaction.catalyst.empty() ||
            (enzyme && (!item->rate || !contains(reaction.reactants, reaction.driver) ||
                        contains(reaction.reactants, reaction.catalyst) || contains(reaction.products, reaction.catalyst))))
            throw std::invalid_argument("Enzyme kinetics require an explicit turnover, catalyst and consumed driver in " + reaction.name);
        if (binding)
        {
            const auto& terms = reaction.reactants;
            const bool pair = terms.size() == 2 && terms[0].second == 1 && terms[1].second == 1;
            const bool dimer = terms.size() == 1 && terms[0].second == 2;
            if (item->has_driver() || item->half_mM || !item->rate || !(pair || dimer))
                throw std::invalid_argument("Mass action requires two unit reactants or two copies in " + reaction.name);
        }
        if (!reaction_names.insert(reaction.name).second ||
            (reaction.reactants.empty() && reaction.products.empty()) ||
            ((reaction.reactants.empty() || reaction.products.empty()) && !reaction.external) ||
            (reaction.law != "constant" && reaction.law != "first_order" && reaction.law != "saturation" && !binding && !enzyme && !transport) ||
            ((reaction.law == "constant" || binding) != reaction.driver.empty()) ||
            ((reaction.law == "saturation" || enzyme) != (reaction.half > 0)) ||
            (reaction.inhibitor.empty() == (reaction.inhibition_half > 0)))
            throw std::invalid_argument("Invalid intracellular reaction " + reaction.name);
        model->reactions.push_back(std::move(reaction));
    }
    std::set<std::string> loci, targets;
    for (const auto& item : node->chromatin)
    {
        auto& locus = model->chromatin.emplace_back();
        locus.name = name(item->name, "name");
        locus.writer = read_regulators(item->writer);
        locus.eraser = read_regulators(item->eraser);
        locus.initial_accessible = required_rate(item->initial_accessible, "initial_accessible");
        locus.initial_reversible = required_rate(item->initial_reversible, "initial_reversible");
        locus.initial_persistent = required_rate(item->initial_persistent, "initial_persistent");
        locus.write_per_min = required_rate(item->write_per_min, "write_per_min");
        locus.lock_per_min = required_rate(item->lock_per_min, "lock_per_min");
        locus.reopen_per_min = required_rate(item->reopen_per_min, "reopen_per_min");
        locus.erase_per_min = required_rate(item->erase_per_min, "erase_per_min");
        locus.accessible_output = required_rate(item->accessible_output, "accessible_output");
        locus.reversible_output = required_rate(item->reversible_output, "reversible_output");
        locus.persistent_output = required_rate(item->persistent_output, "persistent_output");
        locus.maintenance = required_rate(item->maintenance, "maintenance");
        for (const auto& reaction : item->transcription)
        {
            const std::string target = reaction;
            if (!reaction_names.count(target) || !targets.insert(target).second)
                throw std::invalid_argument("Unknown or repeated chromatin transcription target " + target);
            locus.transcription.push_back(target);
        }
        if (!loci.insert(locus.name).second || locus.transcription.empty() || locus.maintenance > 1 ||
            std::abs(locus.initial_accessible + locus.initial_reversible + locus.initial_persistent - 1) > 1e-9)
            throw std::invalid_argument("Invalid chromatin name, transcription, occupancy or maintenance");
    }
    for (const auto& rule : model->division_partition)
    {
        if (rule.mode != "binomial")
            continue;
        const auto& pool = rule.pools.front();
        const auto found = std::find_if(model->species.begin(), model->species.end(),
            [&](const auto& species) { return species.name == pool; });
        if (found->substrate.size())
            throw std::invalid_argument("Binomial division requires an internal pool: " + pool);
        const double count = found->initial_amount * BioFVM::molecules_per_fmol;
        const double max_representable = 0.25 / std::numeric_limits<BioFVM::real>::epsilon();
        if (!std::isfinite(count) || count > std::min(9007199254740991.0, max_representable) ||
            std::abs(count - std::nearbyint(count)) > 1e-8)
            throw std::invalid_argument("Binomial division requires an integral initial molecule count for " + pool);
        for (const auto& [name, quantity] : found->inventory)
            if (std::floor(quantity) != quantity)
                throw std::invalid_argument("Binomial division requires integral molecular inventory for " + pool);
        for (const auto& reaction : model->reactions)
        {
            const auto touches = [&](const Chemical_Terms& terms) {
                return std::any_of(terms.begin(), terms.end(), [&](const auto& term) { return term.first == pool; });
            };
            if (touches(reaction.reactants) || touches(reaction.products) || reaction.driver == pool ||
                reaction.inhibitor == pool || reaction.catalyst == pool)
                throw std::invalid_argument("Binomial division requires a free pool without continuous reactions: " + pool);
        }
    }
    if (const auto& replication = node->replication)
        model->replication = read_replication(*replication);
    if (const auto& damage = node->dna_damage)
        model->dna_damage = read_damage(*damage);
    std::set<std::string> classes;
    for (const auto& row : node->lesion_classes)
    {
        auto damage = read_damage(*row);
        if (model->dna_damage || !classes.insert(damage.lesion_class).second)
            throw std::invalid_argument("Use unique lesion_classes without legacy dna_damage");
        model->lesion_classes.push_back(std::move(damage));
    }
    if (const auto& checkpoint = node->molecular_checkpoint)
        model->molecular_checkpoint = read_checkpoint(*checkpoint);
    if (const auto& apoptosis = node->intrinsic_apoptosis)
        model->apoptosis = read_apoptosis(*apoptosis);
    if (model->species.empty())
    {
        if (model->mitosis || !model->gene_expression.empty() || !model->reactions.empty() ||
            !model->lesion_classes.empty() || model->replication || model->dna_damage || model->molecular_checkpoint || model->apoptosis)
            throw std::invalid_argument("Intracellular chemistry requires species");
        cell.phenotype.intracellular_chemistry.reset();
    }
    else
        cell.phenotype.intracellular_chemistry = std::move(model);
}

void configure_protein_synthesis(Cell_Definition& cell, const physicell_api::ProteinSynthesisT* node)
{
    if (!node)
        return;
    auto parsed = read_protein_synthesis(*node);
    if (parsed.proteins.empty())
    {
        cell.phenotype.protein_synthesis.reset();
        return;
    }
    cell.phenotype.protein_synthesis = std::make_shared<Protein_Synthesis_Config>(std::move(parsed));
}
}
