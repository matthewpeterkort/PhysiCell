#include "simulation/cell/input/cell_config.h"

#include "simulation/cell/model/cell_definitions.h"
#include "simulation/intracellular/model/network.h"
#include "io/input/yaml_config.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/device/profile.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>
#include "simulation/intracellular/input/read.h"

namespace PhysiCell
{
using namespace chemistry_input;

void configure_intracellular_chemistry(Cell_Definition& cell, Config_Node node)
{
    if (!node)
        return;
    keys(node, {"species", "reactions", "substeps", "replication", "record_fluxes",
                "dna_damage", "molecular_checkpoint", "intrinsic_apoptosis", "division_partition", "chromatin", "gene_expression", "mitosis", "lesion_classes"});
    auto model = std::make_shared<Intracellular_Chemistry>();
    model->record_fluxes = node.get("record_fluxes").as_bool();
    model->substeps = integer(node, "substeps", 1, 1024);
    if (!model->substeps)
        throw std::invalid_argument("Intracellular chemistry substeps must be positive");
    std::set<std::string> species_names, reaction_names;
    for (const auto item : node.get("species").items())
    {
        keys(item, {"name", "substrate", "initial_fmol", "inventory", "compartment"});
        Intracellular_Species species{name(item, "name"), std::string(item.get("substrate").as_string()),
                                      number(item, "initial_fmol"), terms(item.get("inventory"))};
        if (!species_names.insert(species.name).second || (!species.substrate.empty() && item.get("initial_fmol")))
            throw std::invalid_argument("Duplicate intracellular species or initial amount specified on membrane alias");
        if (const auto scope = item.get("compartment"))
        {
            using BioFVM::primitives::Compartment;
            if (!species.substrate.empty())
                throw std::invalid_argument("Membrane aliases cannot redefine their compartment");
            const std::string_view measure = scope.as_string();
            if (measure == "nucleus") species.compartment = Compartment::nucleus;
            else if (measure == "cytoplasm") species.compartment = Compartment::cytoplasm;
            else if (measure != "cell")
                throw std::invalid_argument("Unknown compartment for " + species.name);
        }
        model->species.push_back(std::move(species));
    }
    std::set<std::string> rules, assigned;
    for (const auto item : node.get("division_partition").items())
    {
        keys(item, {"name", "pools", "fraction", "mode", "orientation", "shares"});
        Division_Partition_Config rule;
        rule.name = name(item, "name");
        rule.mode = std::string(item.get("mode").as_string("fixed_fraction"));
        if (!rules.insert(rule.name).second ||
            std::string_view(item.get("orientation").as_string("random_sister")) != "random_sister")
            throw std::invalid_argument("Invalid or repeated division_partition rule");
        for (const auto pool : item.require("pools").items())
        {
            const std::string key = pool.as_string();
            if (!species_names.contains(key) || !assigned.insert(key).second)
                throw std::invalid_argument("Unknown or repeated division_partition pool " + key);
            rule.pools.push_back(key);
        }
        if (rule.pools.empty())
            throw std::invalid_argument("Empty division_partition rule");
        if (rule.mode == "fixed_fraction")
        {
            item.require("fraction");
            rule.fraction = number(item, "fraction");
            if (*rule.fraction > 1 || item.get("shares"))
                throw std::invalid_argument("Invalid fixed division fraction");
        }
        else if (rule.mode == "empirical")
        {
            if (item.get("fraction") || !item.get("shares"))
                throw std::invalid_argument("Empirical division partition requires shares and no fraction");
            for (const auto row : item.require("shares").items())
            {
                std::map<std::string, double> values;
                for (const auto& [pool, share] : row.members())
                {
                    const auto fraction = share.as_double();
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
            if (rule.pools.size() != 1 || item.get("fraction") || item.get("shares"))
                throw std::invalid_argument("Binomial division partition accepts one pool and no share fractions");
        }
        else
            throw std::invalid_argument("Unknown division_partition mode " + rule.mode);
        model->division_partition.push_back(std::move(rule));
    }
    if (const auto mitosis = node.get("mitosis"))
        model->mitosis = read_mitosis(mitosis);
    std::set<std::string> counted_reactions;
    for (const auto item : node.get("gene_expression").items())
    {
        keys(item, {"transcript", "synthesis", "decay", "initial_molecules", "on_rate_per_min",
                    "off_rate_per_min", "initial", "daughter", "daughter_fraction"});
        auto& gene = model->gene_expression.emplace_back();
        gene.transcript = name(item, "transcript");
        gene.synthesis = name(item, "synthesis");
        gene.decay = name(item, "decay");
        gene.initial = name(item, "initial");
        gene.daughter = name(item, "daughter");
        item.require("initial_molecules");
        gene.initial_molecules = integer(item, "initial_molecules", 0, BioFVM::maximum_counted_molecules);
        gene.on_rate_per_min = required_rate(item, "on_rate_per_min");
        gene.off_rate_per_min = required_rate(item, "off_rate_per_min");
        gene.daughter_fraction = required_rate(item, "daughter_fraction");
        if (gene.on_rate_per_min + gene.off_rate_per_min > BioFVM::largest_real ||
            !assigned.insert(gene.transcript).second || !counted_reactions.insert(gene.synthesis).second ||
            !counted_reactions.insert(gene.decay).second || gene.daughter_fraction > 1 ||
            (gene.initial != "on" && gene.initial != "off" && gene.initial != "stationary") ||
            (gene.daughter != "inherit" && gene.daughter != "stationary") ||
            ((gene.initial == "stationary" || gene.daughter == "stationary") &&
             gene.on_rate_per_min + gene.off_rate_per_min == 0))
            throw std::invalid_argument("Invalid gene_expression promoter, inheritance or repeated pool or reaction");
    }
    for (const auto item : node.get("reactions").items())
    {
        keys(item, {"name", "law", "driver", "rate", "area_um2", "half_mM", "inhibitor", "inhibition_half_mM",
                    "reactants", "products", "external", "phase", "generation", "cycle_state", "regulators", "catalyst"});
        Intracellular_Reaction reaction;
        reaction.name = name(item, "name");
        if (counted_reactions.contains(reaction.name)) item.require("rate");
        reaction.law = item.get("law").as_string("constant");
        reaction.driver = item.get("driver").as_string();
        reaction.inhibitor = item.get("inhibitor").as_string();
        reaction.catalyst = item.get("catalyst").as_string();
        reaction.rate = number(item, "rate");
        reaction.half = number(item, "half_mM");
        reaction.inhibition_half = number(item, "inhibition_half_mM");
        reaction.reactants = terms(item.get("reactants"));
        reaction.products = terms(item.get("products"));
        reaction.external = item.get("external").as_bool();
        reaction.regulators = read_regulators(item.get("regulators"));
        if (item.get("phase"))
            reaction.phase = integer(item, "phase", 0, 255);
        if (item.get("generation"))
            reaction.generation = integer(item, "generation", 0, 1U << 24);
        if (item.get("cycle_state"))
        {
            const auto state = name(item, "cycle_state");
            if (state != "cycling" && state != "quiescent")
                throw std::invalid_argument("Expected cycling or quiescent in " + reaction.name);
            reaction.quiescent = state == "quiescent";
        }
        const bool transport = reaction.law == "permeation";
        if (transport)
        {
            reaction.area_um2 = number(item, "area_um2");
            if (!item.get("rate") || !reaction.area_um2 || item.get("half_mM") || reaction.external ||
                reaction.reactants.size() != 1 || reaction.products.size() != 1 ||
                reaction.reactants.front().first != reaction.driver ||
                reaction.reactants.front().second != 1 || reaction.products.front().second != 1)
                throw std::invalid_argument("Permeation requires rate, positive area_um2 and a unit transfer in " +
                                            reaction.name);
        }
        else if (item.get("area_um2"))
            throw std::invalid_argument("area_um2 requires permeation in " + reaction.name);
        const bool binding = reaction.law == "mass_action";
        const bool enzyme = reaction.law == "enzyme";
        const auto contains = [](const auto& terms, const auto& key) {
            return std::any_of(terms.begin(), terms.end(), [&](const auto& term) { return term.first == key; });
        };
        if (enzyme == reaction.catalyst.empty() ||
            (enzyme && (!item.get("rate") || !contains(reaction.reactants, reaction.driver) ||
                        contains(reaction.reactants, reaction.catalyst) || contains(reaction.products, reaction.catalyst))))
            throw std::invalid_argument("Enzyme kinetics require an explicit turnover, catalyst and consumed driver in " + reaction.name);
        if (binding)
        {
            const auto& terms = reaction.reactants;
            const bool pair = terms.size() == 2 && terms[0].second == 1 && terms[1].second == 1;
            const bool dimer = terms.size() == 1 && terms[0].second == 2;
            if (item.get("driver") || item.get("half_mM") || !item.get("rate") || !(pair || dimer))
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
    for (const auto item : node.get("chromatin").items())
    {
        keys(item, {"name", "transcription", "writer", "eraser", "initial_accessible", "initial_reversible",
                    "initial_persistent", "write_per_min", "lock_per_min", "reopen_per_min", "erase_per_min",
                    "accessible_output", "reversible_output", "persistent_output", "maintenance"});
        auto& locus = model->chromatin.emplace_back();
        locus.name = name(item, "name");
        locus.writer = read_regulators(item.get("writer"));
        locus.eraser = read_regulators(item.get("eraser"));
        locus.initial_accessible = required_rate(item, "initial_accessible");
        locus.initial_reversible = required_rate(item, "initial_reversible");
        locus.initial_persistent = required_rate(item, "initial_persistent");
        locus.write_per_min = required_rate(item, "write_per_min");
        locus.lock_per_min = required_rate(item, "lock_per_min");
        locus.reopen_per_min = required_rate(item, "reopen_per_min");
        locus.erase_per_min = required_rate(item, "erase_per_min");
        locus.accessible_output = required_rate(item, "accessible_output");
        locus.reversible_output = required_rate(item, "reversible_output");
        locus.persistent_output = required_rate(item, "persistent_output");
        locus.maintenance = required_rate(item, "maintenance");
        for (const auto reaction : item.require("transcription").items())
        {
            const std::string target = reaction.as_string();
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
    if (const auto replication = node.get("replication"))
        model->replication = read_replication(replication);
    if (const auto damage = node.get("dna_damage"))
        model->dna_damage = read_damage(damage);
    std::set<std::string> classes;
    for (const auto row : node.get("lesion_classes").items())
    {
        auto damage = read_damage(row, true);
        if (model->dna_damage || !classes.insert(damage.lesion_class).second)
            throw std::invalid_argument("Use unique lesion_classes without legacy dna_damage");
        model->lesion_classes.push_back(std::move(damage));
    }
    if (const auto checkpoint = node.get("molecular_checkpoint"))
        model->molecular_checkpoint = read_checkpoint(checkpoint);
    if (const auto apoptosis = node.get("intrinsic_apoptosis"))
        model->apoptosis = read_apoptosis(apoptosis);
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

void configure_protein_synthesis(Cell_Definition& cell, Config_Node node)
{
    if (!node)
        return;
    auto parsed = read_protein_synthesis(node);
    if (parsed.proteins.empty())
    {
        cell.phenotype.protein_synthesis.reset();
        return;
    }
    cell.phenotype.protein_synthesis = std::make_shared<Protein_Synthesis_Config>(std::move(parsed));
}
}
