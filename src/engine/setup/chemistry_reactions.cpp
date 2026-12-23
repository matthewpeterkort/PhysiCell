#include "chemistry_inputs.h"

#include "cell_model/cell_definitions.h"
#include "cell_model/intracellular_chemistry.h"
#include "field/microenvironment.h"
#include "simulation/population_setup.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace PhysiCell::chemistry_setup
{
namespace
{
using namespace BioFVM;

unsigned int molecule_key(std::string_view name)
{
    unsigned int value = 2166136261u;
    for (const auto character : name)
        value = (value ^ static_cast<unsigned char>(character)) * 16777619u;
    return value;
}

bool close_inventory(double lhs, double rhs)
{
    return std::abs(lhs - rhs) <= 1e-10 * std::max({1.0, std::abs(lhs), std::abs(rhs)});
}

using Inventory = std::map<std::string, double>;

Inventory inventory_of(const Intracellular_Chemistry& chemistry, unsigned int index,
                       const Protein_Synthesis_Config* synthesis)
{
    Inventory result;
    const auto& species = chemistry.species[index];
    for (const auto& [key, value] : species.inventory)
        result[key] += value;
    if (synthesis)
        for (const auto& protein : synthesis->proteins)
            if (species.name == protein.name ||
                (protein.immature_pool && species.name == *protein.immature_pool))
                if (result.empty())
                    result[protein.name] = 1;
    return result;
}

Inventory reaction_inventory_delta(const Intracellular_Chemistry& chemistry,
                                   const Intracellular_Reaction& reaction,
                                   const Protein_Synthesis_Config* synthesis)
{
    Inventory result;
    const auto apply = [&](const Chemical_Terms& terms, double sign) {
        for (const auto& [name, coefficient] : terms)
        {
            const auto found = std::find_if(chemistry.species.begin(), chemistry.species.end(),
                [&](const auto& species) { return species.name == name; });
            if (found == chemistry.species.end())
                continue;
            const auto index = static_cast<unsigned int>(found - chemistry.species.begin());
            for (const auto& [inventory, weight] : inventory_of(chemistry, index, synthesis))
                result[inventory] += sign * coefficient * weight;
        }
    };
    apply(reaction.reactants, -1.0);
    apply(reaction.products, 1.0);
    return result;
}

struct Bound_Turnover
{
    std::string protein;
    unsigned int amino{};
    unsigned int residues{};
    double recovered{};
    bool structural{};
};

struct Resolved_Protein
{
    const Protein_Production_Config* source{};
    unsigned int mature{}, product{}, immature = no_chemical_index;
    bool structural{};
    regulator_range regulators{}, turnover_regulators{};
    production_variation_parameters variation{};
};

struct Protein_Packing
{
    const Protein_Synthesis_Config* config{};
    std::map<std::string, Bound_Turnover> bound_turnover;
    std::vector<Resolved_Protein> proteins;
};

std::uint64_t stable_name_key(const std::string& name)
{
    std::uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char character : name)
    {
        hash ^= character;
        hash *= 1099511628211ULL;
    }
    return hash;
}

template<class Activity>
void configure_switch(production_variation_parameters& variation, const Activity& activity)
{
    variation.activity = true;
    variation.on_rate = real(activity.on_rate_per_min);
    variation.off_rate = real(activity.off_rate_per_min);
    variation.initial = activity.initial == "on" ? production_initial_state::on :
        activity.initial == "stationary" ? production_initial_state::stationary : production_initial_state::off;
    variation.daughter = activity.daughter == "stationary" ?
        production_daughter_state::stationary : production_daughter_state::inherit;
}

unsigned int variation_column(chemistry_program& program, const production_target& target)
{
    const auto found = std::find(program.variation_targets.begin(), program.variation_targets.end(), target);
    if (found != program.variation_targets.end())
        return checked_index(static_cast<std::size_t>(found - program.variation_targets.begin()),
                             "Production variation column");
    const auto column = checked_index(program.variation_targets.size(), "Production variation column");
    program.variation_targets.push_back(target);
    return column;
}

void validate_resource_pair(const Chemistry_Inputs& inputs, unsigned int energy, unsigned int spent,
                            bool coupled, const std::string& cell_name)
{
    const auto energy_inventory = inventory_of(inputs.chemistry, energy, nullptr);
    const auto spent_inventory = inventory_of(inputs.chemistry, spent, nullptr);
    if (energy_inventory != spent_inventory)
        throw std::invalid_argument("ATP and ADP inventory tags must match for " + cell_name);
    for (const auto& reaction : inputs.chemistry.reactions)
    {
        const auto amount = [&](const Chemical_Terms& terms, const std::string& name) {
            double total = 0;
            for (const auto& [item, coefficient] : terms)
                if (item == name) total += coefficient;
            return total;
        };
        const auto& energy_name = inputs.chemistry.species[energy].name;
        const auto& spent_name = inputs.chemistry.species[spent].name;
        const double energy_in = amount(reaction.reactants, energy_name);
        const double energy_out = amount(reaction.products, energy_name);
        const double spent_in = amount(reaction.reactants, spent_name);
        const double spent_out = amount(reaction.products, spent_name);
        if ((coupled && (energy_out > 0 || spent_in > 0)) ||
            (energy_in > 0 && spent_out < energy_in) ||
            (coupled && spent_out > energy_in && (reaction.external || spent_inventory.empty())))
            throw std::invalid_argument("ATP use must return ADP and respect the configured recharge path: " + reaction.name);
    }
}

Protein_Packing prepare_protein_synthesis(chemistry_program& program, const Chemistry_Inputs& inputs,
                                          const Cell_Definition& definition, chemical_profile& profile)
{
    Protein_Packing packed;
    const auto& chemistry = inputs.chemistry;
    const auto* source = definition.phenotype.protein_synthesis.get();
    const auto* coupling = inputs.coupling;
    if (!source && !coupling)
        return packed;
    packed.config = source;
    auto& plan = profile.synthesis;
    const bool memory = coupling && coupling->maintenance_memory_min;
    const bool regulated = source && std::any_of(source->capacity_regulators.begin(), source->capacity_regulators.end(),
        [](const auto& r) { return r.source == "maintenance_shortfall" && !r.activates; });
    if (memory != regulated)
        throw std::invalid_argument("maintenance_memory_min requires an inhibitory maintenance_shortfall capacity regulator in " + definition.name);
    const auto amino_pool = [&](const std::string& name) {
        const auto found = inputs.indices.find(name);
        if (found == inputs.indices.end())
            throw std::invalid_argument("Unknown protein synthesis pool " + name + " in " + definition.name);
        const auto index = found->second;
        if (chemistry.species[index].substrate.empty())
            return index;
        const auto substrate = inputs.field.find_density_index(chemistry.species[index].substrate);
        const auto membrane = std::find_if(definition.phenotype.metabolism.membrane.begin(),
            definition.phenotype.metabolism.membrane.end(),
            [&](const auto& item) { return item.substrate == static_cast<unsigned int>(substrate); });
        if (substrate < 0 || membrane == definition.phenotype.metabolism.membrane.end() || !membrane->transport_only)
            throw std::invalid_argument("Protein amino acid aliases must use a transport-only membrane pool in " + definition.name);
        if (definition.phenotype.metabolism.biosynthesis)
        {
            const auto& biosynthesis = *definition.phenotype.metabolism.biosynthesis;
            if (std::any_of(biosynthesis.stoichiometry.begin(), biosynthesis.stoichiometry.end(),
                            [&](const auto& term) { return term.substrate == static_cast<unsigned int>(substrate); }) ||
                std::any_of(biosynthesis.maintenance.begin(), biosynthesis.maintenance.end(),
                            [&](const auto& term) { return term.substrate == static_cast<unsigned int>(substrate); }))
                throw std::invalid_argument("Membrane amino acid cannot also feed bulk biosynthesis or maintenance in " +
                                            definition.name);
        }
        return index;
    };
    if (coupling)
    {
        const auto& metabolism = definition.phenotype.metabolism;
        const auto& atp = *metabolism.atp;
        if (atp.glycolytic_atp_per_lactate > 0 &&
            (!metabolism.glycolysis || metabolism.glycolysis->lactate != atp.lactate ||
             std::any_of(metabolism.conversions.begin(), metabolism.conversions.end(),
                         [&](const auto& c) { return c.product == atp.lactate; })))
            throw std::invalid_argument("ATP coupling requires lactate from glycolysis alone in " + definition.name);
        plan.energy = inputs.internal(coupling->energy_pool);
        plan.spent = inputs.internal(coupling->spent_energy_pool);
        plan.reference_volume = real(coupling->reference_volume_um3);
        plan.maintenance = real(coupling->maintenance_fmol_per_min);
        plan.max_recharges = real(coupling->max_recharges_per_carrier_per_min);
        plan.memory_min = coupling->maintenance_memory_min ? real(*coupling->maintenance_memory_min) : real(0);
        plan.solid_basis = coupling->size_basis == "solid";
    }
    if (source)
    {
        const auto energy = inputs.internal(source->energy_pool);
        const auto spent = inputs.internal(source->spent_energy_pool);
        if (coupling && (energy != plan.energy || spent != plan.spent ||
                         source->size_basis != coupling->size_basis ||
                         !close_inventory(source->reference_volume_um3, coupling->reference_volume_um3)))
            throw std::invalid_argument("Protein synthesis and ATP coupling pools, size basis and reference volume must match in " +
                                        definition.name);
        plan.energy = energy;
        plan.spent = spent;
        plan.reference_volume = real(source->reference_volume_um3);
        plan.capacity = real(source->capacity_fmol_residues_per_min);
        plan.solid_basis = source->size_basis == "solid";
        plan.amino = amino_pool(source->amino_acid_pool);
        if (plan.amino == plan.energy || plan.amino == plan.spent)
            throw std::invalid_argument("Protein precursor and ATP pools must be distinct in " + definition.name);
        if (source->solid_growth)
        {
            if (!plan.solid_basis)
                throw std::invalid_argument("solid_growth requires size_basis solid in " + definition.name);
            plan.solid_yield = real(source->solid_growth->solid_um3_per_fmol_residue);
            plan.nuclear_fraction = real(source->solid_growth->nuclear_fraction);
            if (definition.phenotype.metabolism.biosynthesis &&
                definition.phenotype.metabolism.biosynthesis->volume_per_biomass_fmol > 0)
                throw std::invalid_argument("solid_growth conflicts with metabolic biomass volume growth in " + definition.name);
        }
        plan.capacity_regulators = inputs.pack(program, source->capacity_regulators);
        std::set<unsigned int> protein_form_pools;
        for (const auto& protein : source->proteins)
        {
            const auto mature = inputs.internal(protein.name);
            const auto product = protein.immature_pool ? inputs.internal(*protein.immature_pool) : mature;
            const auto immature = protein.immature_pool ? product : no_chemical_index;
            if (!protein_form_pools.insert(mature).second ||
                (protein.immature_pool && !protein_form_pools.insert(product).second))
                throw std::invalid_argument("Protein synthesis pools cannot be shared between targets in " +
                                            definition.name + ": " + protein.name);
            if (mature == plan.energy || mature == plan.spent || mature == plan.amino ||
                product == plan.energy || product == plan.spent || product == plan.amino)
                throw std::invalid_argument("Protein pools must be distinct from precursor and ATP pools in " +
                                            definition.name + ": " + protein.name);
            const bool structural = source->solid_growth &&
                std::find(source->solid_growth->proteins.begin(), source->solid_growth->proteins.end(), protein.name) !=
                    source->solid_growth->proteins.end();
            production_variation_parameters variation;
            variation.target_key = stable_name_key("translation:" + protein.name);
            if (protein.translation_activity)
                configure_switch(variation, *protein.translation_activity);
            for (const auto& capacity : source->expression_capacities)
                if (std::find(capacity.targets.begin(), capacity.targets.end(), protein.name) != capacity.targets.end())
                {
                    if (variation.capacity)
                        throw std::invalid_argument("Overlapping expression capacity groups for " + protein.name);
                    variation.capacity = true;
                    variation.capacity_key = stable_name_key("capacity:" + capacity.name);
                    variation.log_sigma = real(capacity.log_sigma);
                    variation.rho = real(capacity.rho);
                }
            if (variation.activity || variation.capacity)
                variation.column = variation_column(program, {protein.name});
            packed.proteins.push_back({&protein, mature, product, immature, structural,
                inputs.pack(program, protein.regulators), inputs.pack(program, protein.turnover_regulators), variation});
        }
        for (const auto& name : source->solid_growth ? source->solid_growth->proteins : std::vector<std::string>{})
            if (std::none_of(source->proteins.begin(), source->proteins.end(),
                             [&](const auto& item) { return item.name == name; }))
                throw std::invalid_argument("Unknown structural protein " + name + " in " + definition.name);
    }
    validate_resource_pair(inputs, plan.energy, plan.spent, plan.coupled(), definition.name);

    if (!source)
        return packed;

    std::set<std::string> declared_targets;
    std::set<unsigned int> counted_keys;
    std::set<std::string> used_degradation_reactions;
    std::set<std::string> generated_names;
    for (const auto& protein : packed.proteins)
    {
        const auto& p = *protein.source;
        if (!declared_targets.insert(p.name).second)
            throw std::invalid_argument("Duplicate protein synthesis target " + p.name + " in " + definition.name);
        const auto free_inventory = inventory_of(chemistry, protein.mature, source);
        const auto free_tag = free_inventory.find(p.name);
        if (!free_inventory.empty() &&
            (free_inventory.size() != 1 || free_tag == free_inventory.end() || !close_inventory(free_tag->second, 1)))
            throw std::invalid_argument("Mature protein pool must carry exactly one copy of its own identity: " +
                                        definition.name + "." + p.name);
        if (p.initial_molecules)
        {
            if (p.immature_pool || protein.structural || chemistry.substeps != 1 ||
                chemistry.species[protein.mature].initial_amount != 0)
                throw std::invalid_argument("Counted protein requires an unused free pool, no maturation or solid growth, and one chemistry step in " +
                                            definition.name + "." + p.name);
            const auto key = molecule_key(p.name);
            if (!counted_keys.insert(key).second)
                throw std::invalid_argument("Counted protein names collide in the stable molecule stream: " + p.name);
            auto& pool = program.species[profile.species_first + protein.mature];
            pool.counted = true;
            profile.synthesis.counted = true;
            pool.partition.group = 1;
            pool.partition.mode = chemical_partition_mode::binomial;
            pool.partition.draw_key = key;
            profile.partitions = true;
            pool.initial = real(*p.initial_molecules / molecules_per_fmol);
            for (const auto& reaction : chemistry.reactions)
            {
                const auto uses_pool = [&](const auto& term) { return term.first == p.name; };
                if (reaction.driver == p.name || reaction.catalyst == p.name || reaction.inhibitor == p.name ||
                    std::any_of(reaction.reactants.begin(), reaction.reactants.end(), uses_pool) ||
                    std::any_of(reaction.products.begin(), reaction.products.end(), uses_pool))
                    throw std::invalid_argument("Counted protein pool must remain free outside generated production and turnover: " +
                                                definition.name + "." + p.name);
            }
        }
        if (p.immature_pool)
        {
            const auto& immature = *p.immature_pool;
            for (const auto& r : chemistry.reactions)
            {
                const auto uses = [&](const auto& term) { return term.first == immature; };
                if (r.driver == immature || r.catalyst == immature || r.inhibitor == immature ||
                    std::any_of(r.reactants.begin(), r.reactants.end(), uses) ||
                    std::any_of(r.products.begin(), r.products.end(), uses))
                    throw std::invalid_argument("Immature pool " + immature + " is reserved for maturation");
            }
            const auto immature_inventory = inventory_of(chemistry, protein.immature, source);
            if (immature_inventory != free_inventory)
                throw std::invalid_argument("Immature and mature pools must carry the same protein identity: " +
                                            definition.name + "." + p.name);
        }
        if (p.half_life_min)
        {
            const auto generated = "degrade_" + p.name;
            if (std::any_of(chemistry.reactions.begin(), chemistry.reactions.end(),
                            [&](const auto& reaction) { return reaction.name == generated; }) ||
                !generated_names.insert(generated).second)
                throw std::invalid_argument("Generated protein turnover reaction name collides: " + generated);
        }
        for (const auto& [prefix, enabled] : std::array{
                 std::pair{"synthesize_", true}, std::pair{"mature_", bool(p.immature_pool)}})
        {
            if (!enabled) continue;
            const auto generated = std::string(prefix) + p.name;
            if (std::any_of(chemistry.reactions.begin(), chemistry.reactions.end(),
                            [&](const auto& reaction) { return reaction.name == generated; }) ||
                !generated_names.insert(generated).second)
                throw std::invalid_argument("Generated protein reaction name collides: " + generated);
        }

        const double recovered = static_cast<double>(p.residues_per_protein) * p.recycling_fraction.value_or(0);
        for (const auto& reaction_name : p.degradation_reactions)
        {
            const auto found = std::find_if(chemistry.reactions.begin(), chemistry.reactions.end(),
                [&](const auto& reaction) { return reaction.name == reaction_name; });
            if (found == chemistry.reactions.end() || found->law != "first_order" ||
                !used_degradation_reactions.insert(reaction_name).second)
                throw std::invalid_argument("Protein degradation must name a unique existing first_order reaction: " +
                                            reaction_name + " for " + definition.name + "." + p.name);
            for (const auto& term : found->products)
                if (term.first == source->amino_acid_pool)
                    throw std::invalid_argument("Selective turnover credits recycled residues automatically");
            const auto delta = reaction_inventory_delta(chemistry, *found, source);
            const auto lost = delta.find(p.name);
            if (lost == delta.end() || !close_inventory(lost->second, -1) ||
                std::any_of(delta.begin(), delta.end(), [&](const auto& item) {
                    return item.first != p.name && !close_inventory(item.second, 0);
                }))
                throw std::invalid_argument("Degradation reaction must lose exactly one " + p.name +
                                            " identity and preserve all partner tags: " + reaction_name);
            const bool from_bound = std::any_of(found->reactants.begin(), found->reactants.end(), [&](const auto& term) {
                const auto species = inputs.indices.find(term.first);
                if (species == inputs.indices.end()) return false;
                const auto index = species->second;
                if (term.first == p.name || (p.immature_pool && term.first == *p.immature_pool)) return false;
                const auto inventory = inventory_of(chemistry, index, source);
                const auto tag = inventory.find(p.name);
                return tag != inventory.end() && term.second * tag->second >= 1.0;
            });
            if (!from_bound)
                throw std::invalid_argument("degradation_reactions must name bound-protein first_order turnover: " +
                                            reaction_name);
            packed.bound_turnover.emplace(reaction_name,
                Bound_Turnover{p.name, plan.amino, p.residues_per_protein, recovered, protein.structural});
        }

        for (const auto& reaction : chemistry.reactions)
        {
            const auto delta = reaction_inventory_delta(chemistry, reaction, source);
            if (delta.contains(p.name) && delta.at(p.name) > 1e-10)
                throw std::invalid_argument("Explicit source conflicts with protein synthesis for " + p.name +
                                            " in reaction " + reaction.name);
            if (delta.contains(p.name) && delta.at(p.name) < -1e-10 &&
                !packed.bound_turnover.contains(reaction.name))
                throw std::invalid_argument("Unspecified net protein loss for " + p.name +
                                            " in reaction " + reaction.name);
        }
    }
    if (source->solid_growth)
    {
        double structural_volume = 0;
        for (const auto& protein : packed.proteins)
        {
            if (!protein.structural) continue;
            const auto& p = *protein.source;
            for (unsigned int index = 0; index < chemistry.species.size(); ++index)
            {
                const auto inventory = inventory_of(chemistry, index, source);
                const auto tag = inventory.find(p.name);
                if (tag != inventory.end())
                    structural_volume += chemistry.species[index].initial_amount * tag->second *
                        static_cast<double>(p.residues_per_protein) * source->solid_growth->solid_um3_per_fmol_residue;
            }
        }
        const double nuclear = structural_volume * source->solid_growth->nuclear_fraction;
        const double cytoplasmic = structural_volume - nuclear;
        const auto& volume = definition.phenotype.volume;
        if (nuclear > volume.nuclear_solid + 1e-10 * std::max(1.0, volume.nuclear_solid) ||
            cytoplasmic > volume.cytoplasmic_solid + 1e-10 * std::max(1.0, volume.cytoplasmic_solid))
            throw std::invalid_argument("Initial structural protein volume exceeds cell solids in " + definition.name);
    }
    return packed;
}

void pack_reactions(chemistry_program& program, const Chemistry_Inputs& inputs,
                    const Protein_Packing& proteins)
{
    const auto& chemistry = inputs.chemistry;
    const auto& indices = inputs.indices;
    for (const auto& source : chemistry.reactions)
    {
        chemical_reaction reaction{};
        reaction.first = checked_index(program.terms.size(), "Chemical term offset");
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
                // Expand identical binding partners once so the kernel evaluates k [A] [A].
                const bool dimer = !products && reaction.law == chemical_rate::mass_action && coefficient == 2;
                if (dimer)
                {
                    checked_index(program.terms.size(), "Chemical term count");
                    program.terms.push_back({index, 1});
                }
                checked_index(program.terms.size(), "Chemical term count");
                program.terms.push_back({index, dimer ? real(1) : real(coefficient)});
                for (const auto& [inventory, weight] : inventory_of(chemistry, index, proteins.config))
                    (products ? balance[inventory].second : balance[inventory].first) += coefficient * weight;
            }
        };
        append(source.reactants, false);
        reaction.products = checked_index(program.terms.size(), "Chemical product term offset");
        append(source.products, true);
        if (const auto found = proteins.bound_turnover.find(source.name); found != proteins.bound_turnover.end())
        {
            const auto& turnover = found->second;
            if (turnover.recovered > 0)
            {
                checked_index(program.terms.size(), "Chemical turnover term offset");
                program.terms.push_back({turnover.amino, real(turnover.recovered)});
            }
            reaction.action = production_action::bound_turnover;
            reaction.residues = real(turnover.residues);
            reaction.structural = turnover.structural;
        }
        reaction.end = checked_index(program.terms.size(), "Chemical reaction term end");
        if (!source.external)
            for (const auto& [inventory, amount] : balance)
                if ((!proteins.bound_turnover.contains(source.name) ||
                     inventory != proteins.bound_turnover.at(source.name).protein) &&
                    (!std::isfinite(amount.first) || !std::isfinite(amount.second) ||
                     std::abs(amount.first - amount.second) > 1e-10 * std::max(amount.first, amount.second)))
                    throw std::invalid_argument("Reaction " + source.name + " does not conserve " + inventory);
        checked_index(program.reactions.size(), "Chemical reaction count");
        program.reactions.push_back(reaction);
    }
}

void pack_gene_expression(chemistry_program& program, const Chemistry_Inputs& inputs,
                          chemical_profile& profile)
{
    const auto& reactions = inputs.chemistry.reactions;
    for (const auto& gene : inputs.chemistry.gene_expression)
    {
        const auto index = inputs.internal(gene.transcript);
        auto& pool = program.species[profile.species_first + index];
        const auto& plan = profile.synthesis;
        if (inputs.chemistry.species[index].initial_amount != 0 || pool.partition.group ||
            index == plan.energy || index == plan.spent || index == plan.amino)
            throw std::invalid_argument("Transcript needs a dedicated pool initialized by gene_expression: " + gene.transcript);

        const auto key = "transcription:" + gene.transcript;
        const auto stream = molecule_key(key);
        chemical_reaction* production = nullptr;
        chemical_reaction* decay = nullptr;
        for (std::size_t i = profile.reaction_first; i < program.reactions.size(); ++i)
        {
            auto& r = program.reactions[i];
            const auto offset = i - profile.reaction_first;
            if (r.counted && r.count_key == stream)
                throw std::invalid_argument("Counted molecule stream collision for " + gene.transcript);
            const bool ordinary = offset < reactions.size() && r.action == production_action::none;
            const bool makes = ordinary && reactions[offset].name == gene.synthesis;
            const bool loses = ordinary && reactions[offset].name == gene.decay;
            for (auto j = r.first; j < r.end; ++j)
            {
                const auto& term = program.terms[j];
                if (term.species != index) continue;
                if (makes && j >= r.products && term.coefficient == 1 && r.law == chemical_rate::constant)
                    production = &r;
                else if (loses && j < r.products && r.products == r.first + 1 &&
                         term.coefficient == 1 && r.law == chemical_rate::first_order && r.driver == index)
                    decay = &r;
                else
                    throw std::invalid_argument("Invalid or competing transcript reaction for " + gene.transcript);
            }
        }
        if (!production || !decay)
            throw std::invalid_argument("Missing transcript synthesis or decay reaction for " + gene.transcript);
        production->action = production_action::transcription;
        decay->action = production_action::transcript_decay;
        production->counted = decay->counted = true;
        production->count_key = decay->count_key = stream;
        auto& variation = production->variation;
        configure_switch(variation, gene);
        variation.target_key = stable_name_key(key);
        variation.column = variation_column(program, {gene.transcript, pool.column});
        pool.counted = true;
        pool.initial = real(gene.initial_molecules / molecules_per_fmol);
        pool.partition = {.group = 1, .fraction = real(1 - gene.daughter_fraction),
                          .mode = chemical_partition_mode::transcript, .draw_key = stream};
        profile.partitions = profile.synthesis.counted = true;
    }
}

void append_generated_reaction(chemistry_program& program, chemical_reaction reaction,
                                            const std::vector<std::pair<unsigned int, real>>& reactants,
                                            const std::vector<std::pair<unsigned int, real>>& products)
{
    reaction.first = checked_index(program.terms.size(), "Generated reaction term offset");
    for (const auto& [species, coefficient] : reactants)
    {
        checked_index(program.terms.size(), "Generated reaction term count");
        program.terms.push_back({species, coefficient});
    }
    reaction.products = checked_index(program.terms.size(), "Generated reaction product offset");
    for (const auto& [species, coefficient] : products)
    {
        checked_index(program.terms.size(), "Generated reaction term count");
        program.terms.push_back({species, coefficient});
    }
    reaction.end = checked_index(program.terms.size(), "Generated reaction term end");
    checked_index(program.reactions.size(), "Generated reaction count");
    program.reactions.push_back(reaction);
}

std::vector<std::string> append_protein_reactions(chemistry_program& program, const Chemistry_Inputs& inputs,
                                                  Protein_Packing& proteins, chemical_profile& profile)
{
    std::vector<std::string> names;
    std::stable_sort(proteins.proteins.begin(), proteins.proteins.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.source->priority < rhs.source->priority;
    });
    for (const auto& protein : proteins.proteins)
    {
        const auto& source = *protein.source;
        chemical_reaction reaction{};
        reaction.law = chemical_rate::constant;
        reaction.driver = no_chemical_index;
        reaction.inhibitor = no_chemical_index;
        reaction.rate = real(source.synthesis_fmol_per_min);
        reaction.generation = source.generation.value_or(no_chemical_index);
        reaction.phase = source.phase ? inputs.phase(*source.phase) : no_chemical_index;
        reaction.regulators = protein.regulators;
        reaction.action = production_action::synthesis;
        reaction.priority = source.priority;
        reaction.residues = real(source.residues_per_protein);
        reaction.structural = protein.structural;
        reaction.variation = protein.variation;
        reaction.counted = source.initial_molecules.has_value();
        reaction.count_key = reaction.counted ? molecule_key(source.name) : 0;
        const auto energy = real(source.energy_per_protein);
        append_generated_reaction(program, reaction,
            {{profile.synthesis.amino, real(source.residues_per_protein)},
             {profile.synthesis.energy, energy}},
            {{protein.product, real(1)}, {profile.synthesis.spent, energy}});
        names.push_back("synthesize_" + source.name);
    }
    for (const auto& protein : proteins.proteins)
    {
        const auto& source = *protein.source;
        if (protein.immature == no_chemical_index)
            continue;
        chemical_reaction reaction{};
        reaction.law = chemical_rate::first_order;
        reaction.driver = protein.immature;
        reaction.inhibitor = no_chemical_index;
        reaction.rate = real(*source.maturation_per_min);
        reaction.action = production_action::maturation;
        append_generated_reaction(program, reaction, {{protein.immature, real(1)}}, {{protein.mature, real(1)}});
        names.push_back("mature_" + source.name);
    }
    for (const auto& protein : proteins.proteins)
    {
        const auto& source = *protein.source;
        if (!source.half_life_min)
            continue;
        const double rate = std::log(2.0) / *source.half_life_min;
        if (!std::isfinite(rate) || !(rate > 0) || rate > largest_real || !std::isnormal(real(rate)))
            throw std::invalid_argument("half_life_min gives an unrepresentable turnover rate for " + source.name);
        chemical_reaction reaction{};
        reaction.law = chemical_rate::first_order;
        reaction.driver = protein.mature;
        reaction.inhibitor = no_chemical_index;
        reaction.rate = real(rate);
        reaction.regulators = protein.turnover_regulators;
        reaction.action = production_action::turnover;
        reaction.residues = real(source.residues_per_protein);
        reaction.structural = protein.structural;
        reaction.counted = source.initial_molecules.has_value();
        reaction.count_key = reaction.counted ? molecule_key(source.name) : 0;
        std::vector<std::pair<unsigned int, real>> products;
        const double recovered = source.residues_per_protein * source.recycling_fraction.value_or(0);
        if (recovered > 0)
            products.emplace_back(profile.synthesis.amino, real(recovered));
        append_generated_reaction(program, reaction, {{protein.mature, real(1)}}, products);
        names.push_back("degrade_" + source.name);
    }
    return names;
}

}
std::vector<std::string> pack_cell_reactions(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs,
                                              const Cell_Definition& definition, BioFVM::chemical_profile& profile)
{
    auto proteins = prepare_protein_synthesis(program, inputs, definition, profile);
    pack_reactions(program, inputs, proteins);
    auto names = append_protein_reactions(program, inputs, proteins, profile);
    pack_gene_expression(program, inputs, profile);
    return names;
}
}
