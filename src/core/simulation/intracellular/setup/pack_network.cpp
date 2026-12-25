#include "simulation/intracellular/setup/network.h"
#include "simulation/intracellular/setup/inputs.h"
#include "simulation/intracellular/setup/pack.h"
#include "simulation/intracellular/setup/draw_key.h"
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

namespace PhysiCell
{
using namespace chemistry_setup;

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
    std::set<std::string> flux_names(program.flux_names.begin(), program.flux_names.end());
    std::map<std::string, primitives::PoolColumn> columns;
    for (const auto& name : program.pool_names)
        columns.emplace(name, primitives::PoolColumn{checked_index(columns.size(), "Chemical pool column")});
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
        Species_Indices indices;
        std::set<unsigned int> aliases;
        for (const auto& species : chemistry->species)
        {
            if (species.compartment != primitives::Compartment::cell)
            {
                const auto& v = definition.phenotype.volume;
                if (!(real(v.nuclear) > 0 && real(v.nuclear) < real(v.total)) || !std::isfinite(real(v.total)))
                    throw std::invalid_argument("Local compartments require positive nuclear and cytoplasmic volumes in " + definition.name);
                profile.local_volumes = true;
            }
            const auto local_index = checked_index(program.species.size() - profile.species_first,
                                                   "Profile-local chemical species index");
            if (!indices.emplace(species.name, primitives::SpeciesId{local_index}).second)
                throw std::invalid_argument("Duplicate intracellular species " + species.name + " in " + definition.name);
            if (!species.substrate.empty())
            {
                const auto index = field.find_density_index(species.substrate);
                if (index < 0 || !definition.phenotype.metabolism.has_membrane(index) || !aliases.insert(index).second)
                    throw std::invalid_argument("Invalid or repeated membrane alias " + species.substrate + " in " + definition.name);
                checked_index(program.species.size(), "Chemical species count");
                program.species.push_back(chemical_species::alias({static_cast<unsigned int>(index)}));
                continue;
            }
            checked_index(program.species.size(), "Chemical species count");
            const auto [position, added] = columns.try_emplace(species.name,
                primitives::PoolColumn{checked_index(program.pool_names.size(), "Chemical pool column")});
            if (added)
                program.pool_names.push_back(species.name);
            program.species.push_back(chemical_species::internal(position->second, real(species.initial_amount)));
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
                            touched |= program.terms[term].species.value == local;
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
                if (!flux_names.insert(label).second)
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
