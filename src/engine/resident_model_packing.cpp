/*
###############################################################################
# If you use PhysiCell in your project, please cite PhysiCell and the version #
# number, such as below:                                                      #
#                                                                             #
# We implemented and solved the model using PhysiCell (Version x.y.z) [1].    #
#                                                                             #
# [1] A Ghaffarizadeh, R Heiland, SH Friedman, SM Mumenthaler, and P Macklin, #
#     PhysiCell: an Open Source Physics-Based Cell Simulator for Multicellu-  #
#     lar Systems, PLoS Comput. Biol. 14(2): e1005991, 2018                   #
#     DOI: 10.1371/journal.pcbi.1005991                                       #
#                                                                             #
# See VERSION.txt or call get_PhysiCell_version() to get the current version  #
#     x.y.z. Call display_citations() to get detailed information on all cite-#
#     able software used in your PhysiCell application.                       #
#                                                                             #
# Because PhysiCell extensively uses BioFVM, we suggest you also cite BioFVM  #
#     as below:                                                               #
#                                                                             #
# We implemented and solved the model using PhysiCell (Version x.y.z) [1],    #
# with BioFVM [2] to solve the transport equations.                           #
#                                                                             #
# [1] A Ghaffarizadeh, R Heiland, SH Friedman, SM Mumenthaler, and P Macklin, #
#     PhysiCell: an Open Source Physics-Based Cell Simulator for Multicellu-  #
#     lar Systems, PLoS Comput. Biol. 14(2): e1005991, 2018                   #
#     DOI: 10.1371/journal.pcbi.1005991                                       #
#                                                                             #
# [2] A Ghaffarizadeh, SH Friedman, and P Macklin, BioFVM: an efficient para- #
#     llelized diffusive transport solver for 3-D biological simulations,     #
#     Bioinformatics 32(8): 1256-8, 2016. DOI: 10.1093/bioinformatics/btv730  #
#                                                                             #
###############################################################################
#                                                                             #
# BSD 3-Clause License (see https://opensource.org/licenses/BSD-3-Clause)     #
#                                                                             #
# Copyright (c) 2015-2025, Paul Macklin and the PhysiCell Project             #
# All rights reserved.                                                        #
#                                                                             #
# Redistribution and use in source and binary forms, with or without          #
# modification, are permitted provided that the following conditions are met: #
#                                                                             #
# 1. Redistributions of source code must retain the above copyright notice,   #
# this list of conditions and the following disclaimer.                       #
#                                                                             #
# 2. Redistributions in binary form must reproduce the above copyright        #
# notice, this list of conditions and the following disclaimer in the         #
# documentation and/or other materials provided with the distribution.        #
#                                                                             #
# 3. Neither the name of the copyright holder nor the names of its            #
# contributors may be used to endorse or promote products derived from this   #
# software without specific prior written permission.                         #
#                                                                             #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" #
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE   #
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE  #
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE   #
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR         #
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF        #
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS    #
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN     #
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)     #
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE  #
# POSSIBILITY OF SUCH DAMAGE.                                                 #
#                                                                             #
###############################################################################
*/

#include "resident_model_packing.h"
#include "cell_model/cell_definitions.h"
#include "cell_model/signal_behavior.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

using namespace BioFVM;

namespace PhysiCell
{

static gpu_rule pack_rule(const Microenvironment& field, const Signal_Behavior& dictionary,
                          const Cell_Definitions& definitions, const Hypothesis_Rule& rule,
                          resident_rule_program& program)
{
    auto& signals = program.signals;
    const auto first = static_cast<unsigned int>(signals.size());
    for (const auto& input : rule.signals)
    {
        const auto substrate = field.find_density_index(input.name);
        const auto signal = dictionary.find_signal_index(input.name);
        if (signal < 0)
            throw std::invalid_argument("Unknown resident CUDA signal " + input.name);
        gpu_rule_signal packed{real(dictionary.signal_scale(signal)), real(input.half_max), real(input.hill_power),
                               0, input.increases, input.applies_to_dead};
        if (substrate >= 0)
            packed.index = static_cast<unsigned int>(substrate);
        else if (signal == dictionary.find_signal_index("pressure"))
            packed.source = gpu_rule_input::pressure;
        else if (signal == dictionary.find_signal_index("damage"))
            packed.source = gpu_rule_input::damage;
        else if (signal == dictionary.find_signal_index("dead"))
            packed.source = gpu_rule_input::dead;
        else
        {
            auto& contacts = program.contacts;
            auto* column = &contacts.live;
            if (signal == dictionary.find_signal_index("contact with dead cell"))
                column = &contacts.dead;
            else if (signal != dictionary.find_signal_index("contact with live cell"))
            {
                const auto match = std::find_if(definitions.ordered.begin(), definitions.ordered.end(), [&](const auto& type) {
                    return signal == dictionary.find_signal_index("contact with " + type->name);
                });
                if (match == definitions.ordered.end())
                    throw std::invalid_argument("Unsupported resident CUDA signal " + input.name + " in rule " + rule.behavior);
                if (contacts.by_type.empty())
                    contacts.by_type.resize(definitions.ordered.size(), no_rule_column);
                column = &contacts.by_type[match - definitions.ordered.begin()];
            }
            if (*column == no_rule_column)
                *column = contacts.width++;
            packed.source = gpu_rule_input::contact;
            packed.index = *column;
        }
        signals.push_back(packed);
    }
    return {real(rule.base_value), real(rule.min_value), real(rule.max_value), first, static_cast<unsigned int>(signals.size())};
}

gpu_phenotype_input pack_phenotype_input(const Phenotype& phenotype)
{
	const auto& volume = phenotype.volume;
	const auto& rates = volume.rates();
	const auto& integrity = phenotype.cell_integrity;
	return {real(volume.total), real(volume.nuclear), real(volume.fluid), real(volume.nuclear_solid),
	        real(volume.cytoplasmic_solid), real(volume.calcified_fraction), real(volume.target_fluid_fraction),
	        real(volume.target_solid_nuclear), real(volume.target_cytoplasmic_to_nuclear_ratio),
	        real(rates.fluid_change_rate), real(rates.nuclear_biomass_change_rate), real(rates.cytoplasmic_biomass_change_rate),
	        real(rates.calcification_rate), real(integrity.damage), real(integrity.damage_rate), real(integrity.damage_repair_rate)};
}

static unsigned int pack_resident_cycle(resident_population& initial, const Cycle_Model& model, Cycle_Data data)
{
	const auto first_phase = static_cast<unsigned int>(initial.phases.size());
	for (std::size_t index = 0; index < model.phases.size(); ++index)
	{
		const auto& phase = model.phases[index];
		const auto first = static_cast<unsigned int>(initial.links.size());
		for (const auto& link : model.phase_links[index])
			initial.links.push_back({real(data.transition_rate(index, link.end_phase_index)), link.end_phase_index,
			                         link.fixed_duration, link.arrest_until_rupture});
		initial.phases.push_back({{real(data.elapsed_time_in_phase), first, static_cast<unsigned int>(initial.links.size()),
		                          phase.division_at_phase_exit, phase.removal_at_phase_exit}, phase.entry});
	}
	return first_phase;
}

static void pack_resident_rules(const Microenvironment& field, const Signal_Behavior& dictionary,
                                const Cell_Definitions& definitions, resident_population& initial,
                                Cell_Definition& definition, resident_type& type)
{
    auto& program = initial.rule_program;
    auto& rates = program.rates;
    const auto first_binding = rates.bindings.size();
    const auto first_signal = program.signals.size();
    rates.offsets.push_back(first_binding);
    type.first_rule = program.rules.size();
    unsigned int rate_width = 0;
    for (const auto& rule : definition.rules)
    {
        resident_rule compiled{};
        const auto behavior = rule.behavior_index;
        if (behavior == dictionary.find_behavior_index("migration speed"))
            compiled.target.behavior = resident_behavior::migration_speed;
        else if (behavior == dictionary.find_behavior_index("apoptosis") ||
                 behavior == dictionary.find_behavior_index("necrosis"))
        {
            compiled.target.behavior = resident_behavior::death_rate;
            const auto& models = standard_models();
            const auto code = behavior == dictionary.find_behavior_index("apoptosis") ? models.apoptosis.code : models.necrosis.code;
            compiled.target.index = definition.phenotype.death.find_death_model_index(code);
        }
        else if (behavior == dictionary.find_behavior_index("cycle entry"))
        {
            compiled.target.behavior = resident_behavior::cycle_entry;
            compiled.rate_column = rate_width++;
        }
        else if (rule.behavior.starts_with("attack ") || rule.behavior.starts_with("transform to ") ||
                 rule.behavior.starts_with("transition to "))
        {
            const bool attack = rule.behavior.starts_with("attack ");
            const auto match = std::find_if(definitions.ordered.begin(), definitions.ordered.end(), [&](const auto& target) {
                return behavior == dictionary.find_behavior_index((attack ? "attack " : "transform to ") + target->name);
            });
            if (match == definitions.ordered.end())
                throw std::invalid_argument("Unsupported resident CUDA rule behavior " + rule.behavior);
            compiled.target.behavior = attack ? resident_behavior::attack : resident_behavior::transformation;
            compiled.target.index = static_cast<unsigned int>(match - definitions.ordered.begin());
            compiled.rate_column = rate_width++;
            initial.attacks_enabled |= attack;
            program.changes_attack_rates |= attack;
            initial.interactions_enabled |= attack;
            initial.transformations_enabled |= !attack;
        }
        else
        {
            const auto& names = field.density_names;
            const auto target = std::find_if(names.begin(), names.end(), [&](const std::string& name) {
                return behavior == dictionary.find_behavior_index(name + " secretion");
            });
            if (target == names.end())
                throw std::invalid_argument("Unsupported resident CUDA rule behavior " + rule.behavior);
            compiled.target.behavior = resident_behavior::secretion;
            compiled.target.index = std::distance(names.begin(), target);
        }
        if (compiled.target.behavior == resident_behavior::cycle_entry ||
            compiled.target.behavior == resident_behavior::attack ||
            compiled.target.behavior == resident_behavior::transformation)
            rates.bindings.push_back({compiled.target.key(), compiled.rate_column});
        compiled.rule = pack_rule(field, dictionary, definitions, rule, program);
        program.rules.push_back(compiled);
    }
    std::stable_sort(rates.bindings.begin() + first_binding, rates.bindings.end(),
        [](const auto& left, const auto& right) { return left.key < right.key; });
    type.last_rule = program.rules.size();
    type.observes_contacts = std::any_of(program.signals.begin() + first_signal, program.signals.end(),
        [](const gpu_rule_signal& signal) { return signal.source == gpu_rule_input::contact; });
    program.rate_width = std::max(program.rate_width, rate_width);
}

static void pack_custom_cell_data(const Custom_Cell_Data& custom, std::vector<BioFVM::real>& values,
                                  std::vector<unsigned char>& conserved)
{
    for (int i = 0; i < custom.scalar_count(); ++i)
    {
        values.push_back(custom[i]);
        conserved.push_back(custom.scalar_metadata(i).conserved_quantity);
    }
    for (int i = 0; i < custom.vector_count(); ++i)
    {
        const auto& vector = custom.vector_value(i);
        values.insert(values.end(), vector.begin(), vector.end());
        conserved.insert(conserved.end(), vector.size(), custom.vector_metadata(i).conserved_quantity);
    }
}

Resident_Model_Packing pack_resident_model(Microenvironment& microenvironment,
    const Cell_Definitions& definitions, const Signal_Behavior& signals,
    unsigned int substrates, resident_population& initial)
{
	const auto types = definitions.ordered.size();
	Resident_Model_Packing packed;
	auto& seed_defaults = packed.seed_defaults;
	seed_defaults.reserve(types);
	for (const auto& definition : definitions.ordered)
	{
		auto& phenotype = definition->phenotype;
		const auto& behavior = definition->behavior;
		const auto& mechanics = phenotype.mechanics;
		const auto& motility = phenotype.motility;
		const auto& secretion = phenotype.secretion;
		auto& death = phenotype.death;
		const auto mode = behavior.motility_bias;
		const auto cycle_code = phenotype.cycle.model().code;
		if (cycle_code != standard_models().live.code && cycle_code != standard_models().Ki67_advanced.code)
			throw std::invalid_argument("Unsupported resident CUDA cycle " + phenotype.cycle.model().name +
			                            " for cell definition " + definition->name);
		if (phenotype.death.dead ||
		    death.rates.size() != resident_death_models || death.find_death_model_index(standard_models().apoptosis.code) < 0 ||
		    death.find_death_model_index(standard_models().necrosis.code) < 0)
			throw std::invalid_argument("Unsupported resident CUDA cell definition " + definition->name);
		std::vector<unsigned char> conserved;
		pack_custom_cell_data(definition->custom_data, initial.custom_defaults, conserved);
		if (initial.types.empty())
			initial.conserved_custom = conserved;
		else if (conserved != initial.conserved_custom)
			throw std::invalid_argument("Resident CUDA custom cells require a common data layout");
		if (mechanics.cell_adhesion_affinities.size() != types ||
		    secretion.secretion_rates.size() != substrates || secretion.uptake_rates.size() != substrates ||
		    secretion.saturation_densities.size() != substrates ||
		    secretion.net_export_rates.size() != substrates || motility.chemotactic_sensitivities.size() > substrates ||
		    (mode == gpu_motility_bias::single &&
		     (motility.chemotaxis_index < 0 || static_cast<unsigned int>(motility.chemotaxis_index) >= substrates)))
			throw std::invalid_argument("Invalid resident CUDA per-type parameters for " + definition->name);
		resident_type type{};
		type.id = definition->type;
		const auto& interactions = phenotype.cell_interactions;
		if (interactions.live_phagocytosis_rates.size() != types || interactions.fusion_rates.size() != types ||
		    interactions.attack_rates.size() != types || interactions.immunogenicities.size() != types)
			throw std::invalid_argument("Invalid resident CUDA interaction rates for " + definition->name);
		type.dead_phagocytosis[death.find_death_model_index(standard_models().apoptosis.code)] = interactions.apoptotic_phagocytosis_rate;
		type.dead_phagocytosis[death.find_death_model_index(standard_models().necrosis.code)] = interactions.necrotic_phagocytosis_rate;
		type.attachment_limit = mechanics.maximum_number_of_attachments;
		type.attach_rate = mechanics.attachment_rate;
		type.detach_rate = mechanics.detachment_rate;
		type.elasticity = mechanics.attachment_elastic_constant;
		type.attack_damage = interactions.attack_damage_rate;
		type.attack_duration = interactions.attack_duration;
		if (initial.springs_enabled)
			initial.spring_degree = std::max(initial.spring_degree, type.attachment_limit);
		initial.interactions_enabled |= interactions.apoptotic_phagocytosis_rate != 0.0 ||
		    interactions.necrotic_phagocytosis_rate != 0.0;
		for (std::size_t target = 0; target < types; ++target)
		{
			const auto phagocytosis = interactions.live_phagocytosis_rates[target];
			const auto fusion = interactions.fusion_rates[target];
			const auto attack = interactions.attack_rates[target];
			initial.interaction_rates.push_back({real(phagocytosis), real(attack), real(fusion), real(interactions.immunogenicities[target])});
			initial.attacks_enabled |= attack != 0.0;
			initial.interactions_enabled |= phagocytosis != 0.0 || fusion != 0.0 || attack != 0.0;
		}
		type.motility.mode = mode;
		type.motility.substrate = motility.chemotaxis_index;
		type.motility.direction = motility.chemotaxis_direction;
		type.motility.bias = motility.migration_bias;
		type.motility.speed = motility.migration_speed;
		std::copy(motility.migration_bias_direction.begin(), motility.migration_bias_direction.end(),
		          type.motility.bias_direction);
		if (microenvironment.options.simulate_2D)
			type.motility.bias_direction[2] = 0;
		const auto& volume = phenotype.volume;
		type.transform_target_fluid = volume.target_fluid_fraction;
		type.transform_target_nuclear = volume.target_solid_nuclear;
		type.transform_target_ratio = volume.target_cytoplasmic_to_nuclear_ratio;
		type.damage = phenotype.cell_integrity.damage;
		type.damage_rate = phenotype.cell_integrity.damage_rate;
		type.repair_rate = phenotype.cell_integrity.damage_repair_rate;
		type.default_elapsed = phenotype.cycle.data.elapsed_time_in_phase;
		std::copy_n(secretion.secretion_rates.begin(), substrates, type.secretion);
		std::copy(death.rates.begin(), death.rates.end(), type.death_rates);
		const auto& transformations = phenotype.cell_transformations.transformation_rates;
		if (transformations.size() != types)
			throw std::invalid_argument("Invalid resident CUDA transformation rates for " + definition->name);
		initial.transformations.insert(initial.transformations.end(), transformations.begin(), transformations.end());
		initial.transformations_enabled |= std::any_of(transformations.begin(), transformations.end(),
		    [](double rate) { return rate != 0.0; });
		type.asymmetric = behavior.asymmetric_division;
		auto probabilities = phenotype.cycle.asymmetric_division.asymmetric_division_probabilities;
		if (type.asymmetric)
		{
			const auto definition_index = find_cell_definition_index(definitions, definition->type);
			if (definition_index < 0 || probabilities.size() != types)
				throw std::invalid_argument("Invalid resident CUDA asymmetric division probabilities for " + definition->name);
			const auto total = phenotype.cycle.asymmetric_division.probabilities_total();
			if (total > 1.0)
				probabilities[definition_index] += 1.0 - total;
			if (std::any_of(probabilities.begin(), probabilities.end(),
			        [](double probability) { return probability < 0.0; }))
				throw std::invalid_argument("Invalid resident CUDA asymmetric division probabilities");
			initial.asymmetric_enabled = true;
		}
		else
			probabilities.assign(types, 0.0);
		initial.asymmetric_probabilities.insert(initial.asymmetric_probabilities.end(),
		                                        probabilities.begin(), probabilities.end());
		type.motility.draw = {real(motility.persistence_time), 0,
		                      microenvironment.options.simulate_2D || motility.restrict_to_2D};
		type.motility.weight_offset = initial.chemotaxis.size();
		type.motility.weight_count = motility.chemotactic_sensitivities.size();
		initial.chemotaxis.insert(initial.chemotaxis.end(), motility.chemotactic_sensitivities.begin(),
		                          motility.chemotactic_sensitivities.end());
		type.polarity = phenotype.geometry.polarity;
		type.motile = motility.is_motile;
		type.wall = behavior.virtual_wall;
		type.adhesion = mechanics.cell_cell_adhesion_strength;
		type.repulsion = mechanics.cell_cell_repulsion_strength;
		type.relative_reach = mechanics.relative_maximum_adhesion_distance;
		initial.affinities.insert(initial.affinities.end(), mechanics.cell_adhesion_affinities.begin(),
		                          mechanics.cell_adhesion_affinities.end());
		for (unsigned int s = 0; s < substrates; ++s)
			initial.substrates.push_back({real(secretion.uptake_rates[s]), real(secretion.saturation_densities[s]),
			                              real(secretion.net_export_rates[s])});
		type.live_phase = pack_resident_cycle(initial, phenotype.cycle.model(), phenotype.cycle.data);
		for (unsigned int d = 0; d < resident_death_models; ++d)
		{
			const auto& parameters = death.parameters(d);
			const auto& model = death.model(d);
			const auto first_link = initial.links.size();
			const auto phase = pack_resident_cycle(initial, model, model.data) + model.data.current_phase_index;
			for (auto i = first_link; i < initial.links.size(); ++i)
				initial.death_requires_rupture[d] |= initial.links[i].waits_for_rupture;
			type.deaths[d] = {phase, real(parameters.relative_rupture_volume), real(parameters.unlysed_fluid_change_rate),
			    real(parameters.lysed_fluid_change_rate), real(parameters.nuclear_biomass_change_rate),
			    real(parameters.cytoplasmic_biomass_change_rate), real(parameters.calcification_rate)};
		}
		pack_resident_rules(microenvironment, signals, definitions, initial, *definition, type);
		initial.types.push_back(type);
		seed_defaults.push_back(phenotype);
		seed_defaults.back().geometry.update(seed_defaults.back().volume);
	}

	auto& program = initial.rule_program;
	program.rates.offsets.push_back(program.rates.bindings.size());
	if (program.contacts.width && program.contacts.by_type.empty())
		program.contacts.by_type.resize(types, no_rule_column);
	packed.store_custom = std::any_of(initial.conserved_custom.begin(), initial.conserved_custom.end(),
	    [](unsigned char conserved) { return conserved != 0; });
	return packed;

}

} // namespace PhysiCell
