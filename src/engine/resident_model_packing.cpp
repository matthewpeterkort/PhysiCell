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

#include "field/microenvironment.h"
#include "simulation/population_setup.h"
#include "resident_model_packing.h"
#include "initial_rates.h"
#include "cell_model/cell_definitions.h"
#include "cell_model/signal_behavior.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

using namespace BioFVM;

namespace PhysiCell
{

static gpu_rule pack_rule(const Hypothesis_Rule& rule, std::size_t type_count, resident_rule_program& program,
                          const metabolic_program& metabolism)
{
    const auto first = static_cast<unsigned int>(program.signals.size());
    auto& contacts = program.contacts;
    const auto bind_contact = [&](unsigned int& column) {
        if (column == no_rule_column)
            column = contacts.width++;
        return column;
    };
    for (const auto& input : rule.signals)
    {
        gpu_rule_signal packed{real(1), real(input.half_max), real(input.hill_power),
                               0, input.increases, input.applies_to_dead};
        switch (input.source.kind)
        {
        case Signal_Kind::substrate: packed.index = input.source.target; break;
        case Signal_Kind::pressure: packed.source = gpu_rule_input::pressure; break;
        case Signal_Kind::internalized: packed.source = gpu_rule_input::internalized; packed.index = input.source.target; break;
        case Signal_Kind::metabolic_uptake:
        case Signal_Kind::metabolic_consumption:
        case Signal_Kind::metabolic_release:
        {
            const auto direction = input.source.kind == Signal_Kind::metabolic_uptake
                ? metabolic_direction::uptake : input.source.kind == Signal_Kind::metabolic_consumption
                ? metabolic_direction::consumption : metabolic_direction::release;
            packed.source = gpu_rule_input::metabolic_flux;
            packed.index = metabolism.column_index(direction, input.source.target);
            break;
        }
        case Signal_Kind::intracellular_concentration:
            packed.source = gpu_rule_input::intracellular;
            packed.index = input.source.target;
            break;
        case Signal_Kind::extracellular_ph: packed.source = gpu_rule_input::extracellular_ph; break;
        case Signal_Kind::biomass_production: packed.source = gpu_rule_input::biomass_flux; break;
        case Signal_Kind::hypoxia_memory: packed.source = gpu_rule_input::hypoxia_memory; break;
        case Signal_Kind::atp_oxidative:
        case Signal_Kind::atp_glycolytic:
        case Signal_Kind::atp_total:
            packed.source = gpu_rule_input::atp_flux;
            packed.index = input.source.kind == Signal_Kind::atp_oxidative ? 0u :
                input.source.kind == Signal_Kind::atp_glycolytic ? 1u : 2u;
            break;
        case Signal_Kind::gradient: packed.source = gpu_rule_input::gradient; packed.index = input.source.target; break;
        case Signal_Kind::volume: packed.source = gpu_rule_input::volume; break;
        case Signal_Kind::custom_scalar: packed.source = gpu_rule_input::custom_scalar; packed.index = input.source.target; break;
        case Signal_Kind::time: packed.source = gpu_rule_input::time; break;
        case Signal_Kind::attacking: packed.source = gpu_rule_input::attacking; break;
        case Signal_Kind::damage_delivered: packed.source = gpu_rule_input::damage_delivered; break;
        case Signal_Kind::total_attack_time: packed.source = gpu_rule_input::total_attack_time; break;
        case Signal_Kind::apoptotic: packed.source = gpu_rule_input::apoptotic; break;
        case Signal_Kind::necrotic: packed.source = gpu_rule_input::necrotic; break;
        case Signal_Kind::constant_zero: packed.source = gpu_rule_input::constant_zero; break;
        case Signal_Kind::damage: packed.source = gpu_rule_input::damage; break;
        case Signal_Kind::dead: packed.source = gpu_rule_input::dead; break;
        case Signal_Kind::contact_live:
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.live);
            break;
        case Signal_Kind::contact_dead:
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.dead);
            break;
        case Signal_Kind::contact_apoptotic:
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.apoptotic);
            break;
        case Signal_Kind::contact_necrotic:
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.necrotic);
            break;
        case Signal_Kind::contact_type:
            if (contacts.by_type.empty())
                contacts.by_type.resize(type_count, no_rule_column);
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.by_type[input.source.target]);
            break;
        case Signal_Kind::unsupported:
            throw std::logic_error("Rule signal was not resolved");
        }
        program.signals.push_back(packed);
    }
    return {real(rule.base_value), real(rule.min_value), real(rule.max_value), first,
            static_cast<unsigned int>(program.signals.size())};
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

static gpu_motility_bias pack_motility_bias(Motility_Bias bias)
{
    switch (bias)
    {
    case Motility_Bias::none: return gpu_motility_bias::none;
    case Motility_Bias::single: return gpu_motility_bias::single;
    case Motility_Bias::weighted: return gpu_motility_bias::weighted;
    case Motility_Bias::normalized_weighted: return gpu_motility_bias::normalized_weighted;
    }
    throw std::logic_error("Unknown motility bias");
}

static resident_entry pack_phase_entry(Phase_Entry_Action action)
{
    switch (action)
    {
    case Phase_Entry_Action::none: return resident_entry::none;
    case Phase_Entry_Action::double_volume_targets: return resident_entry::double_volume_targets;
    case Phase_Entry_Action::apoptosis: return resident_entry::apoptosis;
    case Phase_Entry_Action::necrosis: return resident_entry::necrosis;
    case Phase_Entry_Action::lysis: return resident_entry::lysis;
    }
    throw std::logic_error("Unknown phase entry action");
}

static unsigned int pack_resident_cycle(Population_Setup& initial, const Cycle_Model& model, Cycle_Data data)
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
		                          phase.division_at_phase_exit, phase.removal_at_phase_exit}, pack_phase_entry(phase.entry)});
	}
	return first_phase;
}

static void pack_resident_rules(const Signal_Behavior& dictionary,
                                const Cell_Definitions& definitions, Population_Setup& initial,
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
        compiled.rate_column = no_rule_column;
        const auto descriptor = dictionary.describe_behavior(rule.behavior_index);
        switch (descriptor.kind)
        {
        case Behavior_Kind::migration_speed:
            compiled.target.behavior = resident_behavior::migration_speed;
            break;
        case Behavior_Kind::apoptosis:
        case Behavior_Kind::necrosis:
        {
            const auto& models = standard_models();
            const auto code = descriptor.kind == Behavior_Kind::apoptosis ? models.apoptosis.code : models.necrosis.code;
            compiled.target = {resident_behavior::death_rate,
                static_cast<unsigned int>(definition.phenotype.death.find_death_model_index(code))};
            break;
        }
        case Behavior_Kind::cycle_entry:
        case Behavior_Kind::cycle_exit:
            if (!descriptor.target && (type.growth.nutrient.half || type.growth.crowding.half || type.growth.biomass.half))
                throw std::invalid_argument("Growth control already owns cycle entry for " + definition.name);
            if (descriptor.target >= definition.phenotype.cycle.model().phase_links.size() ||
                definition.phenotype.cycle.model().phase_links[descriptor.target].empty())
                throw std::invalid_argument("Rule targets an unavailable cycle phase in " + definition.name);
            compiled.target = {resident_behavior::cycle_entry, descriptor.target};
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::transformation:
            compiled.target = {resident_behavior::transformation, descriptor.target};
            compiled.rate_column = rate_width++;
            initial.transformations_enabled = true;
            break;
        case Behavior_Kind::secretion:
            compiled.target = {resident_behavior::secretion, descriptor.target};
            break;
        case Behavior_Kind::uptake:
        case Behavior_Kind::secretion_target:
        case Behavior_Kind::export_rate:
            compiled.target = {descriptor.kind == Behavior_Kind::uptake ? resident_behavior::uptake :
                descriptor.kind == Behavior_Kind::secretion_target ? resident_behavior::secretion_target :
                resident_behavior::export_rate, descriptor.target};
            compiled.rate_column = rate_width++;
            program.changes_exchange_parameters = true;
            break;
        case Behavior_Kind::custom_scalar:
            compiled.target = {resident_behavior::custom_scalar, descriptor.target};
            break;
        case Behavior_Kind::movable:
            compiled.target.behavior = resident_behavior::movable;
            break;
        case Behavior_Kind::damage_rate:
            compiled.target.behavior = resident_behavior::damage_rate;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::damage_repair_rate:
            compiled.target.behavior = resident_behavior::damage_repair_rate;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::migration_bias:
            compiled.target.behavior = resident_behavior::migration_bias;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::persistence_time:
            compiled.target.behavior = resident_behavior::persistence_time;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::chemotaxis:
            compiled.target = {resident_behavior::chemotaxis, descriptor.target};
            compiled.rate_column = rate_width++;
            program.changes_chemotaxis = true;
            break;
        case Behavior_Kind::live_phagocytosis:
        case Behavior_Kind::fusion:
            compiled.target = {descriptor.kind == Behavior_Kind::fusion ?
                resident_behavior::fusion : resident_behavior::live_phagocytosis, descriptor.target};
            compiled.rate_column = rate_width++;
            initial.interactions_enabled = true;
            program.changes_consumption = true;
            break;
        case Behavior_Kind::apoptotic_phagocytosis:
        case Behavior_Kind::necrotic_phagocytosis:
            compiled.target = {resident_behavior::dead_phagocytosis,
                descriptor.kind == Behavior_Kind::apoptotic_phagocytosis ? 0u : 1u};
            compiled.rate_column = rate_width++;
            initial.interactions_enabled = true;
            program.changes_consumption = true;
            break;
        case Behavior_Kind::other_dead_phagocytosis:
            // Retain the rule value for output. Standard death models never use this rate.
            compiled.target = {resident_behavior::dead_phagocytosis, 2u};
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::attack:
        case Behavior_Kind::immunogenicity:
        case Behavior_Kind::attack_damage:
        case Behavior_Kind::attack_duration:
            compiled.target = interaction_target(descriptor);
            compiled.rate_column = rate_width++;
            if (descriptor.kind == Behavior_Kind::attack)
                enable_variable_attacks(initial);
            break;
        case Behavior_Kind::attachment_rate:
        case Behavior_Kind::detachment_rate:
        case Behavior_Kind::spring_elasticity:
            compiled.target.behavior = descriptor.kind == Behavior_Kind::attachment_rate ?
                resident_behavior::attachment_rate : descriptor.kind == Behavior_Kind::detachment_rate ?
                resident_behavior::detachment_rate : resident_behavior::spring_elasticity;
            compiled.rate_column = rate_width++;
            program.changes_attachments |= descriptor.kind == Behavior_Kind::attachment_rate;
            break;
        case Behavior_Kind::max_attachments:
        {
            const auto maximum = std::max({rule.base_value, rule.min_value, rule.max_value});
            if (std::min({rule.base_value, rule.min_value, rule.max_value}) < 0 ||
                maximum > std::numeric_limits<int>::max())
                throw std::invalid_argument("Attachment limit rule exceeds the supported range in " + definition.name);
            if (initial.springs_enabled)
                initial.spring_degree = std::max(initial.spring_degree, static_cast<unsigned int>(real(maximum)));
            compiled.target.behavior = resident_behavior::max_attachments;
            compiled.rate_column = rate_width++;
            program.changes_attachments = true;
            break;
        }
        case Behavior_Kind::asymmetric_division:
            if (rule.base_value < 0 || rule.min_value < 0 || rule.max_value < 0)
                throw std::invalid_argument("Asymmetric division rule probabilities must be nonnegative in " +
                                            definition.name);
            compiled.target = {resident_behavior::asymmetric_division, descriptor.target};
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::adhesion:
        case Behavior_Kind::repulsion:
        case Behavior_Kind::adhesion_affinity:
            compiled.target = {descriptor.kind == Behavior_Kind::adhesion ? resident_behavior::adhesion :
                descriptor.kind == Behavior_Kind::repulsion ? resident_behavior::repulsion :
                resident_behavior::adhesion_affinity, descriptor.target};
            compiled.rate_column = rate_width++;
            program.changes_pair_strengths = true;
            break;
        case Behavior_Kind::adhesion_distance:
            compiled.target.behavior = resident_behavior::adhesion_distance;
            compiled.rate_column = rate_width++;
            program.changes_pair_strengths = true;
            program.changes_adhesion_distance = true;
            break;
        case Behavior_Kind::basement_adhesion:
        case Behavior_Kind::basement_repulsion:
            // Stock models expose these settings without installing a membrane callback.
            compiled.target.behavior = descriptor.kind == Behavior_Kind::basement_adhesion ?
                resident_behavior::basement_adhesion : resident_behavior::basement_repulsion;
            compiled.rate_column = rate_width++;
            break;
        default:
            throw std::invalid_argument("Unsupported resident CUDA rule behavior " + rule.behavior);
        }
        if (compiled.rate_column != no_rule_column)
            rates.bindings.push_back({compiled.target.key(), compiled.rate_column});
        compiled.rule = pack_rule(rule, definitions.ordered.size(), program, initial.metabolism);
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
    unsigned int substrates, Population_Setup& initial)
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
		const auto mode = pack_motility_bias(behavior.motility_bias);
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
		type.apoptosis_first = death.find_death_model_index(standard_models().apoptosis.code) == 0;
		const auto& interactions = phenotype.cell_interactions;
		if (interactions.live_phagocytosis_rates.size() != types || interactions.fusion_rates.size() != types ||
		    interactions.attack_rates.size() != types || interactions.immunogenicities.size() != types)
			throw std::invalid_argument("Invalid resident CUDA interaction rates for " + definition->name);
		type.dead_phagocytosis[0] = interactions.apoptotic_phagocytosis_rate;
		type.dead_phagocytosis[1] = interactions.necrotic_phagocytosis_rate;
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
			const auto definition_index = definitions.declared_index(definition->type);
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
        type.hypoxia = phenotype.hypoxia;
        type.growth = phenotype.growth;
        type.share_voxel_response = phenotype.metabolism.share_voxel_response;
        type.support_footprint = phenotype.metabolism.support_footprint;
        initial.metabolism.hybrid_metabolism |= phenotype.metabolism.share_voxel_response;
        type.matrix_guidance = phenotype.matrix_guidance;
        if (type.growth.source == supply_source::uptake)
            type.growth.input = initial.metabolism.column_index(metabolic_direction::uptake, type.growth.input);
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
		pack_resident_rules(signals, definitions, initial, *definition, type);
		initial.types.push_back(type);
		seed_defaults.push_back(phenotype);
		seed_defaults.back().geometry.update(seed_defaults.back().volume);
	}

	auto& program = initial.rule_program;
	program.rates.offsets.push_back(program.rates.bindings.size());
	if (program.contacts.width && program.contacts.by_type.empty())
		program.contacts.by_type.resize(types, no_rule_column);
	packed.store_custom = std::any_of(initial.conserved_custom.begin(), initial.conserved_custom.end(),
	    [](unsigned char conserved) { return conserved != 0; }) ||
	    std::any_of(program.signals.begin(), program.signals.end(),
	        [](const auto& signal) { return signal.source == gpu_rule_input::custom_scalar; }) ||
	    std::any_of(program.rules.begin(), program.rules.end(),
	        [](const auto& rule) { return rule.target.behavior == resident_behavior::custom_scalar; });
	return packed;

}

} // namespace PhysiCell
