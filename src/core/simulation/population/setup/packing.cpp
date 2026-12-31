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

#include "simulation/field/host/microenvironment.h"
#include "simulation/population/setup_data.h"
#include "simulation/population/setup/packing.h"
#include "simulation/cell/rules/setup/pack.h"
#include "simulation/cell/model/cell_definitions.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

using namespace BioFVM;

namespace PhysiCell
{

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
			                         link.fixed_duration, link.arrest_until_rupture, link.erlang_stages});
		initial.phases.push_back({{real(data.elapsed_time_in_phase), first, static_cast<unsigned int>(initial.links.size()),
		                          phase.division_at_phase_exit, phase.removal_at_phase_exit}, pack_phase_entry(phase.entry)});
	}
	return first_phase;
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
		pack_custom_cell_data(definition->custom_data, initial.custom_data.defaults, conserved);
		if (initial.types.empty())
			initial.custom_data.conserved = conserved;
		else if (conserved != initial.custom_data.conserved)
			throw std::invalid_argument("Resident CUDA custom cells require a common data layout");
		if (mechanics.cell_adhesion_affinities.size() != types ||
		    secretion.secretion_rates.size() != substrates || secretion.uptake_rates.size() != substrates ||
		    secretion.saturation_densities.size() != substrates ||
		    secretion.net_export_rates.size() != substrates || motility.chemotactic_sensitivities.size() > substrates ||
		    (mode == gpu_motility_bias::single &&
		     (motility.chemotaxis_index < 0 || static_cast<unsigned int>(motility.chemotaxis_index) >= substrates)) ||
		    (motility.temporal_chemotaxis &&
		     (mode != gpu_motility_bias::none || motility.migration_bias != 0.0 ||
		      microenvironment.options.time_units != "min" ||
		      microenvironment.options.spatial_units != "micron" ||
		      motility.temporal_substrate < 0 ||
		      static_cast<unsigned int>(motility.temporal_substrate) >= substrates ||
		      !std::isfinite(motility.temporal_half_saturation) || !(motility.temporal_half_saturation > 0.0) ||
		      !std::isfinite(motility.temporal_adaptation_time) || !(motility.temporal_adaptation_time > 0.0) ||
		      !std::isfinite(motility.temporal_tumble_response) || motility.temporal_tumble_response < 0.0 ||
		      !std::isfinite(motility.temporal_initial_adaptation) ||
		      motility.temporal_initial_adaptation < 0.0 || motility.temporal_initial_adaptation > 1.0 ||
		      !std::isfinite(motility.temporal_turn_concentration) || motility.temporal_turn_concentration < 0.0 ||
		      !std::isfinite(motility.temporal_twiddle_time) || motility.temporal_twiddle_time < 0.0 ||
		      !std::isfinite(motility.temporal_level_response) || motility.temporal_level_response < 0.0 ||
		      !std::isfinite(motility.temporal_inhibition_response) || motility.temporal_inhibition_response < 0.0 ||
		      (motility.temporal_inhibition_response > 0.0 &&
		       (!std::isfinite(motility.temporal_inhibition_half_saturation) ||
		        !(motility.temporal_inhibition_half_saturation > motility.temporal_half_saturation))) ||
		      !std::isfinite(motility.temporal_rate_response) || motility.temporal_rate_response < 0.0 ||
		      !std::isfinite(motility.temporal_signal_scale) || motility.temporal_signal_scale < 0.0 ||
		      (motility.temporal_rate_response > 0.0 && !(motility.temporal_signal_scale > 0.0)) ||
		      !std::isfinite(motility.persistence_time) || !(motility.persistence_time > 0.0) ||
		      !std::isfinite(motility.persistence_time_spread) || motility.persistence_time_spread < 0.0 ||
		      (motility.persistence_time_spread_per_cell && !(motility.persistence_time_spread > 0.0)) ||
		      !std::isfinite(motility.migration_speed) || motility.migration_speed < 0.0)))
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
		type.motility.substrate = motility.temporal_chemotaxis ? motility.temporal_substrate : motility.chemotaxis_index;
		type.motility.direction = motility.chemotaxis_direction;
		type.motility.bias = motility.migration_bias;
		type.motility.speed = motility.migration_speed;
		type.motility.temporal = motility.temporal_chemotaxis;
		type.motility.half_saturation = real(motility.temporal_half_saturation);
		type.motility.adaptation_time = real(motility.temporal_adaptation_time);
		type.motility.tumble_response = real(motility.temporal_tumble_response);
		type.motility.initial_adaptation = real(motility.temporal_initial_adaptation);
		type.motility.turn_concentration = real(motility.temporal_turn_concentration);
		type.motility.twiddle_time = real(motility.temporal_twiddle_time);
		type.motility.level_response = real(motility.temporal_level_response);
		type.motility.inhibition_response = real(motility.temporal_inhibition_response);
		type.motility.inhibition_half_saturation = real(motility.temporal_inhibition_half_saturation);
		type.motility.rate_response = real(motility.temporal_rate_response);
		type.motility.signal_scale = real(motility.temporal_signal_scale);
		type.motility.rectified_response = motility.temporal_rectified_response;
		type.motility.persistence_time_spread = real(motility.persistence_time_spread);
		type.motility.persistence_per_cell = motility.persistence_time_spread_per_cell;
		type.motility.adaptation = real(motility.temporal_initial_adaptation);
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
			                              real(secretion.net_export_rates[s]), real(secretion.secretion_rates[s])});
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
		pack_resident_rules(signals, types, initial, *definition, type);
		initial.types.push_back(type);
		seed_defaults.push_back(phenotype);
		seed_defaults.back().geometry.update(seed_defaults.back().volume);
	}

	auto& program = initial.rule_program;
	program.rates.offsets.push_back(program.rates.bindings.size());
	if (program.contacts.width && program.contacts.by_type.empty())
		program.contacts.by_type.resize(types, no_rule_column);
	packed.store_custom = std::any_of(initial.custom_data.conserved.begin(), initial.custom_data.conserved.end(),
	    [](unsigned char conserved) { return conserved != 0; }) ||
	    std::any_of(program.signals.begin(), program.signals.end(),
	        [](const auto& signal) { return signal.source == gpu_rule_input::custom_scalar; }) ||
	    std::any_of(program.rules.begin(), program.rules.end(),
	        [](const auto& rule) { return rule.target.behavior == resident_behavior::custom_scalar; });
	return packed;

}

} // namespace PhysiCell
