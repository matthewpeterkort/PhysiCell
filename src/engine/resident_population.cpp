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

#include "resident_population.h"
#include "cell_model/PhysiCell_constants.h"
#include "microenvironment/BioFVM_vector.h"
#include "cell_model/PhysiCell_cell.h"
#include "cell_model/PhysiCell_signal_behavior.h"
#include "run.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include "output/snapshot.h"
#include "config/initial_tissue.h"
#include <numeric>
#include <unordered_map>
#include <cstdlib>

using namespace BioFVM;

namespace PhysiCell{

void Resident_Population::advance(double t)
{
	const auto cycle_elapsed = t - last_cell_cycle_time;
	const auto mechanics_elapsed = t - last_mechanics_time;
	const auto cycle_step = !initialized ? steps.phenotype :
	    cycle_elapsed > steps.phenotype - 0.5 * steps.diffusion ? cycle_elapsed : 0.0;
	const auto mechanics_step = !initialized ? steps.mechanics :
	    mechanics_elapsed > steps.mechanics - 0.5 * steps.diffusion ? mechanics_elapsed : 0.0;
	gpu_resident_cells_step(resident_cells.get(), steps.diffusion, cycle_step, mechanics_step);
	if (cycle_step > 0.0)
		last_cell_cycle_time = t;
	if (mechanics_step > 0.0)
		last_mechanics_time = t;
	initialized = true;
}

std::size_t Resident_Population::cell_count() const
{
	return gpu_resident_cells_count(resident_cells.get());
}

static gpu_motion_grid pack_motion_grid(const Cartesian_Mesh& mesh)
{
	gpu_motion_grid grid{};
	for (int axis = 0; axis < 3; ++axis)
	{
		grid.minimum[axis] = mesh.bounding_box[axis];
		grid.maximum[axis] = mesh.bounding_box[axis + 3];
	}
	grid.spacing[0] = mesh.dx;
	grid.spacing[1] = mesh.dy;
	grid.spacing[2] = mesh.dz;
	grid.extent[0] = static_cast<unsigned int>(mesh.x_coordinates.size());
	grid.extent[1] = static_cast<unsigned int>(mesh.y_coordinates.size());
	grid.extent[2] = static_cast<unsigned int>(mesh.z_coordinates.size());
	return grid;
}

static gpu_motion_grid pack_mechanics_grid(const std::vector<double>& bounds)
{
	gpu_motion_grid grid{};
	for (int axis = 0; axis < 3; ++axis)
	{
		grid.minimum[axis] = bounds[axis];
		grid.maximum[axis] = bounds[axis + 3];
		grid.spacing[axis] = 30.0;
		grid.extent[axis] = static_cast<unsigned int>(std::ceil(
		    1e-16 + (grid.maximum[axis] - grid.minimum[axis]) / grid.spacing[axis]));
	}
	return grid;
}

static gpu_pair_membership pack_mechanics_membership(
    std::size_t voxels, const std::vector<gpu_cell_location>& locations)
{
	gpu_pair_membership membership;
	membership.offsets.resize(voxels + 1);
	membership.cells.resize(locations.size());
	for (const auto& location : locations)
		++membership.offsets[location.mechanics_voxel + 1];
	std::partial_sum(membership.offsets.begin(), membership.offsets.end(), membership.offsets.begin());
	auto next = membership.offsets;
	for (unsigned int slot = 0; slot < locations.size(); ++slot)
		membership.cells[next[locations[slot].mechanics_voxel]++] = slot;
	return membership;
}

static bool pack_density_rule(Microenvironment& microenvironment, const Signal_Behavior& dictionary, const Hypothesis_Rule& rule, std::vector<gpu_rule_signal>& signals,
                              gpu_rule& result)
{
	const auto first = static_cast<unsigned int>(signals.size());
	std::size_t up = 0, down = 0;
	for (std::size_t i = 0; i < rule.signals.size(); ++i)
	{
		const auto substrate = microenvironment.find_density_index(rule.signals[i]);
		const auto signal = dictionary.find_signal_index(rule.signals[i]);
		if (substrate < 0 || signal < 0)
			return false;
		const bool increases = rule.responses[i];
		const auto order = increases ? up++ : down++;
		const auto& halves = increases ? rule.up_half_maxes : rule.down_half_maxes;
		const auto& powers = increases ? rule.up_hill_powers : rule.down_hill_powers;
		signals.push_back({dictionary.signal_scale(signal), halves[order], powers[order],
		    static_cast<unsigned int>(substrate), increases, rule.applies_to_dead_cells[i]});
	}
	result = {rule.base_value, rule.min_value, rule.max_value, first, static_cast<unsigned int>(signals.size())};
	return true;
}

static gpu_phenotype_input pack_phenotype_input(const Phenotype& phenotype)
{
	const auto& volume = phenotype.volume;
	const auto& rates = volume.rates();
	const auto& integrity = phenotype.cell_integrity;
	return {volume.total, volume.nuclear, volume.fluid, volume.nuclear_solid,
	        volume.cytoplasmic_solid, volume.calcified_fraction, volume.target_fluid_fraction,
	        volume.target_solid_nuclear, volume.target_cytoplasmic_to_nuclear_ratio,
	        rates.fluid_change_rate, rates.nuclear_biomass_change_rate, rates.cytoplasmic_biomass_change_rate,
	        rates.calcification_rate, integrity.damage, integrity.damage_rate, integrity.damage_repair_rate};
}

static unsigned int pack_resident_cycle(resident_population& initial, const Cycle_Model& model, Cycle_Data data)
{
	const auto first_phase = static_cast<unsigned int>(initial.phases.size());
	for (std::size_t index = 0; index < model.phases.size(); ++index)
	{
		const auto& phase = model.phases[index];
		const auto first = static_cast<unsigned int>(initial.links.size());
		for (const auto& link : model.phase_links[index])
			initial.links.push_back({data.transition_rate(index, link.end_phase_index), link.end_phase_index,
			                         link.fixed_duration, link.arrest_until_rupture});
		initial.phases.push_back({{data.elapsed_time_in_phase, first, static_cast<unsigned int>(initial.links.size()),
		                          phase.division_at_phase_exit, phase.removal_at_phase_exit}, phase.entry});
	}
	return first_phase;
}

static void pack_resident_rules(Microenvironment& microenvironment, const Signal_Behavior& dictionary, resident_population& initial, Cell_Definition& definition, resident_type& type,
                                bool rules_enabled)
{
	type.first_rule = initial.rules.size();
	if (rules_enabled)
		for (const auto& rule : definition.ruleset.rules)
		{
			resident_rule compiled{};
			if (rule->behavior == "migration speed")
				compiled.target = resident_behavior::migration_speed;
			else if (rule->behavior == "apoptosis" || rule->behavior == "necrosis")
			{
				compiled.target = resident_behavior::death_rate;
				compiled.index = definition.phenotype.death.find_death_model_index(
				    rule->behavior == "apoptosis" ? standard_models().apoptosis.code : standard_models().necrosis.code);
			}
			else
			{
				const auto& names = microenvironment.density_names;
				const auto target = std::find_if(names.begin(), names.end(), [&](const std::string& name) {
					return rule->behavior == name + " secretion";
				});
				if (target == names.end())
					throw std::invalid_argument("Unsupported resident CUDA rule behavior " + rule->behavior);
				compiled.target = resident_behavior::secretion;
				compiled.index = std::distance(names.begin(), target);
			}
			if (!pack_density_rule(microenvironment, dictionary, *rule, initial.signals, compiled.rule))
				throw std::invalid_argument("Unsupported resident CUDA signal in rule " + rule->behavior);
			initial.rules.push_back(compiled);
		}
	type.last_rule = initial.rules.size();
}

static std::vector<double> pack_resident_custom(const Custom_Cell_Data& custom,
                                                std::vector<unsigned char>* conserved = nullptr)
{
	std::vector<double> result;
	for (int i = 0; i < custom.scalar_count(); ++i)
	{
		result.push_back(custom[i]);
		if (conserved)
			conserved->push_back(custom.scalar_metadata(i).conserved_quantity);
	}
	for (int i = 0; i < custom.vector_count(); ++i)
	{
		const auto& values = custom.vector_value(i);
		result.insert(result.end(), values.begin(), values.end());
		if (conserved)
			conserved->insert(conserved->end(), values.size(), custom.vector_metadata(i).conserved_quantity);
	}
	return result;
}

static resident_cell pack_initial_cell(Phenotype& phenotype, unsigned int id, unsigned int type,
    const resident_type& resident_defaults, bool movable, bool active, bool outside)
{
	resident_cell row{};
	row.phenotype = pack_phenotype_input(phenotype);
	row.id = id;
	row.type = type;
	row.geometry_type = type;
	row.phase = resident_defaults.live_phase + phenotype.cycle.data.current_phase_index;
	row.death = -1;
	row.removal = gpu_no_contact;
	row.radius = phenotype.geometry.radius;
	row.rupture_volume = phenotype.volume.rupture_volume;
	row.elapsed = phenotype.cycle.data.elapsed_time_in_phase;
	row.speed = phenotype.motility.migration_speed;
	row.nuclei = 1;
	row.cytoplasmic_target = phenotype.volume.target_solid_cytoplasmic;
	row.active = active;
	row.movable = movable;
	row.outside = outside;
	std::copy(phenotype.motility.motility_vector.begin(), phenotype.motility.motility_vector.end(), row.motility);
	std::copy(phenotype.motility.migration_bias_direction.begin(),
	          phenotype.motility.migration_bias_direction.end(), row.bias_direction);
	std::copy(phenotype.secretion.secretion_rates.begin(), phenotype.secretion.secretion_rates.end(), row.secretion);
	std::copy(phenotype.death.rates.begin(), phenotype.death.rates.end(), row.death_rates);
	return row;
}

struct Prepared_Population
{
    resident_population initial{};
    std::vector<Phenotype> seed_defaults;
    unsigned int capacity = 0;
};

static Prepared_Population prepare_population(Microenvironment& microenvironment,
    const Cell_Definitions& definitions, const Initial_Tissue& tissue, Host_Random& random, const Signal_Behavior& signals,
    const PhysiCell_Settings& settings, const Gpu_Runtime_Options& runtime_options,
    const std::string& initial_path,
    const std::string& resident_snapshot_mesh, double time)
{
	if (microenvironment.options.simulate_2D || !microenvironment.mesh.regular_mesh)
		throw std::invalid_argument("Resident CUDA cells require a regular 3D mesh and standard division");

	const auto& bounds = microenvironment.mesh.bounding_box;

	Prepared_Population prepared;
	auto& [initial, seed_defaults, slot_capacity] = prepared;
	const unsigned int substrates = microenvironment.number_of_densities();
	if (!substrates || substrates > resident_max_substrates)
		throw std::invalid_argument("Unsupported substrate count for resident CUDA cells");
	initial.motion.mechanics_grid = pack_mechanics_grid(bounds);
	initial.motion.diffusion_grid = pack_motion_grid(microenvironment.mesh);
	initial.spacing = {microenvironment.mesh.dx, microenvironment.mesh.dy, microenvironment.mesh.dz};
	initial.voxel_volume = microenvironment.mesh.voxel_volume(0);
	initial.seed = random.seed();
	initial.capture_contacts = settings.enable_full_saves;
	initial.capture_pressure = settings.enable_full_saves;
	initial.capture_bias_direction = settings.enable_full_saves;
	initial.capture_cytoplasmic_target = settings.enable_full_saves;
	initial.capture_cell_metadata = settings.enable_full_saves;
	initial.mechanics_bin_width = runtime_options.mechanics_bin_width;
	initial.report_phase_times = runtime_options.report_phase_times;
	initial.mechanics_work = settings.gpu_mechanics_work;
	if (runtime_options.mechanics_work)
	{
		switch (*runtime_options.mechanics_work)
		{
		case Mechanics_Work_Mode::dense: initial.mechanics_work = "dense"; break;
		case Mechanics_Work_Mode::spatial: initial.mechanics_work = "spatial"; break;
		case Mechanics_Work_Mode::slab: initial.mechanics_work = "slab"; break;
		}
	}
	initial.springs_enabled = !settings.disable_automated_spring_adhesions;
	const auto types = definitions.ordered.size();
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
		if (phenotype.cycle.model().code != standard_models().live.code || phenotype.death.dead ||
		    death.rates.size() != resident_death_models || death.find_death_model_index(standard_models().apoptosis.code) < 0 ||
		    death.find_death_model_index(standard_models().necrosis.code) < 0)
			throw std::invalid_argument("Unsupported resident CUDA cell definition " + definition->name);
		std::vector<unsigned char> conserved;
		const auto defaults = pack_resident_custom(definition->custom_data, &conserved);
		if (initial.types.empty())
			initial.conserved_custom = conserved;
		else if (conserved != initial.conserved_custom)
			throw std::invalid_argument("Resident CUDA custom cells require a common data layout");
		initial.custom_defaults.insert(initial.custom_defaults.end(), defaults.begin(), defaults.end());
		if (mechanics.cell_adhesion_affinities.size() != types ||
		    secretion.secretion_rates.size() != substrates || secretion.uptake_rates.size() != substrates ||
		    secretion.saturation_densities.size() != substrates ||
		    secretion.net_export_rates.size() != substrates || motility.chemotactic_sensitivities.size() > substrates ||
		    (mode == gpu_motility_bias::single &&
		     (motility.chemotaxis_index < 0 || static_cast<unsigned int>(motility.chemotaxis_index) >= substrates)))
			throw std::invalid_argument("Invalid resident CUDA per-type parameters for " + definition->name);
		resident_type type{};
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
			initial.interaction_rates.push_back({phagocytosis, attack, fusion, interactions.immunogenicities[target]});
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
			if (definition->type != static_cast<int>(initial.types.size()) || probabilities.size() != types)
				throw std::invalid_argument("Resident CUDA asymmetric division requires contiguous type IDs");
			for (const auto& entry : definitions.ordered)
				if (entry->type != find_cell_definition_index(definitions, entry->type))
					throw std::invalid_argument("Resident CUDA asymmetric division requires contiguous type IDs");
			const auto total = phenotype.cycle.asymmetric_division.probabilities_total();
			if (total > 1.0)
				probabilities[definition->type] += 1.0 - total;
			if (std::any_of(probabilities.begin(), probabilities.end(),
			        [](double probability) { return probability < 0.0; }))
				throw std::invalid_argument("Invalid resident CUDA asymmetric division probabilities");
			initial.asymmetric_enabled = true;
		}
		else
			probabilities.assign(types, 0.0);
		initial.asymmetric_probabilities.insert(initial.asymmetric_probabilities.end(),
		                                        probabilities.begin(), probabilities.end());
		type.motility.draw = {motility.persistence_time, 0, motility.restrict_to_2D};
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
			initial.substrates.push_back({secretion.uptake_rates[s], secretion.saturation_densities[s],
			                              secretion.net_export_rates[s]});
		type.live_phase = pack_resident_cycle(initial, phenotype.cycle.model(), phenotype.cycle.data);
		for (unsigned int d = 0; d < resident_death_models; ++d)
		{
			const auto& parameters = death.parameters(d);
			const auto& model = death.model(d);
			const auto phase = pack_resident_cycle(initial, model, model.data) + model.data.current_phase_index;
			type.deaths[d] = {phase, parameters.relative_rupture_volume, parameters.unlysed_fluid_change_rate,
			    parameters.lysed_fluid_change_rate, parameters.nuclear_biomass_change_rate,
			    parameters.cytoplasmic_biomass_change_rate, parameters.calcification_rate};
		}
		pack_resident_rules(microenvironment, signals, initial, *definition, type, settings.rules_enabled);
		initial.types.push_back(type);
		seed_defaults.push_back(phenotype);
		seed_defaults.back().geometry.update(seed_defaults.back().volume);
	}

	const auto custom_width = initial.conserved_custom.size();
	bool store_custom = std::any_of(initial.conserved_custom.begin(), initial.conserved_custom.end(),
	    [](unsigned char conserved) { return conserved != 0; });

	const auto per_type = tissue.cells_per_type;
	const auto generated = static_cast<std::size_t>(per_type) * types;
	if (generated > static_cast<std::size_t>(std::numeric_limits<int>::max()))
		throw std::invalid_argument("Initial resident CUDA population exceeds cell ID capacity");

	if (generated && !tissue.positions && tissue.distributions.empty())
	{
		initial.generated_per_type = per_type;
		initial.seed_types.reserve(types);
		for (unsigned int type = 0; type < types; ++type)
			initial.seed_types.push_back(pack_initial_cell(seed_defaults[type], 0, type, initial.types[type],
			    definitions.ordered[type]->is_movable, true, false));
		if (!store_custom)
		{
			initial.custom_defaults.clear();
			initial.conserved_custom.clear();
		}
	}
	else
	{
		Cartesian_Mesh underlying_mesh;
		underlying_mesh.use_implicit_voxels();
		underlying_mesh.resize(bounds[0], bounds[3], bounds[1], bounds[4], bounds[2], bounds[5], 30.0, 30.0, 30.0);
		initial.voxel_reach.resize(underlying_mesh.voxel_count());
		initial.cells.reserve(generated);
		initial.locations.reserve(generated);
		using Behavior_Override = std::pair<int, double>;
		std::unordered_map<std::size_t, std::vector<Behavior_Override>> overrides;
		const auto grow_reach = [&](int voxel, const Phenotype& phenotype) {
			auto& reach = initial.voxel_reach[voxel];
			reach = std::max(reach, phenotype.geometry.radius * phenotype.mechanics.relative_maximum_adhesion_distance);
		};
		load_initial_tissue(tissue, definitions, microenvironment, random, signals, {
		    [&](Cell_Definition& definition, const std::array<double, 3>& position) {
			    const auto id = initial.cells.size();
			    if (id >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
				    throw std::invalid_argument("Initial resident CUDA population exceeds cell ID capacity");
			    const auto type = find_cell_definition_index(definitions, definition.type);
			    auto& phenotype = seed_defaults[type];
			    const auto x = position[0], y = position[1], z = position[2];
			    const auto mechanics = underlying_mesh.nearest_voxel_index(x, y, z);
			    const auto outside = !underlying_mesh.is_position_valid(x, y, z);
			    auto& mesh = microenvironment.mesh;
			    const auto diffusion = mesh.is_position_valid(x, y, z) ? mesh.nearest_voxel_index(x, y, z) : -1;
			    auto row = pack_initial_cell(phenotype, id, type, initial.types[type],
			                                 definition.is_movable && !outside, diffusion >= 0 && !outside,
			                                 outside);
			    // The classic constructor draws a default orientation before applying the chosen definition.
			    random.uniform();
			    random.uniform();
			    const double theta = random.uniform() * 6.28318530717959;
			    const double z_orientation = 2.0 * random.uniform() - 1.0;
			    const double xy = std::sqrt(1.0 - z_orientation * z_orientation);
			    row.orientation[0] = xy * std::cos(theta);
			    row.orientation[1] = xy * std::sin(theta);
			    row.orientation[2] = z_orientation;
			    grow_reach(mechanics, phenotype);
			    initial.cells.push_back(row);
			    initial.locations.push_back({{x, y, z}, mechanics, diffusion});
		    },
		    [&] { return initial.cells.size(); },
		    [&](std::size_t slot) { return definitions.ordered[initial.cells[slot].type]->type; },
		    [&](std::size_t slot, int behavior, double value) { overrides[slot].emplace_back(behavior, value); }});
		if (initial.interactions_enabled || (initial.springs_enabled && initial.spring_degree))
			initial.membership = pack_mechanics_membership(underlying_mesh.voxel_count(), initial.locations);

		Phenotype seed_phenotype;
		Custom_Cell_Data seed_custom;
		const auto apply_overrides = [&](const resident_cell& cell, const gpu_cell_location& location,
		    const std::vector<Behavior_Override>& changes) {
			seed_phenotype = seed_defaults[cell.type];
			seed_custom = definitions.ordered[cell.type]->custom_data;
			bool movable = definitions.ordered[cell.type]->is_movable && !cell.outside;
			for (const auto& change : changes)
			{
				if (change.first == initial_volume)
				{
					auto& volume = seed_phenotype.volume;
					if (std::abs(volume.total - change.second) > 1e-16)
						volume.multiply_by_ratio(change.second / (volume.total + 1e-16));
					seed_phenotype.geometry.update(volume);
					grow_reach(location.mechanics_voxel, seed_phenotype);
				}
				else
					signals.set_initial_behavior(seed_phenotype, seed_custom, movable, change.first, change.second);
			}
			return movable;
		};
		for (const auto& entry : overrides)
		{
			const auto slot = entry.first;
			const auto movable = apply_overrides(initial.cells[slot], initial.locations[slot], entry.second);
			const auto& defaults = seed_defaults[initial.cells[slot].type];
			if (seed_phenotype.secretion.uptake_rates != defaults.secretion.uptake_rates ||
			    seed_phenotype.secretion.saturation_densities != defaults.secretion.saturation_densities ||
			    seed_phenotype.secretion.net_export_rates != defaults.secretion.net_export_rates ||
			    seed_phenotype.mechanics.cell_adhesion_affinities !=
			        defaults.mechanics.cell_adhesion_affinities ||
			    seed_phenotype.mechanics.maximum_number_of_attachments !=
			        defaults.mechanics.maximum_number_of_attachments)
				throw std::invalid_argument("Unsupported per-cell rate or mechanics override for resident CUDA");
			const auto custom = pack_resident_custom(seed_custom);
			auto& row = initial.cells[slot];
			store_custom |= !std::equal(custom.begin(), custom.end(),
			                            initial.custom_defaults.begin() + row.type * custom_width);
			auto updated = pack_initial_cell(seed_phenotype, row.id, row.type, initial.types[row.type], movable,
			                                row.active, row.outside);
			std::copy_n(row.orientation, 3, updated.orientation);
			row = updated;
		}
		if (store_custom)
		{
			initial.custom_values.reserve(initial.cells.size() * custom_width);
			for (std::size_t slot = 0; slot < initial.cells.size(); ++slot)
			{
				const auto changes = overrides.find(slot);
				if (changes != overrides.end())
				{
					apply_overrides(initial.cells[slot], initial.locations[slot], changes->second);
					const auto custom = pack_resident_custom(seed_custom);
					initial.custom_values.insert(initial.custom_values.end(), custom.begin(), custom.end());
				}
				else
				{
					const auto first = initial.custom_defaults.begin() + initial.cells[slot].type * custom_width;
					initial.custom_values.insert(initial.custom_values.end(), first, first + custom_width);
				}
			}
		}
		else
		{
			initial.custom_defaults.clear();
			initial.conserved_custom.clear();
		}
		if (!initial_path.empty())
		{
			resident_snapshot snapshot;
			snapshot.cells.swap(initial.cells);
			snapshot.locations.swap(initial.locations);
			snapshot.custom_values.swap(initial.custom_values);
			const auto initial_phenotype = [&](std::size_t slot) -> Phenotype* {
				const auto changes = overrides.find(slot);
				if (changes == overrides.end())
					return &seed_defaults[snapshot.cells[slot].type];
				// The exporter uses the original CSV/distribution values for fields shared on the device.
				apply_overrides(snapshot.cells[slot], snapshot.locations[slot], changes->second);
				return &seed_phenotype;
			};
			save_snapshot(initial_path, resident_snapshot_mesh, microenvironment, definitions, time, snapshot,
			              initial.types, initial_phenotype);
			snapshot.cells.swap(initial.cells);
			snapshot.locations.swap(initial.locations);
			snapshot.custom_values.swap(initial.custom_values);
		}
	}
	if (initial.attacks_enabled)
		initial.spring_degree = std::max(initial.spring_degree, 16u);
	if (initial.spring_degree && runtime_options.spring_degree)
	{
		if (*runtime_options.spring_degree < initial.spring_degree)
			throw std::invalid_argument("Invalid PHYSICELL_GPU_SPRING_DEGREE");
		initial.spring_degree = *runtime_options.spring_degree;
	}
	const auto count = initial.generated_per_type ? generated : initial.cells.size();
	const bool division_enabled = resident_division_possible(initial);
	initial.capture_orientation = settings.enable_full_saves;
	std::size_t capacity = std::max<std::size_t>(64, division_enabled ? count + count / 2 : count);
	if (runtime_options.cell_capacity)
		capacity = *runtime_options.cell_capacity;
	if (capacity < count || capacity == 0 || capacity > std::numeric_limits<int>::max())
		throw std::invalid_argument("Resident CUDA cell capacity must cover the initial population");
	slot_capacity = static_cast<unsigned int>(capacity);
	return prepared;
}

Resident_Population::Resident_Population(
    Microenvironment& field, const Cell_Definitions& definitions, const Initial_Tissue& tissue, Host_Random& random, const Signal_Behavior& signals,
    const PhysiCell_Settings& settings, const Gpu_Runtime_Options& runtime_options,
    const std::string& initial_path, double time)
    : resident_snapshot_mesh(initial_path.empty() ? "" : initial_path + "_mesh0.mat"),
      microenvironment(field), definitions(definitions), steps(settings.time_steps)
{
	const auto started = std::chrono::steady_clock::now();
	if (!gpu_backend_is_cuda())
		throw std::invalid_argument("Resident CUDA cells require the native CUDA build");
	auto [initial, seed_defaults, capacity] =
	    prepare_population(field, definitions, tissue, random, signals, settings, runtime_options,
	                       initial_path, resident_snapshot_mesh, time);
	const auto prepared = std::chrono::steady_clock::now();
	auto* device_field = microenvironment.initialize_resident_cell_field(steps.diffusion);
	const auto field_ready = std::chrono::steady_clock::now();
	resident_cells.reset(gpu_resident_cells_start(device_field, initial, capacity));
	if (runtime_options.report_phase_times)
	{
		const auto cells_ready = std::chrono::steady_clock::now();
		std::clog << "Phase wall time host_model "
		          << std::chrono::duration<double>(prepared - started).count() << " s\n"
		          << "Phase wall time cuda_field "
		          << std::chrono::duration<double>(field_ready - prepared).count() << " s\n"
		          << "Phase wall time cuda_cells "
		          << std::chrono::duration<double>(cells_ready - field_ready).count() << " s\n";
	}
	if (initial.generated_per_type && !initial_path.empty())
	{
		resident_snapshot snapshot;
		gpu_resident_cells_snapshot(resident_cells.get(), snapshot);
		const auto phenotype = [&](std::size_t slot) { return &seed_defaults[snapshot.cells[slot].type]; };
		save_snapshot(initial_path, resident_snapshot_mesh, microenvironment, definitions, time, snapshot, initial.types, phenotype);
	}
	if (initial.capture_contacts)
		resident_snapshot_types = std::move(initial.types);
}

void Resident_Population::write_snapshot(const std::string& path, double time) const
{
	resident_snapshot snapshot;
	gpu_resident_cells_snapshot(resident_cells.get(), snapshot);
	save_snapshot(path, resident_snapshot_mesh, microenvironment, definitions, time, snapshot, resident_snapshot_types);
}

}
