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

#include "../BioFVM/BioFVM_agent_container.h"
#include "PhysiCell_constants.h"
#include "../BioFVM/BioFVM_vector.h"
#include "PhysiCell_cell.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <iterator> 
#include <unordered_map>
#include <omp.h>
#include <cstdlib>

using namespace BioFVM;

namespace PhysiCell{

Cell_Container::Cell_Container()
{
	boundary_condition_for_pushed_out_agents= PhysiCell_constants::default_boundary_condition_for_pushed_out_agents;
	
	return; 
}	
	
void Cell_Container::initialize(double x_start, double x_end, double y_start, double y_end, double z_start, double z_end , double voxel_size)
{
	initialize(x_start, x_end, y_start, y_end, z_start, z_end , voxel_size, voxel_size, voxel_size);
	
	return; 
}

void Cell_Container::initialize(double x_start, double x_end, double y_start, double y_end, double z_start, double z_end , double dx, double dy, double dz)
{
	boundary_condition_for_pushed_out_agents= PhysiCell_constants::default_boundary_condition_for_pushed_out_agents;

	underlying_mesh.resize(x_start, x_end, y_start, y_end, z_start, z_end , dx, dy, dz);
	agent_grid.resize(underlying_mesh.voxels.size());
	max_cell_interactive_distance_in_voxel.resize(underlying_mesh.voxels.size(), 0.0);
	agents_in_outer_voxels.resize(6);
	
	return; 
}
 
void Cell_Container::update_all_cells(double t)
{
	// update_all_cells(t, dt_settings.cell_cycle_dt_default, dt_settings.mechanics_dt_default);
	
	update_all_cells(t, phenotype_dt, mechanics_dt , diffusion_dt );
	
	return; 
}

void Cell_Container::advance_diffusion_and_cells(double t)
{
	if (resident_cells)
	{
		const auto cycle_elapsed = t - last_cell_cycle_time;
		const auto mechanics_elapsed = t - last_mechanics_time;
		const auto cycle_step = !initialzed ? phenotype_dt :
		    cycle_elapsed > phenotype_dt - 0.5 * diffusion_dt ? cycle_elapsed : 0.0;
		const auto mechanics_step = !initialzed ? mechanics_dt :
		    mechanics_elapsed > mechanics_dt - 0.5 * diffusion_dt ? mechanics_elapsed : 0.0;
		gpu_resident_cells_step(resident_cells.get(), diffusion_dt, cycle_step, mechanics_step, initialzed);
		if (cycle_step > 0.0)
			last_cell_cycle_time = t;
		if (mechanics_step > 0.0)
			last_mechanics_time = t;
		initialzed = true;
		return;
	}
	microenvironment.simulate_diffusion_decay(diffusion_dt);
	update_all_cells(t, phenotype_dt, mechanics_dt, diffusion_dt);
}

std::size_t Cell_Container::simulation_cell_count()
{
	return resident_cells ? gpu_resident_cells_count(resident_cells.get()) : all_cells().size();
}

void Cell_Container::build_mechanics_probe( void )
{
	Mechanics_Probe& m = mechanics_probe;
	const size_t n_vox = agent_grid.size();
	m.start.resize( n_vox + 1 );
	m.cell.clear(); m.x.clear(); m.y.clear(); m.z.clear(); m.r.clear(); m.s.clear(); m.rep.clear();
	for( size_t v=0; v < n_vox; v++ )
	{
		m.start[v] = (int) m.cell.size();
		for( Cell* c : agent_grid[v] )
		{
			const double r = c->phenotype.geometry.radius;
			m.cell.push_back( c );
			m.x.push_back( c->position[0] ); m.y.push_back( c->position[1] ); m.z.push_back( c->position[2] );
			m.r.push_back( r );
			m.s.push_back( c->phenotype.mechanics.relative_maximum_adhesion_distance * r );
			m.rep.push_back( c->phenotype.mechanics.cell_cell_repulsion_strength );
		}
	}
	m.start[n_vox] = (int) m.cell.size();
	m.valid = true;
}

static gpu_motility_bias built_in_motility_bias(const Cell_Functions& callbacks)
{
	const auto bias = callbacks.update_migration_bias;
	if (bias == chemotaxis_function)
		return gpu_motility_bias::single;
	if (bias == advanced_chemotaxis_function)
		return gpu_motility_bias::weighted;
	if (bias == advanced_chemotaxis_function_normalized)
		return gpu_motility_bias::normalized_weighted;
	return gpu_motility_bias::none;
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

static gpu_pair_topology pack_mechanics_topology(const Cartesian_Mesh& mesh)
{
	const auto& neighbors = mesh.moore_connected_voxel_indices;
	gpu_pair_topology topology;
	topology.offsets.reserve(neighbors.size() + 1);
	topology.centers.resize(neighbors.size());
	for (std::size_t voxel = 0; voxel < neighbors.size(); ++voxel)
	{
		std::copy_n(mesh.voxels[voxel].center.begin(), 3, topology.centers[voxel].center);
		topology.offsets.push_back(static_cast<unsigned int>(topology.voxels.size()));
		topology.voxels.push_back(static_cast<unsigned int>(voxel));
		topology.voxels.insert(topology.voxels.end(), neighbors[voxel].begin(), neighbors[voxel].end());
	}
	topology.offsets.push_back(static_cast<unsigned int>(topology.voxels.size()));
	return topology;
}

static gpu_pair_membership pack_mechanics_membership(const std::vector<std::vector<Cell*>>& bins)
{
	gpu_pair_membership membership;
	membership.offsets.reserve(bins.size() + 1);
	for (const auto& bin : bins)
	{
		membership.offsets.push_back(static_cast<unsigned int>(membership.cells.size()));
		for (const auto* cell : bin)
			membership.cells.push_back(static_cast<unsigned int>(cell->index));
	}
	membership.offsets.push_back(static_cast<unsigned int>(membership.cells.size()));
	return membership;
}

static bool phenotype_uses_only_cell_state(const Cell_Functions& functions, const Phenotype& phenotype)
{
	if (functions.update_phenotype ||
	    (functions.volume_update_function && functions.volume_update_function != standard_volume_update_function))
		return false;
	const auto local_cycle = [](const Cycle_Model* model) {
		if (!model || (model->code != live.code && model->code != apoptosis.code && model->code != necrosis.code))
			return false;
		for (const auto& phase : model->phases)
			if (phase.entry_function && phase.entry_function != standard_live_phase_entry_function &&
			    phase.entry_function != standard_apoptosis_entry_function &&
			    phase.entry_function != standard_necrosis_entry_function &&
			    phase.entry_function != standard_lysis_entry_function)
				return false;
		for (const auto& links : model->phase_links)
			for (const auto& link : links)
				if (link.exit_function ||
				    (link.arrest_function && link.arrest_function != standard_necrosis_arrest_function))
					return false;
		return true;
	};
	if (!local_cycle(phenotype.cycle.pCycle_Model))
		return false;
	for (std::size_t model = 0; model < phenotype.death.rates.size(); ++model)
		if (!local_cycle(&phenotype.death.model(static_cast<int>(model))))
			return false;
	return true;
}

static bool pack_density_rule(const Hypothesis_Rule& rule, std::vector<gpu_rule_signal>& signals,
                              gpu_rule& result)
{
	const auto first = static_cast<unsigned int>(signals.size());
	std::size_t up = 0, down = 0;
	for (std::size_t i = 0; i < rule.signals.size(); ++i)
	{
		const auto substrate = microenvironment.find_density_index(rule.signals[i]);
		const auto signal = find_signal_index(rule.signals[i]);
		if (substrate < 0 || signal < 0)
			return false;
		const bool increases = rule.responses[i];
		const auto order = increases ? up++ : down++;
		const auto& halves = increases ? rule.up_half_maxes : rule.down_half_maxes;
		const auto& powers = increases ? rule.up_hill_powers : rule.down_hill_powers;
		signals.push_back({signal_scale(signal), halves[order], powers[order],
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
			                         link.fixed_duration, link.arrest_function != nullptr});
		const auto function = phase.entry_function;
		auto entry = resident_entry::none;
		if (function == standard_live_phase_entry_function)
			entry = resident_entry::live;
		else if (function == standard_apoptosis_entry_function)
			entry = resident_entry::apoptosis;
		else if (function == standard_necrosis_entry_function)
			entry = resident_entry::necrosis;
		else if (function == standard_lysis_entry_function)
			entry = resident_entry::lysis;
		initial.phases.push_back({{data.elapsed_time_in_phase, first, static_cast<unsigned int>(initial.links.size()),
		                          phase.division_at_phase_exit, phase.removal_at_phase_exit}, entry});
	}
	return first_phase;
}

static void pack_resident_rules(resident_population& initial, Cell_Definition& definition, resident_type& type)
{
	type.first_rule = initial.rules.size();
	if (PhysiCell_settings.rules_enabled)
		for (const auto* rule : find_ruleset(&definition)->rules)
		{
			resident_rule compiled{};
			if (rule->behavior == "migration speed")
				compiled.target = resident_behavior::migration_speed;
			else if (rule->behavior == "apoptosis" || rule->behavior == "necrosis")
			{
				compiled.target = resident_behavior::death_rate;
				compiled.index = definition.phenotype.death.find_death_model_index(
				    rule->behavior == "apoptosis" ? apoptosis.code : necrosis.code);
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
			if (!pack_density_rule(*rule, initial.signals, compiled.rule))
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

void Cell_Container::start_resident_cells()
{
	if (!gpu_backend_is_cuda())
		throw std::invalid_argument("Resident CUDA cells require the native CUDA build");
	if (default_microenvironment_options.simulate_2D || !underlying_mesh.regular_mesh ||
	    !microenvironment.mesh.regular_mesh || cell_division_orientation != UniformOnUnitSphere)
		throw std::invalid_argument("Resident CUDA cells require a regular 3D mesh and standard division");

	resident_population initial{};
	const unsigned int substrates = microenvironment.number_of_densities();
	if (!substrates || substrates > resident_max_substrates)
		throw std::invalid_argument("Unsupported substrate count for resident CUDA cells");
	initial.motion.mechanics_grid = pack_motion_grid(underlying_mesh);
	initial.motion.diffusion_grid = pack_motion_grid(microenvironment.mesh);
	initial.spacing = {microenvironment.mesh.dx, microenvironment.mesh.dy, microenvironment.mesh.dz};
	initial.voxel_volume = microenvironment.voxels(0).volume;
	initial.seed = physicell_random_seed;
	initial.capture_contacts = PhysiCell_settings.enable_full_saves;
	initial.springs_enabled = !PhysiCell_settings.disable_automated_spring_adhesions;
	initial.topology = pack_mechanics_topology(underlying_mesh);
	initial.membership = pack_mechanics_membership(agent_grid);
	initial.voxel_reach = max_cell_interactive_distance_in_voxel;
	const auto types = cell_definitions_by_index.size();
	for (auto* definition : cell_definitions_by_index)
	{
		auto& phenotype = definition->phenotype;
		const auto& functions = definition->functions;
		const auto& mechanics = phenotype.mechanics;
		const auto& motility = phenotype.motility;
		const auto& secretion = phenotype.secretion;
		auto& death = phenotype.death;
		const auto mode = built_in_motility_bias(functions);
		if (!phenotype_uses_only_cell_state(functions, phenotype) || phenotype.cycle.model().code != live.code ||
		    death.rates.size() != resident_death_models || death.find_death_model_index(apoptosis.code) < 0 ||
		    death.find_death_model_index(necrosis.code) < 0 ||
		    functions.instantiate_cell || functions.set_orientation ||
		    (functions.cell_division_function && functions.cell_division_function != standard_asymmetric_division_function) ||
		    functions.volume_update_function != standard_volume_update_function ||
		    functions.update_velocity != standard_update_cell_velocity ||
		    (functions.add_cell_basement_membrane_interactions &&
		     functions.add_cell_basement_membrane_interactions != standard_domain_edge_avoidance_interactions) ||
		    (functions.update_migration_bias && mode == gpu_motility_bias::none))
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
		type.dead_phagocytosis[death.find_death_model_index(apoptosis.code)] = interactions.apoptotic_phagocytosis_rate;
		type.dead_phagocytosis[death.find_death_model_index(necrosis.code)] = interactions.necrotic_phagocytosis_rate;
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
		std::copy(motility.migration_bias_direction.begin(), motility.migration_bias_direction.end(), type.motility.bias_direction);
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
		type.asymmetric = functions.cell_division_function != nullptr;
		auto probabilities = phenotype.cycle.asymmetric_division.asymmetric_division_probabilities;
		if (type.asymmetric)
		{
			if (definition->type != static_cast<int>(initial.types.size()) || probabilities.size() != types)
				throw std::invalid_argument("Resident CUDA asymmetric division requires contiguous type IDs");
			for (const auto& entry : cell_definitions_by_index)
				if (entry->type != find_cell_definition_index(entry->type))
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
		initial.asymmetric_probabilities.insert(initial.asymmetric_probabilities.end(), probabilities.begin(), probabilities.end());
		type.motility.draw = {motility.persistence_time, 0, motility.restrict_to_2D};
		type.motility.weight_offset = initial.chemotaxis.size();
		type.motility.weight_count = motility.chemotactic_sensitivities.size();
		initial.chemotaxis.insert(initial.chemotaxis.end(), motility.chemotactic_sensitivities.begin(),
		                          motility.chemotactic_sensitivities.end());
		type.polarity = phenotype.geometry.polarity;
		type.motile = motility.is_motile;
		type.wall = functions.add_cell_basement_membrane_interactions != nullptr;
		type.adhesion = mechanics.cell_cell_adhesion_strength;
		type.repulsion = mechanics.cell_cell_repulsion_strength;
		type.relative_reach = mechanics.relative_maximum_adhesion_distance;
		initial.affinities.insert(initial.affinities.end(), mechanics.cell_adhesion_affinities.begin(),
		                          mechanics.cell_adhesion_affinities.end());
		for (unsigned int s = 0; s < substrates; ++s)
			initial.substrates.push_back({secretion.uptake_rates[s], secretion.saturation_densities[s], secretion.net_export_rates[s]});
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
		pack_resident_rules(initial, *definition, type);
		initial.types.push_back(type);
	}

	const auto custom_width = initial.conserved_custom.size();
	bool store_custom = std::any_of(initial.conserved_custom.begin(), initial.conserved_custom.end(),
	    [](unsigned char conserved) { return conserved != 0; });
	for (const auto& entry : all_cells())
	{
		auto& cell = *entry;
		const auto& phenotype = cell.phenotype;
		const auto type = find_cell_definition_index(cell.type);
		if (type < 0 || cell.definition_ != cell_definitions_by_index[type] || cell.ID < 0 ||
		    phenotype.death.dead || phenotype.secretion.secretion_rates.size() != substrates ||
		    phenotype.cell_interactions.pAttackTarget || !cell.state.attachments().empty() || !cell.state.spring_attachments.empty())
			throw std::invalid_argument("Unsupported initial state for a resident CUDA cell");
		const auto& defaults = cell_definitions_by_index[type]->phenotype;
		if (phenotype.secretion.uptake_rates != defaults.secretion.uptake_rates ||
		    phenotype.secretion.saturation_densities != defaults.secretion.saturation_densities ||
		    phenotype.secretion.net_export_rates != defaults.secretion.net_export_rates ||
		    phenotype.mechanics.cell_adhesion_affinities != defaults.mechanics.cell_adhesion_affinities ||
		    phenotype.mechanics.maximum_number_of_attachments != defaults.mechanics.maximum_number_of_attachments)
			throw std::invalid_argument("Unsupported per-cell rate or mechanics override for resident CUDA");
		const auto custom = pack_resident_custom(cell.custom_data);
		if (custom.size() != custom_width)
			throw std::invalid_argument("Invalid resident CUDA custom state");
		store_custom |= !std::equal(custom.begin(), custom.end(), initial.custom_defaults.begin() + type * custom_width);
		resident_cell row{};
		row.phenotype = pack_phenotype_input(phenotype);
		row.id = cell.ID;
		row.type = type;
		row.geometry_type = type;
		row.phase = initial.types[type].live_phase + phenotype.cycle.data.current_phase_index;
		row.death = -1;
		row.removal = gpu_no_contact;
		row.radius = phenotype.geometry.radius;
		row.rupture_volume = phenotype.volume.rupture_volume;
		row.elapsed = phenotype.cycle.data.elapsed_time_in_phase;
		row.speed = phenotype.motility.migration_speed;
		row.pressure = cell.state.simple_pressure;
		row.nuclei = cell.state.number_of_nuclei;
		row.cytoplasmic_target = phenotype.volume.target_solid_cytoplasmic;
		row.active = cell.is_active;
		row.outside = cell.is_out_of_domain;
		row.movable = cell.is_movable;
		std::copy(cell.state.orientation.begin(), cell.state.orientation.end(), row.orientation);
		std::copy(cell.previous_velocity.begin(), cell.previous_velocity.end(), row.previous_velocity);
		std::copy(phenotype.motility.motility_vector.begin(), phenotype.motility.motility_vector.end(), row.motility);
		std::copy(phenotype.motility.migration_bias_direction.begin(), phenotype.motility.migration_bias_direction.end(), row.bias_direction);
		std::copy(phenotype.secretion.secretion_rates.begin(), phenotype.secretion.secretion_rates.end(), row.secretion);
		std::copy(phenotype.death.rates.begin(), phenotype.death.rates.end(), row.death_rates);
		initial.cells.push_back(row);
		initial.locations.push_back({{cell.position[0], cell.position[1], cell.position[2]},
		    cell.get_current_mechanics_voxel_index(), cell.get_current_voxel_index()});
	}
	if (store_custom)
	{
		initial.custom_values.reserve(initial.cells.size() * custom_width);
		for (const auto& cell : all_cells())
		{
			const auto custom = pack_resident_custom(cell->custom_data);
			initial.custom_values.insert(initial.custom_values.end(), custom.begin(), custom.end());
		}
	}
	else
	{
		initial.custom_defaults.clear();
		initial.conserved_custom.clear();
	}
	if (initial.attacks_enabled)
		initial.spring_degree = std::max(initial.spring_degree, 16u);
	if (initial.spring_degree)
		if (const auto* requested = std::getenv("PHYSICELL_GPU_SPRING_DEGREE"))
		{
			std::size_t parsed = 0;
			const auto degree = std::stoull(requested, &parsed);
			if (requested[parsed] != '\0' || degree < initial.spring_degree || degree > std::numeric_limits<unsigned int>::max())
				throw std::invalid_argument("Invalid PHYSICELL_GPU_SPRING_DEGREE");
			initial.spring_degree = static_cast<unsigned int>(degree);
		}
	const auto count = initial.cells.size();
	std::size_t capacity = std::max<std::size_t>(64, count + count / 2);
	if (const auto* requested = std::getenv("PHYSICELL_GPU_CELL_CAPACITY"))
	{
		std::size_t parsed = 0;
		capacity = std::stoull(requested, &parsed);
		if (requested[parsed] != '\0')
			throw std::invalid_argument("Invalid PHYSICELL_GPU_CELL_CAPACITY");
	}
	if (capacity < count || capacity == 0 || capacity > std::numeric_limits<int>::max())
		throw std::invalid_argument("Resident CUDA cell capacity must cover the initial population");
	auto* field = microenvironment.initialize_resident_cell_field(diffusion_dt);
	resident_cells.reset(gpu_resident_cells_start(field, initial, static_cast<unsigned int>(capacity)));
	if (initial.capture_contacts)
		resident_snapshot_types = std::move(initial.types);
	clear_resident_host_cells();
}

void Cell_Container::prepare_resident_snapshot()
{
	if (!resident_cells)
		return;

	resident_snapshot snapshot;
	gpu_resident_cells_snapshot(resident_cells.get(), snapshot);
	microenvironment.prepare_resident_cell_snapshot();
	clear_resident_host_cells();
	std::unordered_map<unsigned int, Cell*> by_id;
	by_id.reserve(snapshot.cells.size());
	for (std::size_t i = 0; i < snapshot.cells.size(); ++i)
	{
		const auto& row = snapshot.cells[i];
		const auto& location = snapshot.locations[i];
		auto* cell = create_cell(*cell_definitions_by_index[row.type]);
		cell->ID = static_cast<int>(row.id);
		cell->assign_position(location.position[0], location.position[1], location.position[2]);
		cell->is_active = row.active;
		cell->is_movable = row.movable;
		cell->is_out_of_domain = row.outside;
		cell->set_previous_velocity(row.previous_velocity[0], row.previous_velocity[1], row.previous_velocity[2]);
		auto& phenotype = cell->phenotype;
		auto& volume = phenotype.volume;
		const auto& input = row.phenotype;
		volume.total = input.total;
		volume.fluid = input.fluid;
		volume.nuclear = input.nuclear;
		volume.nuclear_solid = input.nuclear_solid;
		volume.nuclear_fluid = input.nuclear - input.nuclear_solid;
		volume.cytoplasmic = input.total - input.nuclear;
		volume.cytoplasmic_solid = input.cytoplasmic_solid;
		volume.cytoplasmic_fluid = input.fluid - volume.nuclear_fluid;
		volume.fluid_fraction = input.fluid / (input.total + 1e-16);
		volume.calcified_fraction = input.calcified;
		volume.target_fluid_fraction = input.target_fluid;
		volume.target_solid_nuclear = input.target_nuclear;
		volume.target_cytoplasmic_to_nuclear_ratio = input.target_ratio;
		volume.target_solid_cytoplasmic = row.cytoplasmic_target;
		volume.rupture_volume = row.rupture_volume;
		cell->set_total_volume(input.total);
		phenotype.geometry.radius = row.radius;
		phenotype.geometry.polarity = resident_snapshot_types[row.geometry_type].polarity;
		phenotype.cell_integrity.damage = input.damage;
		cell->state.simple_pressure = row.pressure;
		cell->state.number_of_nuclei = row.nuclei;
		std::copy_n(row.orientation, 3, cell->state.orientation.begin());
		std::copy_n(row.bias_direction, 3, phenotype.motility.migration_bias_direction.begin());
		std::copy_n(row.motility, 3, phenotype.motility.motility_vector.begin());
		phenotype.motility.migration_speed = row.speed;
		std::copy_n(row.secretion, microenvironment.number_of_densities(), phenotype.secretion.secretion_rates.begin());
		std::copy_n(row.death_rates, resident_death_models, phenotype.death.rates.begin());
		const auto& type = resident_snapshot_types[row.type];
		auto first = type.live_phase;
		if (row.death >= 0)
		{
			phenotype.death.trigger_death(row.death);
			phenotype.cycle.sync_to_cycle_model(phenotype.death.current_model());
			first = type.deaths[row.death].first_phase;
			phenotype.motility.is_motile = false;
			phenotype.secretion.scale_all_uptake_by_factor(0.10);
			std::fill(phenotype.secretion.net_export_rates.begin(), phenotype.secretion.net_export_rates.end(), 0.0);
		}
		phenotype.cycle.data.current_phase_index = row.phase - first;
		phenotype.cycle.data.elapsed_time_in_phase = row.elapsed;
		if (row.death >= 0)
			volume.set_rates(phenotype.death.current_volume_rates(
			    phenotype.cycle.current_phase().entry_function == standard_lysis_entry_function));
		if (!snapshot.custom_values.empty())
		{
			const auto width = snapshot.custom_values.size() / snapshot.cells.size();
			auto values = snapshot.custom_values.begin() + i * width;
			for (int k = 0; k < cell->custom_data.scalar_count(); ++k)
				cell->custom_data[k] = *values++;
			for (int k = 0; k < cell->custom_data.vector_count(); ++k)
			{
				auto& vector = cell->custom_data.vector_value(k);
				std::copy_n(values, vector.size(), vector.begin());
				values += vector.size();
			}
		}
		by_id.emplace(row.id, cell);
	}
	for (std::size_t slot = 0; slot < snapshot.cells.size(); ++slot)
	{
		auto& cell = *all_cells()[slot];
		if (!snapshot.spring_offsets.empty())
			for (auto edge = snapshot.spring_offsets[slot]; edge < snapshot.spring_offsets[slot + 1]; ++edge)
				cell.state.spring_attachments.push_back(all_cells()[snapshot.springs[edge]].get());
		if (!snapshot.attacks.empty())
		{
			const auto& attack = snapshot.attacks[slot];
			cell.state.total_attack_time = attack.time;
			cell.phenotype.cell_interactions.total_damage_delivered = attack.delivered;
			if (attack.target != gpu_no_contact)
				cell.phenotype.cell_interactions.pAttackTarget = all_cells()[attack.target].get();
		}
	}
	for (std::size_t i = 0; i < snapshot.contact_ids.size(); ++i)
	{
		const auto self = by_id.find(snapshot.contact_ids[i]);
		if (self == by_id.end())
			continue;
		auto& neighbors = self->second->state.neighbors;
		for (auto edge = snapshot.contact_offsets[i]; edge < snapshot.contact_offsets[i + 1]; ++edge)
		{
			const auto other = by_id.find(snapshot.contact_ids[snapshot.contacts[edge]]);
			if (other != by_id.end())
				neighbors.push_back(other->second);
		}
	}
}

void Cell_Container::update_all_cells(double t, double phenotype_dt_, double mechanics_dt_, double diffusion_dt_)
{
	const auto& cells = all_cells();
	secretion_agents.resize(cells.size());
	#pragma omp parallel for
	for (std::size_t i = 0; i < cells.size(); ++i)
	{
		auto* cell = cells[i].get();
		secretion_agents[i] = !cell->is_out_of_domain && cell->is_active &&
		    cell->get_current_voxel_index() >= 0 &&
		    cell->phenotype.secretion.prepare_secretion(cell, cell->phenotype, diffusion_dt_)
		    ? cell : nullptr;
	}
	microenvironment.simulate_cell_sources_and_sinks(secretion_agents, diffusion_dt_);

	const double cycle_elapsed = t - last_cell_cycle_time;
	if (cycle_elapsed > phenotype_dt_ - 0.5 * diffusion_dt_ || !initialzed)
	{
		const double cycle_step = initialzed ? cycle_elapsed : phenotype_dt_;
		microenvironment.prepare_host_field_read();
		#pragma omp parallel for
		for (std::size_t i = 0; i < cells.size(); ++i)
			if (!cells[i]->is_out_of_domain)
				cells[i]->advance_bundled_phenotype_functions(cycle_step);

		for (auto* parent : cells_ready_to_divide)
			parent->divide();
		num_divisions_in_current_step += cells_ready_to_divide.size();
		num_deaths_in_current_step += cells_ready_to_die.size();
		commit_removals();
		cells_ready_to_divide.clear();
		last_cell_cycle_time = t;
	}

	const double mechanics_elapsed = t - last_mechanics_time;
	if (mechanics_elapsed > mechanics_dt_ - 0.5 * diffusion_dt_ || !initialzed)
	{
		const double mechanics_step = initialzed ? mechanics_elapsed : mechanics_dt_;
		microenvironment.prepare_host_field_read();
		if (default_microenvironment_options.calculate_gradients)
			microenvironment.compute_all_gradient_vectors();

		build_mechanics_probe();
		#pragma omp parallel for
		for (std::size_t i = 0; i < cells.size(); ++i)
		{
			auto* cell = cells[i].get();
			if (cell->functions.update_velocity && !cell->is_out_of_domain && cell->is_movable)
				cell->functions.update_velocity(cell, cell->phenotype, mechanics_step);
		}
		mechanics_probe.valid = false;

		if (!PhysiCell_settings.disable_automated_spring_adhesions)
		{
			#pragma omp parallel for
			for (std::size_t i = 0; i < cells.size(); ++i)
			{
				auto* cell = cells[i].get();
				if (!cell->is_out_of_domain)
					dynamic_spring_attachments(cell, cell->phenotype, mechanics_step);
			}

			#pragma omp parallel for
			for (std::size_t i = 0; i < cells.size(); ++i)
			{
				auto* cell = cells[i].get();
				if (cell->is_movable && !cell->is_out_of_domain)
					for (auto* other : cell->state.spring_attachments)
						standard_elastic_contact_function(cell, cell->phenotype, other, other->phenotype, mechanics_step);
			}
		}

		#pragma omp parallel for
		for (std::size_t i = 0; i < cells.size(); ++i)
		{
			auto& cell = *cells[i];
			if (!cell.is_out_of_domain)
				standard_cell_cell_interactions(&cell, cell.phenotype, mechanics_step);
		}
		// Interactions queue removals before movement and voxel reassignment.
		commit_removals();

		#pragma omp parallel for
		for (std::size_t i = 0; i < cells.size(); ++i)
			if (!cells[i]->is_out_of_domain && cells[i]->is_movable)
				cells[i]->update_position(mechanics_step);
		for (const auto& cell : cells)
			if (!cell->is_out_of_domain && cell->is_movable)
				cell->update_voxel_in_container();
		last_mechanics_time = t;
	}

	initialzed = true;
}

void Cell_Container::register_agent( Cell* agent )
{
	agent_grid[agent->get_current_mechanics_voxel_index()].push_back(agent);
	return; 
}

void Cell_Container::remove_agent(Cell* agent )
{
	remove_agent_from_voxel(agent, agent->get_current_mechanics_voxel_index());
	return; 
}

void Cell_Container::add_agent_to_outer_voxel(Cell* agent)
{
	int escaping_face= find_escaping_face_index(agent);
	agents_in_outer_voxels[escaping_face].push_back(agent);
	agent->is_out_of_domain=true;
	return; 
}

void Cell_Container::remove_agent_from_voxel(Cell* agent, int voxel_index)
{
	if (voxel_index < 0)
	{
		return; 
	}
	int delete_index = 0; 
	while( agent_grid[voxel_index][ delete_index ] != agent )
	{
		delete_index++; 
	}
	
	// move last item to index location
    agent_grid[voxel_index][delete_index] = agent_grid[voxel_index][agent_grid[voxel_index].size()-1 ];
    // shrink the vector
    agent_grid[voxel_index].pop_back();
    
	return; 
}		

void Cell_Container::add_agent_to_voxel(Cell* agent, int voxel_index)
{
	agent_grid[voxel_index].push_back(agent); 
	return; 
}	

bool Cell_Container::contain_any_cell(int voxel_index)
{
	// Let's replace this with clearer statements. 
	return agent_grid[voxel_index].size()==0?false:true;
}

int find_escaping_face_index(Cell* agent)
{
	if(agent->position[0] <= agent->get_container()->underlying_mesh.bounding_box[PhysiCell_constants::mesh_min_x_index])
	{ return PhysiCell_constants::mesh_lx_face_index; }
	if(agent->position[0] >= agent->get_container()->underlying_mesh.bounding_box[PhysiCell_constants::mesh_max_x_index])
	{ return PhysiCell_constants::mesh_ux_face_index; }
	if(agent->position[1] <= agent->get_container()->underlying_mesh.bounding_box[PhysiCell_constants::mesh_min_y_index])
	{ return PhysiCell_constants::mesh_ly_face_index; }
	if(agent->position[1] >= agent->get_container()->underlying_mesh.bounding_box[PhysiCell_constants::mesh_max_y_index])
	{ return PhysiCell_constants::mesh_uy_face_index; }
	if(agent->position[2] <= agent->get_container()->underlying_mesh.bounding_box[PhysiCell_constants::mesh_min_z_index])
	{ return PhysiCell_constants::mesh_lz_face_index; }
	if(agent->position[2] >= agent->get_container()->underlying_mesh.bounding_box[PhysiCell_constants::mesh_max_z_index])
	{ return PhysiCell_constants::mesh_uz_face_index; }
	return -1; 
}

void Cell_Container::flag_cell_for_division( Cell* pCell )
{ 
	#pragma omp critical
	{
		auto result = std::find(std::begin(cells_ready_to_divide), std::end(cells_ready_to_divide), pCell );
		if( result == std::end(cells_ready_to_divide) )
		{ cells_ready_to_divide.push_back( pCell ); }
	} 
	return; 
}

void Cell_Container::flag_cell_for_removal( Cell* pCell )
{ 
	#pragma omp critical
	{
		auto result = std::find(std::begin(cells_ready_to_die), std::end(cells_ready_to_die), pCell );
		if( result == std::end(cells_ready_to_die) )
		{ cells_ready_to_die.push_back( pCell ); }		
	} 
	return; 
}

};
