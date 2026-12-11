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
#include <cstring>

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
	const bool resident = microenvironment.can_run_resident_secretion();
	if (!resident)
		microenvironment.simulate_diffusion_decay(diffusion_dt);
	update_all_cells(t, phenotype_dt, mechanics_dt, diffusion_dt, resident);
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

bool Cell_Container::prepare_gpu_motility(double dt)
{
	if (!microenvironment.has_resident_field() || !gpu_backend_is_cuda() ||
	    !default_microenvironment_options.calculate_gradients)
		return false;

	const auto& cells = all_cells();
	const auto fallback = [&](Cell& cell, const char* reason) {
		if (!reported_unsupported_motility)
		{
			std::cerr << "CUDA motility uses CPU fallback for " << cell.type_name()
			          << " (" << reason << ")\n";
			reported_unsupported_motility = true;
		}
		return false;
	};
	// Validate the whole phase before consuming random numbers or changing cells.
	for (const auto& entry : cells)
	{
		auto& cell = *entry;
		const auto& callbacks = cell.functions;
		if (cell.is_out_of_domain || !cell.is_movable || !callbacks.update_velocity)
			continue;
		if (callbacks.update_velocity != standard_update_cell_velocity)
			return fallback(cell, "custom velocity callback");
		const auto boundary = callbacks.add_cell_basement_membrane_interactions;
		if (boundary && (boundary != standard_domain_edge_avoidance_interactions ||
		    (callbacks.calculate_distance_to_membrane && callbacks.calculate_distance_to_membrane != distance_to_domain_edge)))
			return fallback(cell, "custom boundary callback");

		if (!cell.phenotype.motility.is_motile || !callbacks.update_migration_bias)
			continue;
		const auto mode = built_in_motility_bias(callbacks);
		if (mode == gpu_motility_bias::none)
			return fallback(cell, "custom migration bias callback");

		const auto voxel = cell.get_current_voxel_index();
		const auto& motility = cell.phenotype.motility;
		const auto substrates = microenvironment.number_of_densities();
		if (cell.get_microenvironment() != &microenvironment || voxel < 0 ||
		    static_cast<unsigned int>(voxel) >= microenvironment.number_of_voxels())
			return fallback(cell, "chemotaxis outside the resident field");
		if ((mode == gpu_motility_bias::single &&
		     (motility.chemotaxis_index < 0 || static_cast<unsigned int>(motility.chemotaxis_index) >= substrates)) ||
		    (mode != gpu_motility_bias::single && motility.chemotactic_sensitivities.size() > substrates))
			return fallback(cell, "chemotaxis substrate outside the resident field");
	}
	// Preserve the epoch for later host readers without gathering any gradients.
	if (!microenvironment.compute_sparse_gradients({}))
		return false;

	static const bool device_random = [] {
		const auto* value = std::getenv("PHYSICELL_GPU_MOTILITY_RANDOM");
		return value && std::strcmp(value, "1") == 0;
	}();
	gpu_motility_random random;
	random.enabled = device_random;
	random.seed = physicell_random_seed;
	random.step = mechanics_epoch;
	random.dt = dt;

	// The reference path stages just redraws. Device randomness makes that decision in the kernel.
	motility_draws.resize(omp_get_max_threads());
	for (auto& draws : motility_draws)
		draws.clear();
	#pragma omp parallel
	{
		auto& draws = motility_draws[omp_get_thread_num()];
		#pragma omp for
		for (int i = 0; i < cells.size(); ++i)
		{
			auto& cell = *cells[i];
			if (cell.is_out_of_domain || !cell.is_movable || !cell.functions.update_velocity)
				continue;
			if (!cell.phenotype.motility.is_motile)
			{
				cell.phenotype.motility.motility_vector.fill(0.0);
				continue;
			}
			Motility_Draw draw{static_cast<std::size_t>(i), {}};
			if (device_random || cell.draw_motility_direction(dt, draw.direction))
				draws.push_back(draw);
		}
	}

	motility_cells.clear();
	motility_inputs.clear();
	motility_weights.clear();
	for (const auto& draws : motility_draws)
	{
		for (const auto& draw : draws)
		{
			auto& cell = *cells[draw.cell_index];
			const auto& motility = cell.phenotype.motility;
			gpu_motility_input input{};
			input.mode = built_in_motility_bias(cell.functions);
			input.voxel = static_cast<unsigned int>(cell.get_current_voxel_index());
			input.bias = motility.migration_bias;
			input.speed = motility.migration_speed;
			if (device_random)
			{
				input.draw.persistence_time = motility.persistence_time;
				input.draw.cell_id = static_cast<unsigned int>(cell.ID);
				input.draw.restrict_to_2D = motility.restrict_to_2D;
			}
			else
				std::copy(draw.direction.begin(), draw.direction.end(), input.random_direction);
			if (input.mode == gpu_motility_bias::none)
				std::copy(motility.migration_bias_direction.begin(), motility.migration_bias_direction.end(), input.bias_direction);
			else if (input.mode == gpu_motility_bias::single)
			{
				input.substrate = static_cast<unsigned int>(motility.chemotaxis_index);
				input.direction = motility.chemotaxis_direction;
			}
			else
			{
				const auto& weights = motility.chemotactic_sensitivities;
				input.weight_count = static_cast<unsigned int>(weights.size());
				input.weight_offset = motility_weights.size();
				motility_weights.insert(motility_weights.end(), weights.begin(), weights.end());
			}
			motility_cells.push_back(draw.cell_index);
			motility_inputs.push_back(input);
		}
	}
	microenvironment.compute_gpu_motility(motility_inputs, motility_weights, motility_results, random);
	for (std::size_t i = 0; i < motility_cells.size(); ++i)
	{
		auto& motility = cells[motility_cells[i]]->phenotype.motility;
		const auto& result = motility_results[i];
		if (!result.redrawn)
			continue;
		std::copy_n(result.bias_direction, 3, motility.migration_bias_direction.begin());
		std::copy_n(result.velocity, 3, motility.motility_vector.begin());
	}
	return true;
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

bool Cell_Container::can_advance_gpu_positions() const
{
	static const bool enabled = [] {
		const auto* value = std::getenv("PHYSICELL_GPU_MOTION");
		return value && std::strcmp(value, "1") == 0;
	}();
	return enabled && gpu_backend_is_cuda() && microenvironment.has_resident_field() &&
	       underlying_mesh.regular_mesh && microenvironment.mesh.regular_mesh &&
	       !default_microenvironment_options.simulate_2D;
}

bool Cell_Container::advance_gpu_positions(double dt)
{
	if (!can_advance_gpu_positions())
		return false;

	motion_cells.clear();
	for (const auto& cell : all_cells())
	{
		if (!cell->is_out_of_domain && cell->is_movable)
		{
			if (cell->get_microenvironment() != &microenvironment)
				return false;
			motion_cells.push_back(cell.get());
		}
	}
	if (motion_cells.empty())
		return true;

	motion_rows.resize(motion_cells.size());
	#pragma omp parallel for
	for (std::size_t i = 0; i < motion_cells.size(); ++i)
	{
		const auto& cell = *motion_cells[i];
		auto& row = motion_rows[i];
		std::copy(cell.position.begin(), cell.position.end(), row.position);
		std::copy(cell.velocity.begin(), cell.velocity.end(), row.velocity);
		std::copy(cell.previous_velocity.begin(), cell.previous_velocity.end(), row.previous_velocity);
	}
	const auto& scales = Cell::position_integration_scales(dt);
	const gpu_motion_step step{pack_motion_grid(underlying_mesh), pack_motion_grid(microenvironment.mesh),
	                           scales[0], scales[1]};
	gpu_integrate_motion(microenvironment.gpu_field_handle.get(), step, motion_rows);
	// Reconcile CPU voxel lists in the original population order.
	for (std::size_t i = 0; i < motion_cells.size(); ++i)
	{
		auto& cell = *motion_cells[i];
		const auto& row = motion_rows[i];
		cell.apply_gpu_position(row.position, row.mechanics_voxel);
		if (!cell.is_out_of_domain)
			cell.commit_gpu_voxels(row.diffusion_voxel);
	}
	return true;
}

bool Cell_Container::advance_shared_gpu_positions(double dt)
{
	auto& batch = pair_batch;
	if (batch.motion_inputs.empty() || !microenvironment.gpu_field_handle)
		return false;

	const auto& cells = all_cells();
	if (std::none_of(cells.begin(), cells.end(), [](const std::unique_ptr<Cell>& cell) {
		return !cell->is_out_of_domain && cell->is_movable;
	}))
		return true;

	const auto& scales = Cell::position_integration_scales(dt);
	const gpu_motion_step step{pack_motion_grid(underlying_mesh), pack_motion_grid(microenvironment.mesh),
	                           scales[0], scales[1]};
	gpu_integrate_pair_motion(microenvironment.gpu_field_handle.get(), step, batch);

	// The host removes cells by moving the last live row into the hole. A
	// surviving row that changed slots must have come from the old tail.
	std::vector<std::pair<int, std::size_t>> moved_from_tail;
	for (auto slot = cells.size(); slot < batch.cells.size(); ++slot)
		moved_from_tail.emplace_back(batch.cells[slot].id, slot);
	std::sort(moved_from_tail.begin(), moved_from_tail.end());
	const auto prediction_slot = [&](std::size_t current, int id) {
		if (current < batch.cells.size() && batch.cells[current].id == id)
			return current;
		const auto match = std::lower_bound(moved_from_tail.begin(), moved_from_tail.end(),
		                                    std::make_pair(id, std::size_t{0}));
		return match != moved_from_tail.end() && match->first == id ? match->second : batch.cells.size();
	};

	reuse_pair_motion.resize(cells.size());
	unsigned long long cpu_updates = 0;
	#pragma omp parallel for reduction(+:cpu_updates)
	for (std::size_t i = 0; i < cells.size(); ++i)
	{
		auto& cell = *cells[i];
		reuse_pair_motion[i] = false;
		if (cell.is_out_of_domain || !cell.is_movable)
			continue;

		// CPU interactions can move a cell, change its velocity, or swap a
		// surviving cell into a removed cell's slot. Verify all motion inputs.
		const auto slot = prediction_slot(i, cell.ID);
		bool reuse = slot < batch.cells.size() &&
		             cell.get_microenvironment() == &microenvironment;
		if (reuse)
		{
			const auto& pair = batch.cells[slot];
			const auto& input = batch.motion_inputs[slot];
			double velocity[3];
			for (int axis = 0; axis < 3; ++axis)
				velocity[axis] = batch.velocity_includes_motility ? batch.results[slot].velocity[axis]
				    : pair.evaluate ? batch.results[slot].velocity[axis] + input.motility[axis] : pair.velocity[axis];
			const auto& position = batch.positions[slot].position;
			reuse = std::memcmp(cell.position.data(), position, sizeof(position)) == 0 &&
			        std::memcmp(cell.previous_velocity.data(), input.previous_velocity, sizeof(input.previous_velocity)) == 0 &&
			        std::memcmp(cell.velocity.data(), velocity, sizeof(velocity)) == 0;
		}
		if (reuse)
		{
			const auto& result = batch.motion_outputs[slot];
			cell.apply_gpu_position(result.position, result.mechanics_voxel);
			reuse_pair_motion[i] = true;
		}
		else
		{
			cell.update_position(dt);
			++cpu_updates;
		}
	}
	shared_motion_cpu_updates += cpu_updates;
	for (std::size_t i = 0; i < cells.size(); ++i)
	{
		auto& cell = *cells[i];
		if (cell.is_out_of_domain || !cell.is_movable)
			continue;
		if (reuse_pair_motion[i])
			cell.commit_gpu_voxels(batch.motion_outputs[prediction_slot(i, cell.ID)].diffusion_voxel);
		else
			cell.update_voxel_in_container();
	}
	return true;
}

static std::shared_ptr<const gpu_pair_topology> update_pair_topology(
    const std::shared_ptr<const gpu_pair_topology>& previous, const Cartesian_Mesh& mesh)
{
	const auto& neighbors = mesh.moore_connected_voxel_indices;
	if (previous && previous->offsets.size() == neighbors.size() + 1)
	{
		bool matches = true;
		for (std::size_t voxel = 0; matches && voxel < neighbors.size(); ++voxel)
		{
			const auto first = previous->offsets[voxel];
			const auto last = previous->offsets[voxel + 1];
			matches = last - first == neighbors[voxel].size() + 1 &&
			          std::memcmp(previous->centers[voxel].center, mesh.voxels[voxel].center.data(),
			                      sizeof(gpu_pair_voxel_center)) == 0 &&
			          std::equal(neighbors[voxel].begin(), neighbors[voxel].end(), previous->voxels.begin() + first + 1);
		}
		if (matches)
			return previous;
	}

	auto topology = std::make_shared<gpu_pair_topology>();
	topology->offsets.reserve(neighbors.size() + 1);
	topology->centers.resize(neighbors.size());
	for (std::size_t voxel = 0; voxel < neighbors.size(); ++voxel)
	{
		std::copy_n(mesh.voxels[voxel].center.begin(), 3, topology->centers[voxel].center);
		topology->offsets.push_back(static_cast<unsigned int>(topology->voxels.size()));
		topology->voxels.push_back(static_cast<unsigned int>(voxel));
		topology->voxels.insert(topology->voxels.end(), neighbors[voxel].begin(), neighbors[voxel].end());
	}
	topology->offsets.push_back(static_cast<unsigned int>(topology->voxels.size()));
	return topology;
}

static std::shared_ptr<const gpu_pair_membership> update_pair_membership(
    const std::shared_ptr<const gpu_pair_membership>& previous, const std::vector<std::vector<Cell*>>& bins)
{
	if (previous && previous->offsets.size() == bins.size() + 1)
	{
		bool matches = true;
		for (std::size_t voxel = 0; matches && voxel < bins.size(); ++voxel)
		{
			const auto first = previous->offsets[voxel];
			const auto last = previous->offsets[voxel + 1];
			matches = last - first == bins[voxel].size() &&
			          std::equal(bins[voxel].begin(), bins[voxel].end(), previous->cells.begin() + first,
			                     [](const Cell* cell, unsigned int slot) { return cell->index == slot; });
		}
		if (matches)
			return previous;
	}

	auto membership = std::make_shared<gpu_pair_membership>();
	membership->offsets.reserve(bins.size() + 1);
	for (const auto& bin : bins)
	{
		membership->offsets.push_back(static_cast<unsigned int>(membership->cells.size()));
		for (const auto* cell : bin)
			membership->cells.push_back(static_cast<unsigned int>(cell->index));
	}
	membership->offsets.push_back(static_cast<unsigned int>(membership->cells.size()));
	return membership;
}

bool Cell_Container::advance_gpu_pair_forces()
{
	static const bool enabled = [] {
		const auto* value = std::getenv("PHYSICELL_GPU_PAIR_FORCES");
		return value && std::strcmp(value, "1") == 0;
	}();
	if (!enabled || default_microenvironment_options.simulate_2D)
		return false;

	const auto& cells = all_cells();
	auto& batch = pair_batch;
	batch.domain = pack_motion_grid(microenvironment.mesh);
	batch.types = static_cast<unsigned int>(cell_definitions_by_index.size());
	batch.cells.resize(cells.size());
	batch.positions.resize(cells.size());
	const bool share_motion = can_advance_gpu_positions();
	batch.motion_inputs.resize(share_motion ? cells.size() : 0);
	batch.affinity_overrides.clear();
	batch.affinities.clear();
	for (const auto* definition : cell_definitions_by_index)
	{
		const auto& defaults = definition->phenotype.mechanics.cell_adhesion_affinities;
		if (defaults.size() < batch.types)
			return false;
		batch.affinities.insert(batch.affinities.end(), defaults.begin(), defaults.begin() + batch.types);
	}
	for (std::size_t i = 0; i < cells.size(); ++i)
	{
		auto& cell = *cells[i];
		auto& row = batch.cells[i];
		const auto& mechanics = cell.phenotype.mechanics;
		row.type = find_cell_definition_index(cell.type);
		if (!batch.append_affinity_override(i, mechanics.cell_adhesion_affinities))
			return false;
		row.id = cell.ID;
		auto& location = batch.positions[i];
		location.mechanics_voxel = cell.get_current_mechanics_voxel_index();
		location.diffusion_voxel = cell.get_current_voxel_index();
		row.evaluate = !cell.is_out_of_domain && cell.is_movable && cell.functions.update_velocity;
		row.domain_wall = cell.functions.add_cell_basement_membrane_interactions != nullptr;
		if (row.evaluate && (location.mechanics_voxel < 0 ||
		                    static_cast<std::size_t>(location.mechanics_voxel) >= agent_grid.size()))
			return false;
		row.radius = cell.phenotype.geometry.radius;
		row.reach = row.radius * mechanics.relative_maximum_adhesion_distance;
		row.repulsion = mechanics.cell_cell_repulsion_strength;
		row.adhesion = mechanics.cell_cell_adhesion_strength;
		std::copy(cell.position.begin(), cell.position.end(), location.position);
		std::copy(cell.velocity.begin(), cell.velocity.end(), row.velocity);
		std::copy(cell.displacement.begin(), cell.displacement.end(), row.displacement);
		if (share_motion)
		{
			auto& motion = batch.motion_inputs[i];
			std::copy(cell.previous_velocity.begin(), cell.previous_velocity.end(), motion.previous_velocity);
			const auto& motility = cell.phenotype.motility.motility_vector;
			std::copy(motility.begin(), motility.end(), motion.motility);
		}
	}

	batch.voxel_reach = max_cell_interactive_distance_in_voxel;
	batch.topology = update_pair_topology(batch.topology, underlying_mesh);
	batch.membership = update_pair_membership(batch.membership, agent_grid);

	gpu_compute_pair_forces(microenvironment.gpu_field_handle.get(), batch);

	#pragma omp parallel for
	for (std::size_t i = 0; i < cells.size(); ++i)
	{
		if (!batch.cells[i].evaluate)
			continue;
		auto& cell = *cells[i];
		const auto& row = batch.results[i];
		if (batch.cells[i].domain_wall)
		{
			cell.phenotype.mechanics.cell_BM_repulsion_strength = 100;
			cell.functions.calculate_distance_to_membrane = distance_to_domain_edge;
		}
		cell.state.simple_pressure = row.pressure;
		std::copy_n(row.displacement, 3, cell.displacement.begin());
		for (int axis = 0; axis < 3; ++axis)
			cell.velocity[axis] = row.velocity[axis] + cell.phenotype.motility.motility_vector[axis];
		auto& contacts = cell.state.neighbors;
		contacts.clear();
		contacts.reserve(row.contacts);
		for (auto edge = batch.contact_offsets[i]; edge < batch.contact_offsets[i + 1]; ++edge)
			contacts.push_back(cells[batch.contact_cells[edge]].get());
	}
	return true;
}

static bool device_springs_enabled()
{
	static const bool enabled = [] {
		const auto* value = std::getenv("PHYSICELL_GPU_SPRINGS");
		return value && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

bool Cell_Container::advance_gpu_attachments(double dt)
{
	if (!device_springs_enabled())
		return false;
	const auto& cells = all_cells();
	auto& batch = attachment_batch;
	batch.rates.resize(cells.size());
	batch.offsets.resize(cells.size() + 1);
	batch.targets.clear();
	for (std::size_t slot = 0; slot < cells.size(); ++slot)
	{
		const auto& cell = *cells[slot];
		const auto& mechanics = cell.phenotype.mechanics;
		const bool active = !cell.is_out_of_domain;
		if (active && !pair_batch.cells[slot].evaluate && !cell.state.neighbors.empty())
			return false;
		batch.rates[slot] = {mechanics.attachment_rate, mechanics.detachment_rate, active};
		batch.offsets[slot] = static_cast<unsigned int>(batch.targets.size());
		for (const auto* target : cell.state.spring_attachments)
			batch.targets.push_back(static_cast<unsigned int>(target->index));
	}
	batch.offsets.back() = static_cast<unsigned int>(batch.targets.size());

	gpu_propose_attachments(microenvironment.gpu_field_handle.get(), pair_batch, batch,
	                        dt, physicell_random_seed, mechanics_epoch);
	for (std::size_t slot = 0; slot < cells.size(); ++slot)
		for (auto edge = batch.offsets[slot]; edge < batch.offsets[slot + 1]; ++edge)
			if (batch.detach[edge])
				detach_cells_as_spring(cells[slot].get(), cells[batch.targets[edge]].get());

	for (std::size_t slot = 0; slot < cells.size(); ++slot)
	{
		auto* actor = cells[slot].get();
		const auto capacity = actor->phenotype.mechanics.maximum_number_of_attachments;
		for (auto edge = pair_batch.contact_offsets[slot];
		     edge < pair_batch.contact_offsets[slot + 1] && actor->state.spring_attachments.size() < capacity;
		     ++edge)
		{
			auto* target = cells[pair_batch.contact_cells[edge]].get();
			if (batch.attach[edge] &&
			    target->state.spring_attachments.size() < target->phenotype.mechanics.maximum_number_of_attachments)
				attach_cells_as_spring(actor, target);
		}
	}
	return true;
}

bool Cell_Container::advance_gpu_springs()
{
	const auto& cells = all_cells();
	if (!device_springs_enabled() || pair_batch.motion_inputs.empty() || pair_batch.cells.size() != cells.size())
		return false;

	auto& springs = spring_batch;
	springs.targets.clear();
	springs.offsets.resize(cells.size() + 1);
	springs.elasticity.resize(cells.size());
	for (std::size_t i = 0; i < cells.size(); ++i)
	{
		const auto& cell = *cells[i];
		springs.elasticity[i] = cell.phenotype.mechanics.attachment_elastic_constant;
		springs.offsets[i] = static_cast<unsigned int>(springs.targets.size());
		if (!cell.is_out_of_domain && cell.is_movable)
			for (const auto* other : cell.state.spring_attachments)
				springs.targets.push_back(static_cast<unsigned int>(other->index));
	}
	springs.offsets.back() = static_cast<unsigned int>(springs.targets.size());
	if (springs.targets.empty())
		return true;

	gpu_apply_pair_springs(microenvironment.gpu_field_handle.get(), pair_batch, springs);
	#pragma omp parallel for
	for (std::size_t i = 0; i < cells.size(); ++i)
		std::copy_n(springs.velocities[i].components, 3, cells[i]->velocity.begin());
	return true;
}

bool Cell_Container::advance_gpu_interactions(double dt)
{
	static const bool enabled = [] {
		const auto* value = std::getenv("PHYSICELL_GPU_INTERACTIONS");
		return value && std::strcmp(value, "1") == 0;
	}();
	if (!enabled)
		return false;

	const auto& cells = all_cells();
	auto& batch = interaction_batch;
	batch.types = pair_batch.types;
	batch.cells.resize(cells.size());
	batch.rates.resize(cells.size() * batch.types);
	for (std::size_t i = 0; i < cells.size(); ++i)
	{
		auto& cell = *cells[i];
		const auto& interaction = cell.phenotype.cell_interactions;
		const bool enabled_actor = !cell.is_out_of_domain && !cell.phenotype.death.dead;
		if (enabled_actor && !pair_batch.cells[i].evaluate && !cell.state.neighbors.empty())
			return false;
		if (interaction.live_phagocytosis_rates.size() < batch.types ||
		    interaction.attack_rates.size() < batch.types ||
		    interaction.fusion_rates.size() < batch.types ||
		    interaction.immunogenicities.size() < batch.types)
			return false;
		auto attack_target = gpu_no_contact;
		if (const auto* target = interaction.pAttackTarget)
		{
			const auto index = static_cast<std::size_t>(target->index);
			if (index >= cells.size() || cells[index].get() != target)
				return false;
			attack_target = static_cast<unsigned int>(index);
		}
		auto death = gpu_contact_death::live;
		if (cell.phenotype.death.dead)
		{
			death = get_single_signal(&cell, "apoptotic") ? gpu_contact_death::apoptotic :
			        get_single_signal(&cell, "necrotic") ? gpu_contact_death::necrotic : gpu_contact_death::other;
		}
		batch.cells[i] = {cell.phenotype.volume.total, interaction.apoptotic_phagocytosis_rate,
		                  interaction.necrotic_phagocytosis_rate, interaction.other_dead_phagocytosis_rate,
		                  interaction.attack_duration, static_cast<unsigned int>(cell.ID),
		                  static_cast<unsigned int>(pair_batch.cells[i].type), attack_target, death, enabled_actor};
		for (unsigned int type = 0; type < batch.types; ++type)
			batch.rates[i * batch.types + type] = {interaction.live_phagocytosis_rates[type],
			                                     interaction.attack_rates[type], interaction.fusion_rates[type],
			                                     interaction.immunogenicities[type]};
	}

	gpu_resolve_interactions(microenvironment.gpu_field_handle.get(), pair_batch, batch,
	                         dt, physicell_random_seed, mechanics_epoch);
	interaction_order.clear();
	for (std::size_t i = 0; i < batch.results.size(); ++i)
	{
		const auto& event = batch.results[i];
		if (event.ingest != gpu_no_contact || event.fuse != gpu_no_contact || event.attack != gpu_no_contact)
			interaction_order.push_back(i);
	}
	std::sort(interaction_order.begin(), interaction_order.end(), [&](std::size_t a, std::size_t b) {
		return batch.cells[a].id < batch.cells[b].id;
	});
	for (const auto slot : interaction_order)
	{
		auto& cell = *cells[slot];
		if (cell.phenotype.death.dead || cell.phenotype.volume.total < 1e-15)
			continue;
		const auto& event = batch.results[slot];
		if (event.ingest != gpu_no_contact)
			cell.ingest_cell(cells[event.ingest].get());
		auto& attack = cell.phenotype.cell_interactions.pAttackTarget;
		if (event.attack != gpu_no_contact && !attack)
		{
			auto* target = cells[event.attack].get();
			if (!target->phenotype.death.dead && target->phenotype.volume.total >= 1e-15)
			{
				attack = target;
				attach_cells_as_spring(&cell, target);
			}
		}
		if (event.fuse != gpu_no_contact)
			cell.fuse_cell(cells[event.fuse].get());
		if (attack)
		{
			cell.attack_cell(attack, dt);
			if (event.stop_attack || attack->phenotype.death.dead)
			{
				detach_cells_as_spring(&cell, attack);
				attack = nullptr;
			}
		}
	}
	return true;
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

bool Cell_Container::prepare_gpu_rules()
{
	static const bool enabled = [] {
		const auto* value = std::getenv("PHYSICELL_GPU_DENSITY_RULES");
		return value && std::strcmp(value, "1") == 0;
	}();
	if (!enabled || !PhysiCell_settings.rules_enabled || !gpu_backend_is_cuda() ||
	    !microenvironment.has_resident_field())
		return false;

	auto& batch = rule_batch;
	batch.signals.clear();
	batch.rules.clear();
	batch.jobs.clear();
	rule_behavior.clear();
	std::vector<std::size_t> type_offsets;
	type_offsets.reserve(cell_definitions_by_index.size() + 1);
	for (auto* definition : cell_definitions_by_index)
	{
		if (!phenotype_uses_only_cell_state(definition->functions, definition->phenotype))
			return false;
		type_offsets.push_back(batch.rules.size());
		for (const auto* rule : find_ruleset(definition)->rules)
		{
			const auto behavior = find_behavior_index(rule->behavior);
			if (behavior < 0)
				return false;
			gpu_rule compiled{};
			if (!pack_density_rule(*rule, batch.signals, compiled))
				return false;
			batch.rules.push_back(compiled);
			rule_behavior.push_back(behavior);
		}
	}
	type_offsets.push_back(batch.rules.size());

	const auto& cells = all_cells();
	cell_rules.resize(cells.size());
	for (std::size_t i = 0; i < cells.size(); ++i)
	{
		auto& cell = *cells[i];
		auto& range = cell_rules[i];
		if (cell.is_out_of_domain)
			continue;
		if (!phenotype_uses_only_cell_state(cell.functions, cell.phenotype))
			return false;
		const auto type = find_cell_definition_index(cell.type);
		if (type < 0 || static_cast<std::size_t>(type) >= cell_definitions_by_index.size() ||
		    cell.definition_ != cell_definitions_by_index[type])
			return false;
		const auto voxel = cell.get_current_voxel_index();
		const bool dead = static_cast<bool>(get_single_signal(&cell, "dead"));
		range = {cell.definition_, batch.jobs.size(), batch.jobs.size(), voxel, dead};
		if (type_offsets[type] == type_offsets[type + 1])
			continue;
		if (cell.get_microenvironment() != &microenvironment || voxel < 0 ||
		    static_cast<unsigned int>(voxel) >= microenvironment.number_of_voxels())
			return false;
		for (auto rule = type_offsets[type]; rule < type_offsets[type + 1]; ++rule)
			batch.jobs.push_back({static_cast<unsigned int>(voxel), static_cast<unsigned int>(rule), dead});
		range.end = batch.jobs.size();
	}
	gpu_evaluate_rules(microenvironment.gpu_field_handle.get(), batch);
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
	initial.topology = *update_pair_topology(nullptr, underlying_mesh);
	initial.membership = *update_pair_membership(nullptr, agent_grid);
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

bool Cell_Container::advance_gpu_transformations(double dt)
{
	if (!gpu_backend_is_cuda() || !microenvironment.has_resident_field())
		return false;

	auto& batch = transformation_batch;
	const auto& cells = all_cells();
	batch.cells.resize(cells.size());
	batch.rates.clear();
	for (std::size_t i = 0; i < cells.size(); ++i)
	{
		const auto& cell = *cells[i];
		const auto first = static_cast<unsigned int>(batch.rates.size());
		if (!cell.is_out_of_domain && !cell.phenotype.death.dead)
		{
			const auto& rates = cell.phenotype.cell_transformations.transformation_rates;
			if (rates.size() > cell_definitions_by_index.size())
				return false;
			batch.rates.insert(batch.rates.end(), rates.begin(), rates.end());
		}
		batch.cells[i] = {static_cast<unsigned int>(cell.ID), first, static_cast<unsigned int>(batch.rates.size())};
	}
	gpu_evaluate_transformations(microenvironment.gpu_field_handle.get(), dt, physicell_random_seed,
	                             phenotype_epoch, batch);
	for (std::size_t i = 0; i < cells.size(); ++i)
		if (batch.targets[i] >= 0)
			cells[i]->convert_to_cell_definition(*cell_definitions_by_index[batch.targets[i]]);
	return true;
}

void Cell_Container::advance_gpu_lifecycle(double dt)
{
	const auto& cells = all_cells();
	auto& batch = lifecycle_batch;
	lifecycle_slots.clear();
	batch.cells.clear();
	batch.links.clear();
	batch.deaths.clear();
	std::unordered_map<const Cycle_Model*, gpu_cycle_phase> initial_phases;
	const auto pack_phase = [&](const Cycle_Model& model, Cycle_Data& data) {
		const auto phase_index = data.current_phase_index;
		const auto first = static_cast<unsigned int>(batch.links.size());
		for (const auto& link : model.phase_links[phase_index])
			batch.links.push_back({data.transition_rate(phase_index, link.end_phase_index),
			                        link.end_phase_index, link.fixed_duration, link.arrest_function != nullptr});
		const auto& phase = model.phases[phase_index];
		return gpu_cycle_phase{data.elapsed_time_in_phase, first, static_cast<unsigned int>(batch.links.size()),
		                       phase.division_at_phase_exit, phase.removal_at_phase_exit};
	};
	for (std::size_t slot = 0; slot < cells.size(); ++slot)
	{
		auto& cell = *cells[slot];
		if (cell.is_out_of_domain)
			continue;
		auto& phenotype = cell.phenotype;
		auto& death = phenotype.death;
		const auto first_death = static_cast<unsigned int>(batch.deaths.size());
		if (!death.dead)
		{
			for (std::size_t index = 0; index < death.rates.size(); ++index)
			{
				auto& model = death.model(static_cast<int>(index));
				auto initial = initial_phases.find(&model);
				if (initial == initial_phases.end())
					initial = initial_phases.emplace(&model, pack_phase(model, model.data)).first;
				batch.deaths.push_back({death.rates[index], death.parameters(static_cast<int>(index)).relative_rupture_volume,
				                        initial->second});
			}
		}
		batch.cells.push_back({phenotype.volume.total, phenotype.volume.rupture_volume,
		                       pack_phase(phenotype.cycle.model(), phenotype.cycle.data),
		                       static_cast<unsigned int>(cell.ID), first_death,
		                       static_cast<unsigned int>(batch.deaths.size())});
		lifecycle_slots.push_back(slot);
	}
	gpu_evaluate_lifecycle(microenvironment.gpu_field_handle.get(), dt, physicell_random_seed, phenotype_epoch, batch);
	for (std::size_t i = 0; i < lifecycle_slots.size(); ++i)
		cells[lifecycle_slots[i]]->apply_gpu_lifecycle(dt, batch.results[i]);
}

void Cell_Container::update_all_cells(double t, double phenotype_dt_ , double mechanics_dt_ , double diffusion_dt_, bool resident_diffusion_step )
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

	if (resident_diffusion_step)
		microenvironment.simulate_diffusion_and_secretion_gpu(secretion_agents, diffusion_dt_, &pair_batch);
	else
		microenvironment.simulate_cell_sources_and_sinks(secretion_agents, diffusion_dt_);

	//if it is the time for running cell cycle, do it!
	double time_since_last_cycle= t- last_cell_cycle_time;

	if( time_since_last_cycle > phenotype_dt_ - 0.5 * diffusion_dt_ || !initialzed )
	{
		++phenotype_epoch;
		static const bool device_lifecycle = [] {
			const auto* value = std::getenv("PHYSICELL_GPU_LIFECYCLE");
			return value && std::strcmp(value, "1") == 0;
		}();
		if (!initialzed)
			time_since_last_cycle = phenotype_dt_;
		const bool transformed_on_device = device_lifecycle && advance_gpu_transformations(time_since_last_cycle);
		const bool rules_prepared = prepare_gpu_rules();
		const bool defer_lifecycle = rules_prepared && device_lifecycle && transformed_on_device;
		if (!rules_prepared)
			microenvironment.prepare_host_field_read();

		if (rules_prepared)
		{
			phenotype_inputs.resize(cells.size());
			#pragma omp parallel for
			for (std::size_t i = 0; i < cells.size(); ++i)
				phenotype_inputs[i] = pack_phenotype_input(cells[i]->phenotype);
			gpu_update_phenotype(microenvironment.gpu_field_handle.get(), time_since_last_cycle,
			                     phenotype_inputs, phenotype_results);
		}

		// new as of 1.2.1 -- bundles cell phenotype parameter update, volume update, geometry update, 
		// checking for death, and advancing the cell cycle. Not motility, though. (that's in mechanics)
		#pragma omp parallel for
		for (std::size_t i = 0; i < cells.size(); ++i)
		{
			auto& cell = *cells[i];
			if (cell.is_out_of_domain)
				continue;
			if (!rules_prepared)
			{
				if (transformed_on_device)
				{
					if (PhysiCell_settings.rules_enabled)
						apply_ruleset(&cell);
					cell.advance_phenotype_after_rules(time_since_last_cycle);
				}
				else
					cell.advance_bundled_phenotype_functions(time_since_last_cycle);
				continue;
			}
			if (!transformed_on_device)
				standard_cell_transformations(&cell, cell.phenotype, time_since_last_cycle);
			const auto& range = cell_rules[i];
			if (range.definition != cell.definition_ || range.voxel != cell.get_current_voxel_index() ||
			    range.dead != static_cast<bool>(get_single_signal(&cell, "dead")))
			{
				// Only a transformation can invalidate a prepared row. Serialize
				// the exceptional host read while the other cells use device results.
				#pragma omp critical(physicell_density_rules_host_read)
				{
					microenvironment.prepare_host_field_read();
					apply_ruleset(&cell);
				}
			}
			else
			{
				for (auto job = range.first; job < range.end; ++job)
				{
					const auto behavior = rule_behavior[rule_batch.jobs[job].rule];
					const auto value = rule_batch.values[job];
					set_single_behavior(&cell, behavior, value < -9e90 ? get_single_behavior(&cell, behavior) : value);
				}
			}
			const auto updated = pack_phenotype_input(cell.phenotype);
			const bool reuse = cell.functions.volume_update_function == standard_volume_update_function &&
			                   !cell.functions.update_phenotype &&
			                   std::memcmp(&updated, &phenotype_inputs[i], sizeof(updated)) == 0;
			cell.advance_phenotype_after_rules(time_since_last_cycle,
			                                   reuse ? &phenotype_results[i] : nullptr, defer_lifecycle);
		}
		if (defer_lifecycle)
			advance_gpu_lifecycle(time_since_last_cycle);

		// Preserve custom division direction callbacks on the reference path.
		if (defer_lifecycle && !cells_ready_to_divide.empty() && cell_division_orientation == UniformOnUnitSphere)
		{
			division_inputs.resize(cells_ready_to_divide.size());
			for (std::size_t i = 0; i < cells_ready_to_divide.size(); ++i)
			{
				const auto& parent = *cells_ready_to_divide[i];
				const auto& orientation = parent.state.orientation;
				division_inputs[i] = {{orientation[0], orientation[1], orientation[2]},
				                      parent.phenotype.geometry.radius, parent.phenotype.geometry.polarity,
				                      static_cast<unsigned int>(parent.ID)};
			}
			gpu_compute_division_displacements(microenvironment.gpu_field_handle.get(), physicell_random_seed,
			                                    phenotype_epoch, division_inputs, division_results);
			for (std::size_t i = 0; i < cells_ready_to_divide.size(); ++i)
				cells_ready_to_divide[i]->divide_with_displacement(division_results[i].displacement);
		}
		else
			for (auto* parent : cells_ready_to_divide)
				parent->divide();
		num_divisions_in_current_step += cells_ready_to_divide.size();
		num_deaths_in_current_step += cells_ready_to_die.size();
		commit_removals();
		cells_ready_to_divide.clear();
		last_cell_cycle_time= t;
	}
		
	double time_since_last_mechanics= t- last_mechanics_time;
	
	// if( time_since_last_mechanics>= mechanics_dt || !initialzed)
	if( time_since_last_mechanics > mechanics_dt_ - 0.5 * diffusion_dt_ || !initialzed )
	{
		if (!initialzed)
		{
			time_since_last_mechanics = mechanics_dt_;
		}
		++mechanics_epoch;
		const bool motility_prepared = prepare_gpu_motility(time_since_last_mechanics);
		if (!motility_prepared)
		{
			microenvironment.prepare_host_field_read();
			if (default_microenvironment_options.calculate_gradients)
				microenvironment.compute_all_gradient_vectors();
		}

		const bool pair_forces_prepared = motility_prepared && advance_gpu_pair_forces();
		if (!pair_forces_prepared)
		{
			build_mechanics_probe();
			#pragma omp parallel for
			for( int i=0; i < all_cells().size(); i++ )
			{
				Cell* pC = all_cells()[i].get();
				if (pC->functions.update_velocity && !pC->is_out_of_domain && pC->is_movable)
				{
					if (motility_prepared)
						standard_update_cell_velocity_with_prepared_motility(pC, pC->phenotype, time_since_last_mechanics);
					else
						pC->functions.update_velocity(pC, pC->phenotype, time_since_last_mechanics);
				}
			}
			mechanics_probe.valid = false;
		}

		// new March 2023: 
		// dynamic spring attachments, followed by built-in springs

		if( PhysiCell_settings.disable_automated_spring_adhesions == false )
		{
			if (!pair_forces_prepared || !advance_gpu_attachments(time_since_last_mechanics))
			{
				#pragma omp parallel for
				for( int i=0; i < all_cells().size(); i++ )
				{
					Cell* pC = all_cells()[i].get();
					if( pC->is_out_of_domain == false )
					{ dynamic_spring_attachments(pC,pC->phenotype,time_since_last_mechanics); }
				}
			}

			if (!pair_forces_prepared || !advance_gpu_springs())
			{
				#pragma omp parallel for
				for( int i=0; i < all_cells().size(); i++ )
				{
					Cell* pC = all_cells()[i].get();
					if( pC->is_movable && pC->is_out_of_domain == false )
					{
						for( int j=0; j < pC->state.spring_attachments.size(); j++ )
						{
							Cell* pC1 = pC->state.spring_attachments[j];
							standard_elastic_contact_function(pC,pC->phenotype,pC1,pC1->phenotype,time_since_last_mechanics);
						}
					}
				}
			}
		}

		if (!pair_forces_prepared || !advance_gpu_interactions(time_since_last_mechanics))
		{
			#pragma omp parallel for
			for (std::size_t i = 0; i < cells.size(); ++i)
			{
				auto& cell = *cells[i];
				if (!cell.is_out_of_domain)
					standard_cell_cell_interactions(&cell, cell.phenotype, time_since_last_mechanics);
			}
		}
		// Interactions queue removals before movement and voxel reassignment.
		commit_removals();

		if (!(pair_forces_prepared && advance_shared_gpu_positions(time_since_last_mechanics)) &&
		    !advance_gpu_positions(time_since_last_mechanics))
		{
			#pragma omp parallel for
			for (std::size_t i = 0; i < cells.size(); ++i)
				if (!cells[i]->is_out_of_domain && cells[i]->is_movable)
					cells[i]->update_position(time_since_last_mechanics);
			for (const auto& cell : cells)
				if (!cell->is_out_of_domain && cell->is_movable)
					cell->update_voxel_in_container();
		}
		last_mechanics_time=t;
	}
	
	initialzed=true;
	return;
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
