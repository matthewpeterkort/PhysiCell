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
#include "output/snapshot.h"
#include "config/initial_tissue.h"
#include "resident_model_packing.h"
#include "cuda/runtime.h"
#include "run.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

using namespace BioFVM;

namespace PhysiCell
{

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
	auto& initial = prepared.initial;
	auto& slot_capacity = prepared.capacity;
	const unsigned int substrates = microenvironment.number_of_densities();
	if (!substrates || substrates > resident_max_substrates)
		throw std::invalid_argument("Unsupported substrate count for resident CUDA cells");
	initial.motion.mechanics_grid = pack_mechanics_grid(bounds);
	initial.motion.diffusion_grid = pack_motion_grid(microenvironment.mesh);
	initial.spacing = {microenvironment.mesh.dx, microenvironment.mesh.dy, microenvironment.mesh.dz};
	initial.voxel_volume = microenvironment.mesh.dV;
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
	auto model = pack_resident_model(microenvironment, definitions, signals, settings, substrates, initial);
	auto seed_defaults = std::move(model.seed_defaults);
	bool store_custom = model.store_custom;

	const auto custom_width = initial.conserved_custom.size();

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
			const auto custom = pack_custom_cell_data(seed_custom);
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
					const auto custom = pack_custom_cell_data(seed_custom);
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
	prepared.seed_defaults = std::move(seed_defaults);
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

} // namespace PhysiCell
