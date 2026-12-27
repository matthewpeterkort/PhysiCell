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

#include "simulation/cell/model/cell_definitions.h"
#include "simulation/population/snapshot.h"
#include "simulation/population/setup_data.h"
#include "simulation/cell/model/signal_behavior.h"
#include "simulation/model/host_random.h"
#include "simulation/population/setup/resident_population.h"
#include "simulation/run/insertion_schedule.h"
#include "io/snapshot/snapshot.h"
#include "simulation/model/initial_tissue.h"
#include "simulation/population/setup/initial_rates.h"
#include "simulation/population/setup/plate_position.h"
#include "simulation/population/setup/initial_snapshot.h"
#include "simulation/population/setup/cell_measurements.h"
#include "simulation/cell/metabolism/setup/pack.h"
#include "simulation/intracellular/setup/network.h"
#include "simulation/intracellular/setup/layout.h"
#include "simulation/population/setup/packing.h"
#include "simulation/field/setup/pack.h"
#include "gpu/context.h"
#include "simulation/motion_grid.h"
#include "simulation/run/run_settings.h"
#include "io/snapshot/snapshot_paths.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <numeric>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <map>
#include <utility>

using namespace BioFVM;

namespace PhysiCell
{



static gpu_motion_grid pack_motion_grid(const Cartesian_Mesh& mesh, spatial_dimension dimension)
{
	gpu_motion_grid grid{};
	grid.dimension = dimension;
	grid.spacing[0] = mesh.dx;
	grid.spacing[1] = mesh.dy;
	grid.spacing[2] = mesh.dz;
	grid.extent[0] = static_cast<unsigned int>(mesh.x_coordinates.size());
	grid.extent[1] = static_cast<unsigned int>(mesh.y_coordinates.size());
	grid.extent[2] = static_cast<unsigned int>(mesh.z_coordinates.size());
	set_grid_frame(grid, mesh.bounding_box.data());
	return grid;
}

static unsigned int stencil_size(const gpu_motion_grid& grid)
{
    unsigned int size = 1;
    for (const auto extent : grid.extent)
    {
        // End voxels have one fewer neighbor on each axis.
        const auto width = 3ULL * extent - 2;
        if (width > std::numeric_limits<unsigned int>::max() / size)
            throw std::length_error("Resident mechanics stencil exceeds the CUDA voxel index range");
        size *= static_cast<unsigned int>(width);
    }
    return size;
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
	for (std::size_t slot = 0; slot < locations.size(); ++slot)
		membership.cells[next[locations[slot].mechanics_voxel]++] = static_cast<cell_slot>(slot);
	return membership;
}

static std::size_t checked_product(std::size_t a, std::size_t b, const char* description)
{
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::length_error(std::string(description) + " overflows size_t");
    return a * b;
}

static std::size_t checked_sum(std::size_t a, std::size_t b, const char* description)
{
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::length_error(std::string(description) + " overflows size_t");
    return a + b;
}

static resident_cell pack_initial_cell(Phenotype& phenotype, gpu_cell_id id, unsigned int type,
    const resident_type& resident_defaults, bool movable, bool active, bool outside, bool planar)
{
	resident_cell row{};
	row.phenotype = pack_phenotype_input(phenotype);
	row.id = id;
	row.type = type;
	row.volume.geometry_type = type;
	row.phase = resident_defaults.live_phase + phenotype.cycle.data.current_phase_index;
	row.death = -1;
	row.volume.radius = phenotype.geometry.radius;
	row.volume.rupture_volume = phenotype.volume.rupture_volume;
	row.elapsed = phenotype.cycle.data.elapsed_time_in_phase;
	row.kinematics.speed = phenotype.motility.migration_speed;
	row.adhesion.attachment_limit = phenotype.mechanics.maximum_number_of_attachments;
	row.volume.nuclei = 1;
	row.volume.cytoplasmic_target = phenotype.volume.target_solid_cytoplasmic;
	if (initial_targets_doubled(phenotype.cycle, phenotype.cycle.data.current_phase_index))
	{
		row.phenotype.target_nuclear *= real(2);
		row.volume.cytoplasmic_target *= real(2);
	}
	row.active = active;
	row.movable = movable;
	row.outside = outside;
	std::copy(phenotype.motility.motility_vector.begin(), phenotype.motility.motility_vector.end(), row.kinematics.motility);
	std::copy(phenotype.motility.migration_bias_direction.begin(),
	          phenotype.motility.migration_bias_direction.end(), row.kinematics.bias_direction);
	if (planar)
	{
		row.kinematics.bias_direction[2] = 0;
		row.kinematics.motility[2] = 0;
	}
	std::copy(phenotype.death.rates.begin(), phenotype.death.rates.end(), row.death_rates);
	return row;
}

static Initial_Override require_resident_initial_override(const Cell_Definition& definition, int behavior,
	std::string_view label, const Signal_Behavior& signals)
{
	if (behavior == initial_volume)
		return Initial_Override::stored_per_cell;
	const auto descriptor = signals.describe_behavior(behavior);
	if (descriptor.kind == Behavior_Kind::uptake && definition.phenotype.metabolism.uptake.contains(descriptor.target))
		throw std::invalid_argument("Cannot override linear uptake for a metabolic substrate: " + std::string(label));
	const auto support = descriptor.initial;
	if (support == Initial_Override::custom_scalar &&
		signals.custom_scalar_index(behavior) >= definition.custom_data.scalar_count())
		throw std::invalid_argument("Unsupported per-cell override for resident CUDA: " + std::string(label));
	if (support == Initial_Override::unsupported)
		throw std::invalid_argument("Unsupported per-cell override for resident CUDA: " + std::string(label));
	return support;
}

// Scalars precede vectors in every packed custom row. Fill gaps from the
// cell type so sparse CSV columns and later distributions share one buffer.
static void fill_custom_rows(Population_Setup& initial, std::size_t rows)
{
    auto& values = initial.custom_values;
    const auto width = initial.custom_data.conserved.size();
    if (values.empty())
        values.reserve(checked_product(initial.imports.types.capacity(), width, "Initial custom cell data size"));
    for (auto slot = values.size() / width; slot < rows; ++slot)
    {
        const auto first = initial.custom_data.defaults.begin() + initial.imports.types[slot] * width;
        values.insert(values.end(), first, first + width);
    }
}

static void finish_custom_rows(Population_Setup& initial, bool needs_values)
{
    const auto width = initial.custom_data.conserved.size();
    if (!width)
        return;
    // Only the last assignment to a scalar counts. Default-only models can
    // still share their values, even with repeated overrides in the input.
    for (std::size_t slot = 0; !needs_values && slot < initial.custom_values.size() / width; ++slot)
    {
        const auto first = initial.custom_data.defaults.begin() + initial.imports.types[slot] * width;
        if (!std::equal(first, first + width, initial.custom_values.begin() + slot * width))
        {
            needs_values = true;
            break;
        }
    }
    if (needs_values)
        fill_custom_rows(initial, initial.imports.size());
    else
    {
        initial.custom_values.clear();
        initial.custom_data.defaults.clear();
        initial.custom_data.conserved.clear();
    }
}

static void prepare_traction(spreading_parameters& spread, const plate_surface& surface,
                             const resident_type& type, const resident_rule_program& program)
{
    if (!spread.traction_min) return;
    if (!surface.enabled)
        throw std::invalid_argument("Traction requires plate_surface");
    const double sites = surface.ligand_sites_per_um2;
    const double support = surface.stiffness_kPa;
    const auto modulus = support / (1 + support / spread.cell_modulus_kPa);
    const auto occupied = sites / (sites + spread.ligand_half_per_um2);
    const auto stress = 1000 * modulus * spread.contractile_strain * occupied;
    const auto area = std::max(spread.target_area, spread.initial_area);
    if (!std::isfinite(stress) || stress * area > largest_real)
        throw std::invalid_argument("Invalid plate traction in selected precision");
    spread.traction_pN_per_um2 = real(stress);
    for (auto i = type.first_rule; i < type.last_rule; ++i)
    {
        const auto& entry = program.rules[i];
        if (entry.target.behavior != resident_behavior::contractile_strain) continue;
        const auto gain = 1000 * modulus * occupied;
        const auto peak = std::max({entry.rule.minimum, entry.rule.maximum, entry.rule.base});
        if (gain > largest_real || gain * peak * std::max(real(1), area) > largest_real)
            throw std::invalid_argument("contractile_strain rule exceeds supported plate traction");
        spread.traction_modulus_pN_per_um2 = real(gain);
    }
}

struct Prepared_Population
{
    Population_Setup initial{};
    std::vector<Phenotype> seed_defaults;
    cell_slot capacity = 0;
    bool initial_written = false;
};

static Prepared_Population prepare_population(Microenvironment& microenvironment,
    const Cell_Definitions& definitions, const Initial_Tissue& tissue, Host_Random& random, const Signal_Behavior& signals,
    const PhysiCell_Settings& settings, const Gpu_Runtime_Options& runtime_options,
    const std::string& initial_path,
    const std::string& resident_snapshot_mesh, double time, Snapshot_Format format, Insertion_Requirements insertions)
{
	if (!microenvironment.mesh.regular_mesh)
		throw std::invalid_argument("Resident CUDA cells require a regular mesh");
	const auto dimension = model_dimension(microenvironment.options.simulate_2D);
	const bool planar = is_planar(dimension);

	const auto& bounds = microenvironment.mesh.bounding_box;
    const auto full_depth = microenvironment.mesh.dz * microenvironment.mesh.z_coordinates.size();

	Prepared_Population prepared;
	auto& initial = prepared.initial;
	auto& slot_capacity = prepared.capacity;
	const unsigned int substrates = microenvironment.number_of_densities();
	if (!substrates || definitions.ordered.size() > std::numeric_limits<unsigned int>::max() / substrates ||
        microenvironment.number_of_voxels() > std::numeric_limits<std::size_t>::max() / sizeof(real) / substrates)
		throw std::invalid_argument("Unsupported field layout for resident cells");
	initial.motion.diffusion_grid = pack_motion_grid(microenvironment.mesh, dimension);
	initial.spacing = {real(microenvironment.mesh.dx), real(microenvironment.mesh.dy), real(microenvironment.mesh.dz)};
	initial.voxel_volume = microenvironment.mesh.dV;
	initial.track_internalized_substrates = microenvironment.options.track_internalized_substrates_in_each_agent;
	initial.seed = random.seed();
    initial.observation = {
        .snapshots = settings.enable_full_saves,
        .compact = settings.enable_full_saves && format == Snapshot_Format::compact,
        .phase_times = runtime_options.report_phase_times,
        .shared_counters = runtime_options.report_state,
    };
	initial.springs_enabled = !settings.disable_automated_spring_adhesions;
	const auto types = definitions.ordered.size();
	if (types && types - 1 > std::numeric_limits<decltype(resident_cell::type)>::max())
		throw std::invalid_argument("CUDA models support at most 65536 cell types");
	initial.track_lineage = settings.track_lineage;
	initial.metabolism = pack_metabolism(definitions, microenvironment, settings);
	initial.tracks_buffer = microenvironment.options.buffer.active;
	initial.buffer_initial_ph = real(microenvironment.options.buffer.initial_ph);
    initial.sheet = settings.sheet;
	auto model = pack_resident_model(microenvironment, definitions, signals, substrates, initial);
    pack_intracellular_chemistry(definitions, microenvironment, settings.time_units, settings.space_units, initial);
    if (settings.flux_columns)
    {
        if (format != Snapshot_Format::compact)
            throw std::invalid_argument("save.full_data.flux_columns requires compact snapshots");
        Flux_Projection(initial.chemistry.flux_names(), settings.flux_columns);
    }
    for (const auto& type : initial.types)
    {
        if (type.matrix_guidance > 0 && microenvironment.options.fibers.empty())
            throw std::invalid_argument("Contact guidance requires a matrix map");
        if (type.hypoxia.threshold > 0 && settings.time_units != "min")
            throw std::invalid_argument("Hypoxia response requires min units");
    }
    const auto on_plate = [](const auto& definition) {
        const auto& plate = definition->phenotype.plate;
        return plate.enabled || plate.spreading.target_area;
    };
    if (std::any_of(definitions.ordered.begin(), definitions.ordered.end(), on_plate) || !settings.plate_washes.empty())
    {
        if (!std::all_of(definitions.ordered.begin(), definitions.ordered.end(),
                         [](const auto& d) { return d->phenotype.plate.enabled; }))
            throw std::invalid_argument("Plate experiments require plate_attachment on all cell types");
        for (const auto& definition : definitions.ordered)
        {
            if (definition->phenotype.plate.initial_gap_um > full_depth)
                throw std::invalid_argument("Initial plate gap exceeds the medium depth");
            auto& plate = initial.plate.emplace_back(definition->phenotype.plate);
            if (plate.vertical != initial.plate.front().vertical)
                throw std::invalid_argument("Specify vertical_mobility on all cell types or omit it on all");
            prepare_traction(plate.spreading, settings.surface, initial.types[initial.plate.size() - 1], initial.rule_program);
        }
        if (settings.time_units != "min" || (settings.space_units != "micron" && settings.space_units != "um" &&
                                              settings.space_units != "µm"))
            throw std::invalid_argument("Plate attachment requires minutes and microns");
        if (!planar)
            throw std::invalid_argument("Plate clearance requires a planar mixed well");
    }
    if (settings.surface.enabled && std::none_of(initial.plate.begin(), initial.plate.end(),
                                                  [](const auto& p) { return p.spreading.traction_min > 0; }))
        throw std::invalid_argument("plate_surface requires a spreading traction consumer");
    if (initial.track_lineage &&
        (std::any_of(initial.interaction_rates.begin(), initial.interaction_rates.end(),
                     [](const auto& rate) { return rate.fusion > 0; }) ||
         std::any_of(initial.rule_program.rules.begin(), initial.rule_program.rules.end(),
                     [](const auto& rule) { return rule.target.behavior == resident_behavior::fusion; })))
        throw std::invalid_argument("Lineage tracking does not support cell fusion");
	auto seed_defaults = std::move(model.seed_defaults);
	const bool store_custom = model.store_custom;
	const bool division_enabled = resident_division_possible(initial);

	const bool linked = initial.linked_mechanics();
    initial.coating = settings.surface.coating;
    if (initial.sheet.enabled() && (runtime_options.devices != 1 || linked ||
        (!initial.plate.empty() && initial.plate.front().vertical)))
        throw std::invalid_argument("finite_voronoi requires one GPU, planar mechanics and no linked interactions");
	const double width = linked ? 30 : settings.gpu_mechanics_bin_width;
	const bool host_bins = width == 30;
	Cartesian_Mesh underlying_mesh;
	underlying_mesh.resize(bounds[0], bounds[3], bounds[1], bounds[4], bounds[2], bounds[5],
	                       width, width, planar ? full_depth : width);
	initial.motion.mechanics_grid = pack_motion_grid(underlying_mesh, dimension);
	initial.mechanics_voxels = underlying_mesh.voxel_count();
	if (host_bins)
		initial.stencil_size = stencil_size(initial.motion.mechanics_grid);

	const auto custom_width = initial.custom_data.conserved.size();

	const std::size_t per_type = tissue.cells_per_type;
	const auto generated = checked_product(per_type, types, "Initial resident CUDA population count");
	if (runtime_options.cell_capacity && generated > *runtime_options.cell_capacity)
		throw std::invalid_argument("Resident CUDA cell capacity must cover the initial population");
	if (generated > static_cast<std::size_t>(gpu_no_contact))
		throw std::invalid_argument("Initial resident CUDA population exceeds the slot range. "
		                            "Rebuild with SLOT_BITS=64 to support more than 32-bit slot counts.");

	initial.seed_types.reserve(types);
	for (unsigned int type = 0; type < types; ++type)
		initial.seed_types.push_back(pack_initial_cell(seed_defaults[type], 0, type, initial.types[type],
		    definitions.ordered[type]->is_movable, true, false, planar));
	initial.inserted_volume = insertions.measured_volume;
	if (insertions.count)
		initial.insertion_types = initial.seed_types;
	if (generated && !tissue.has_positions() && tissue.distributions.empty())
	{
		initial.generated_per_type = static_cast<cell_slot>(per_type);
		if (!store_custom)
		{
			initial.custom_data.defaults.clear();
			initial.custom_data.conserved.clear();
		}
	}
	else
	{
		if (host_bins)
			initial.voxel_reach.resize(initial.mechanics_voxels);
		auto& imports = initial.imports;
		const bool keep_orientation = initial.needs_orientation(division_enabled);
		// Generated positions and parameter distributions consume the same RNG.
		const bool keep_draws = keep_orientation || generated || !tissue.distributions.empty();
		const auto reserve_rows = [&](std::size_t rows) {
			const auto reserve_count = checked_sum(generated, rows, "Initial resident population reserve count");
			imports.types.reserve(reserve_count);
			if (keep_orientation)
				imports.orientations.reserve(reserve_count);
			initial.locations.reserve(reserve_count);
		};
		reserve_rows(0);
		using Behavior_Override = std::pair<int, double>;
		std::map<std::size_t, std::vector<Behavior_Override>> overrides;
		Initial_Rates rates;
		const auto grow_reach = [&](int voxel, const Phenotype& phenotype) {
			if (!host_bins)
				return;
			auto& reach = initial.voxel_reach[voxel];
			reach = std::max(reach, real(phenotype.geometry.radius * phenotype.mechanics.relative_maximum_adhesion_distance));
		};
		load_initial_tissue(tissue, definitions, microenvironment, random, signals, {
		    [&](Cell_Definition& definition, const std::array<double, 3>& position) {
			    const auto id = imports.size();
			    if (id >= static_cast<std::size_t>(gpu_no_contact))
				    throw std::invalid_argument("Initial resident CUDA population exceeds the slot range. "
				                                "Rebuild with SLOT_BITS=64 to support more than 32-bit slot counts.");
			    const auto type = definitions.declared_index(definition.type);
			    const auto& grid = initial.motion.diffusion_grid;
			    const auto point = model_cell_position(dimension, position);
			    gpu_cell_location location{};
			    for (int axis = 0; axis < 3; ++axis)
				    location.position[axis] = import_coordinate(point[axis], bounds.data(), grid, axis);
			    const auto& fluid = microenvironment.options.fluid;
			    location.diffusion_voxel = fluid.floor.wet_columns ?
			        plate_column(fluid, point[0], point[1], grid.frame, location.position) :
			        motion_voxel(grid, location.position);
			    location.mechanics_voxel = host_bins ? motion_voxel(initial.motion.mechanics_grid, location.position) : -1;
			    if (host_bins && location.mechanics_voxel < 0)
				    location.mechanics_voxel = underlying_mesh.nearest_voxel_index(point[0], point[1], point[2]);
			    if (keep_draws)
			    {
				    // Upstream draws a default orientation before the chosen definition.
				    random.uniform();
				    random.uniform();
				    const double theta = random.uniform() * 6.28318530717959;
				    const double z_draw = random.uniform();
				    if (keep_orientation)
				    {
					    const double z_orientation = planar ? 0.0 : 2.0 * z_draw - 1.0;
					    const double xy = std::sqrt(1.0 - z_orientation * z_orientation);
					    imports.orientations.push_back({{real(xy * std::cos(theta)), real(xy * std::sin(theta)), real(z_orientation)}});
				    }
			    }
			    grow_reach(location.mechanics_voxel, seed_defaults[type]);
			    imports.types.push_back(static_cast<resident_type_index>(type));
			    initial.locations.push_back(location);
		    },
		    [&] { return imports.size(); },
		    [&](std::size_t slot) { return definitions.ordered[imports.types[slot]]->type; },
		    [&](std::size_t slot, int behavior, double value, std::string_view label) {
			    auto& definition = *definitions.ordered[imports.types[slot]];
                if (behavior == initial_chemistry)
                {
                    append_measurement(initial.measurements, definition, slot, label, value);
                    return;
                }
                if (behavior == initial_motility_angle)
                {
                    if (!planar || !definition.phenotype.motility.is_motile ||
                        !(value >= 0 && value < 2 * std::numbers::pi))
                        throw std::invalid_argument("motility_angle_rad requires a motile 2D cell and an angle in [0, 2 pi)");
                    overrides[slot].emplace_back(behavior, value);
                    return;
                }
                if (behavior == initial_phase_index || behavior == initial_phase_elapsed)
                {
                    const auto phases = definition.phenotype.cycle.model().phases.size();
                    if (value < 0 || value > static_cast<double>(largest_real) ||
                        (behavior == initial_phase_index && (value >= phases || std::floor(value) != value)))
                        throw std::invalid_argument("Invalid initial cell CSV value for " + std::string(label));
                    overrides[slot].emplace_back(behavior, value);
                    return;
                }
                if (behavior == initial_volume)
                {
                    const auto& changes = overrides[slot];
                    if (std::any_of(changes.begin(), changes.end(),
                                    [](const auto& item) { return item.first == initial_volume; }))
                        throw std::invalid_argument("Multiple writers for initial cell volume");
                }
			    const auto support = require_resident_initial_override(
			        definition, behavior, label, signals);
			    if (support == Initial_Override::custom_scalar)
			    {
				    const auto scalar = signals.custom_scalar_index(behavior);
				    fill_custom_rows(initial, slot + 1);
				    initial.custom_values[slot * custom_width + scalar] = real(value);
			    }
			    else if (support == Initial_Override::interaction_rate)
			    {
				    if (!(value >= 0 && value <= std::numeric_limits<real>::max()))
					    throw std::invalid_argument("Expected a finite nonnegative per-cell value for " + std::string(label));
				    rates.set(initial, slot, interaction_target(signals.describe_behavior(behavior)),
				              real(value), real(signals.get_single_base_behavior(definition, behavior)));
			    }
			    else
				    overrides[slot].emplace_back(behavior, value);
		    },
		    reserve_rows,
		    [&](const Cell_Definition& definition, int behavior, std::string_view label) {
			    require_resident_initial_override(definition, behavior, label, signals);
		    }});
		finish_custom_rows(initial, store_custom);
		rates.pack(initial);
		if (!overrides.empty())
		{
			initial.cells.reserve(imports.size());
			for (std::size_t id = 0; id < imports.size(); ++id)
			{
				auto& row = initial.cells.emplace_back(initial.seed_types[imports.types[id]]);
				row.id = id;
				row.outside = initial.locations[id].diffusion_voxel < 0;
				row.active = !row.outside;
				row.movable &= !row.outside;
				if (keep_orientation)
					std::copy_n(imports.orientations[id].axes, 3, row.kinematics.orientation);
			}
			imports = {};
			initial.seed_types.clear();
		}

		Phenotype seed_phenotype;
		const auto apply_overrides = [&](const resident_cell& cell, const gpu_cell_location& location,
		    const std::vector<Behavior_Override>& changes) {
			seed_phenotype = seed_defaults[cell.type];
			bool movable = definitions.ordered[cell.type]->is_movable && !cell.outside;
            auto& cycle = seed_phenotype.cycle.data;
            for (const auto& [field, value] : changes)
                if (field == initial_phase_index)
                {
                    cycle.current_phase_index = static_cast<int>(value);
                    cycle.elapsed_time_in_phase = 0;
                }
			for (const auto& change : changes)
			{
                if (change.first == initial_phase_index || change.first == initial_motility_angle)
                    continue;
                if (change.first == initial_phase_elapsed)
                    cycle.elapsed_time_in_phase = change.second;
				else if (change.first == initial_volume)
				{
					auto& volume = seed_phenotype.volume;
					if (std::abs(volume.total - change.second) > 1e-16)
						volume.multiply_by_ratio(change.second / (volume.total + 1e-16));
					seed_phenotype.geometry.update(volume);
					grow_reach(location.mechanics_voxel, seed_phenotype);
				}
				else
					signals.set_initial_behavior(seed_phenotype, movable, change.first, change.second);
			}
            // The final migration speed includes any speed override, regardless of YAML key order.
            for (const auto& [field, angle] : changes)
                if (field == initial_motility_angle)
                {
                    auto& motion = seed_phenotype.motility;
                    const auto speed = motion.migration_speed;
                    motion.motility_vector = {speed * std::cos(angle), speed * std::sin(angle), 0};
                }
			return movable;
		};
        const auto measured = initial.measurements.size();
		for (const auto& entry : overrides)
		{
			const auto slot = entry.first;
			const auto movable = apply_overrides(initial.cells[slot], initial.locations[slot], entry.second);
			auto& row = initial.cells[slot];
			auto updated = pack_initial_cell(seed_phenotype, row.id, row.type, initial.types[row.type], movable,
			                                 row.active, row.outside, planar);
			const auto& exchange = seed_phenotype.secretion;
			const auto defaults = initial.substrates.begin() + row.type * substrates;
			bool changed = false;
			for (unsigned int s = 0; s < substrates; ++s)
			{
				const auto& base = defaults[s];
                const auto secretion = real(exchange.secretion_rates[s]);
                if (secretion != base.secretion)
                    initial.measurements.push_back({static_cast<cell_slot>(slot), measured_quantity::secretion, s, secretion});
				changed |= real(exchange.uptake_rates[s]) != base.uptake ||
				           real(exchange.saturation_densities[s]) != base.saturation ||
				           real(exchange.net_export_rates[s]) != base.export_rate;
			}
			if (changed)
			{
				const auto profile = initial.substrates.size() / substrates;
				if (profile >= std::numeric_limits<unsigned int>::max())
					throw std::length_error("Too many per-cell substrate profiles");
				if (initial.substrate_indices.empty()) initial.substrate_indices.resize(initial.cells.size());
				initial.substrate_indices[slot] = static_cast<unsigned int>(profile + 1);
				for (unsigned int s = 0; s < substrates; ++s)
					initial.substrates.push_back({real(exchange.uptake_rates[s]), real(exchange.saturation_densities[s]),
					                              real(exchange.net_export_rates[s]), real(exchange.secretion_rates[s])});
			}
			const auto& affinities = seed_phenotype.mechanics.cell_adhesion_affinities;
			const auto affinity_defaults = initial.affinities.begin() + row.type * types;
			if (!std::equal(affinities.begin(), affinities.end(), affinity_defaults,
			                [](double value, real base) { return real(value) == base; }))
			{
				const auto profile = initial.affinities.size() / types;
				if (profile >= std::numeric_limits<unsigned int>::max())
					throw std::length_error("Too many per-cell adhesion affinity profiles");
				updated.adhesion.affinity_profile = static_cast<unsigned int>(profile + 1);
				initial.affinities.insert(initial.affinities.end(), affinities.begin(), affinities.end());
			}
			if (initial.springs_enabled)
				initial.spring_degree = std::max(initial.spring_degree, updated.adhesion.attachment_limit);
			std::copy_n(row.kinematics.orientation, 3, updated.kinematics.orientation);
			row = updated;
		}
        if (initial.measurements.size() != measured)
            std::stable_sort(initial.measurements.begin(), initial.measurements.end(),
                             [](const auto& a, const auto& b) { return a.row < b.row; });
        for (std::size_t i = 0; i < initial.measurements.size();)
        {
            const auto begin = i;
            const auto slot = initial.measurements[begin].row;
            const auto& cell = imports.empty() ? initial.cells[slot] : initial.seed_types[imports.types[slot]];
            while (i < initial.measurements.size() && initial.measurements[i].row == slot)
                ++i;
            validate_measurements(std::span(initial.measurements).subspan(begin, i - begin),
                                  *definitions.ordered[cell.type], cell.phase - initial.types[cell.type].live_phase,
                                  full_depth);
        }
		if (initial.linked_mechanics())
		{
			if (!host_bins)
			{
				underlying_mesh.resize(bounds[0], bounds[3], bounds[1], bounds[4], bounds[2], bounds[5],
				                      30, 30, planar ? full_depth : 30);
				initial.motion.mechanics_grid = pack_motion_grid(underlying_mesh, dimension);
				initial.mechanics_voxels = underlying_mesh.voxel_count();
				initial.stencil_size = stencil_size(initial.motion.mechanics_grid);
				initial.voxel_reach.assign(initial.mechanics_voxels, real(0));
				for (std::size_t slot = 0; slot < initial.locations.size(); ++slot)
				{
					auto& location = initial.locations[slot];
					location.mechanics_voxel = motion_voxel(initial.motion.mechanics_grid, location.position);
					if (location.mechanics_voxel < 0)
					{
						const auto& frame = initial.motion.mechanics_grid.frame;
						location.mechanics_voxel = underlying_mesh.nearest_voxel_index(
						    frame.world(location.position[0], 0), frame.world(location.position[1], 1),
						    frame.world(location.position[2], 2));
					}
					const auto& cell = imports.empty() ? initial.cells[slot] : initial.seed_types[imports.types[slot]];
					auto& reach = initial.voxel_reach[location.mechanics_voxel];
					reach = std::max(reach, cell.volume.radius * initial.types[cell.type].relative_reach);
				}
			}
			initial.membership = pack_mechanics_membership(underlying_mesh.voxel_count(), initial.locations);
		}
		if (!initial_path.empty() && !overrides.empty())
		{
			resident_snapshot snapshot;
			snapshot.records.frame = initial.motion.diffusion_grid.frame;
			snapshot.metabolism.columns = initial.metabolism.columns;
			snapshot.records.cells.swap(initial.cells);
			snapshot.records.locations.swap(initial.locations);
			snapshot.custom_data.values.swap(initial.custom_values);
			project_initial_snapshot_readouts(snapshot, initial);
			const auto initial_phenotype = [&](std::size_t slot) -> Phenotype* {
				const auto changes = overrides.find(slot);
				if (changes == overrides.end())
					return &seed_defaults[snapshot.records.cells[slot].type];
				// The exporter uses the original CSV/distribution values for fields shared on the device.
				apply_overrides(snapshot.records.cells[slot], snapshot.records.locations[slot], changes->second);
				return &seed_phenotype;
			};
			save_snapshot(initial_path, resident_snapshot_mesh, microenvironment, definitions, time, snapshot,
			              initial.types, format, initial_phenotype, microenvironment.initial_concentrations(),
			              settings.flux_columns);
			snapshot.records.cells.swap(initial.cells);
			snapshot.records.locations.swap(initial.locations);
			snapshot.custom_data.values.swap(initial.custom_values);
			snapshot.rule_state.values.swap(initial.initial_rates);
			prepared.initial_written = true;
		}
	}
	if (initial.attacks_enabled)
		initial.spring_degree = std::max(initial.spring_degree, 16u);
    if (initial.sheet.enabled() && initial.stencil_size)
        throw std::invalid_argument("finite_voronoi cannot use ordered mechanics bins");
	if (initial.spring_degree && settings.gpu_spring_degree)
	{
		if (*settings.gpu_spring_degree < initial.spring_degree)
			throw std::invalid_argument("options.gpu_spring_degree is smaller than the model requires");
		initial.spring_degree = *settings.gpu_spring_degree;
	}
	const auto count = initial.generated_per_type ? generated : initial.locations.size();
	std::size_t capacity;
	if (runtime_options.cell_capacity)
		capacity = *runtime_options.cell_capacity;
	else
	{
		const auto seeded = checked_sum(count, insertions.count, "Initial and scheduled cell count");
		const auto headroom = division_enabled ? seeded / 2 : 0;
		capacity = std::max<std::size_t>(64, checked_sum(seeded, headroom, "Resident CUDA capacity headroom"));
	}
	if (capacity < count || capacity == 0)
		throw std::invalid_argument("Resident CUDA cell capacity must cover the initial population");
	if (capacity > static_cast<std::size_t>(gpu_no_contact))
		throw std::invalid_argument("Resident CUDA slot capacity exceeds the slot range. "
		                            "Rebuild with SLOT_BITS=64 to support more than 32-bit slot counts.");
	constexpr auto max_blocks = std::numeric_limits<int>::max();
	if (capacity > std::size_t{max_blocks} * resident_threads_per_block)
		throw std::invalid_argument("Resident capacity exceeds the CUDA grid x dimension");
	if (settings.enable_full_saves && capacity > std::numeric_limits<std::int32_t>::max())
		throw std::invalid_argument("MAT v4 snapshots require at most 2147483647 cell slots. "
		                            "Use --snapshots off for larger populations.");
	if (runtime_options.host_volume_slots > capacity)
		throw std::invalid_argument("Host volume slots cannot exceed the resident slot capacity");
	initial.host_volume_slots = static_cast<cell_slot>(runtime_options.host_volume_slots);
	initial.host_columns = runtime_options.host_columns;
	if constexpr (sizeof(cell_slot) > sizeof(unsigned int))
	{
		std::clog << "Wide cell slots use larger indexes and may reduce performance.\n";
		if (runtime_options.devices > 1 && sizeof(real) == 4)
			std::clog << "Multi-GPU FP32 uses indirect slot reads for wide indexes. Peer traffic may increase.\n";
	}
	slot_capacity = static_cast<cell_slot>(capacity);
	prepared.seed_defaults = std::move(seed_defaults);
	return prepared;
}

void validate_population(Microenvironment& field, const Cell_Definitions& definitions,
                         const Initial_Tissue& tissue, Host_Random& random, const Signal_Behavior& signals,
                         const PhysiCell_Settings& settings, const Gpu_Runtime_Options& runtime_options,
                         Snapshot_Format format, Insertion_Requirements insertions)
{
    // An empty initial path keeps CSV overrides in memory, even for models with saves enabled.
    const auto prepared = prepare_population(field, definitions, tissue, random, signals, settings, runtime_options,
                                             {}, {}, 0.0, format, insertions);
    if (!prepared.initial.chemistry.profiles.empty())
        Chemistry_Layout(prepared.initial.chemistry).report(std::cout, prepared.capacity);
}

Resident_Population::Resident_Population(Microenvironment& field, const Cell_Definitions& definitions,
                                         const Initial_Tissue& tissue, Host_Random& random,
                                         const Signal_Behavior& signals, const PhysiCell_Settings& settings,
                                         const Gpu_Runtime_Options& runtime_options, const std::string& initial_path,
                                         double time, Snapshot_Format format, Async_Snapshot_Writer& writer,
                                         Insertion_Requirements insertions)
    : resident_snapshot_mesh(snapshot_paths::path((std::filesystem::path(settings.folder) / snapshot_paths::initial).string(),
                             snapshot_paths::File::mesh)), snapshot_format(format), microenvironment(field),
      definitions(definitions), steps(settings.time_steps)
{
	const auto started = std::chrono::steady_clock::now();
	// Level Zero discovery can close descriptors reused by the import thread
	// for the initial snapshot. Complete discovery before starting that thread.
	const bool parallel_import = tissue.has_positions();
	if (parallel_import)
		initialize_execution();
	// Parsing imports and allocating the device field only read the initial field.
	// Keep that field available until any inline initial snapshot has finished.
	double host_seconds = 0.0;
	auto population = std::async(parallel_import ? std::launch::async : std::launch::deferred, [&] {
		const auto begin = std::chrono::steady_clock::now();
		auto model = prepare_population(field, definitions, tissue, random, signals, settings, runtime_options,
		                                initial_path, resident_snapshot_mesh, time, format, insertions);
		host_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
		return model;
	});
	resident_field = prepare_device_field(microenvironment, steps.diffusion, runtime_options.devices);
	const auto field_ready = std::chrono::steady_clock::now();
	auto [initial, seed_defaults, capacity, initial_written] = population.get();
	if (initial.metabolism.support_footprint && runtime_options.devices > 1)
		throw std::invalid_argument("Metabolism support_footprint currently requires a single CUDA device");
	auto initial_field = microenvironment.take_initial_concentrations();
	const auto upload = std::chrono::steady_clock::now();
	resident_cells = make_resident_cells(*resident_field, initial, capacity);
	if (runtime_options.report_phase_times)
	{
		const auto cells_ready = std::chrono::steady_clock::now();
		std::clog << "Phase wall time host_model " << host_seconds << " s\n"
		          << "Phase wall time cuda_field "
		          << std::chrono::duration<double>(field_ready - started).count() << " s\n"
		          << "Phase wall time cuda_cells "
		          << std::chrono::duration<double>(cells_ready - upload).count() << " s\n";
	}
	if (!initial_written && !initial_path.empty())
	{
		resident_snapshot snapshot;
		if (initial.generated_per_type)
		{
			snapshot.records.frame = initial.motion.diffusion_grid.frame;
			capture_snapshot_cells(*resident_cells, snapshot, initial_path, initial.types);
		}
		else
			snapshot = take_imported_initial_snapshot(initial);
		writer.enqueue(initial_path, resident_snapshot_mesh, microenvironment, definitions, time,
		               std::move(snapshot), initial.types, format, std::move(seed_defaults), std::move(initial_field));
	}
	if (initial.observation.snapshots)
		resident_snapshot_types = std::move(initial.types);
}

} // namespace PhysiCell
