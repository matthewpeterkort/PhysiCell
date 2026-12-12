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
 
#include <algorithm>
#include <array>
#include <sstream>

#include <charconv>
#include <stdexcept>
#include <string_view>
#include "settings.h"

using namespace BioFVM; 

namespace PhysiCell
{

BioFVM::mechanics_work_mode parse_mechanics_work(std::string_view value, std::string_view option)
{
    using enum BioFVM::mechanics_work_mode;
    if (value == "dense")
        return dense;
    if (value == "spatial")
        return spatial;
    if (value == "slab")
        return slab;
    throw std::invalid_argument(std::string(option) + " must be dense, spatial, or slab");
}
	
static bool configure_microenvironment(Config_Node root, Microenvironment& microenvironment);

void configure_run(Config_Node root, PhysiCell_Settings& settings, User_Parameters& parameters,
                   BioFVM::Microenvironment& field, Host_Random& random,
                   const std::optional<std::string>& output_directory,
                   std::optional<bool> snapshots)
{
    settings.read_config(root, field.options, random);
    if (output_directory)
        settings.folder = *output_directory;
    if (snapshots)
        settings.enable_full_saves = *snapshots;
	if (!configure_microenvironment(root, field))
		throw std::invalid_argument("Model configuration requires microenvironment_setup");
	parameters.read_config(root);
    const auto positive = [](double value) { return std::isfinite(value) && value > 0; };
    if (!positive(settings.time_steps.diffusion) ||
        !positive(settings.time_steps.mechanics) ||
        !positive(settings.time_steps.phenotype) ||
        !std::isfinite(settings.max_time) || settings.max_time < 0 ||
        (settings.enable_full_saves && !positive(settings.full_save_interval)))
        throw std::invalid_argument("Invalid simulation time, step, or snapshot interval");
}

PhysiCell_Settings::PhysiCell_Settings()
{
	// units 
	time_units = "min"; 
	space_units = "micron"; 
	
	// save options
	folder = "."; 
	max_time = 60*24*45;   

	full_save_interval = 60;
	enable_full_saves = false;

	rules_enabled = false; 
	rules_protocol = "Cell Behavior Hypothesis Grammar (CBHG)"; 
	rules_protocol_version = "1.0"; 
	 
	return; 
}
 	
void PhysiCell_Settings::read_config(Config_Node root, Microenvironment_Options& field_options, Host_Random& random)
{
	Config_Node node;
	
	// overall options 
	
	node = root.require("overall");

	max_time = node.require("max_time").as_double();
	time_units = node.get("time_units").as_string() ;
	space_units = node.get("space_units").as_string() ;
	
	// check to see if dt is specified in overall options
	// if so, set from YAML
	
	Config_Node search_result;
	search_result = node.get("dt_diffusion");
	if( search_result )
	{ time_steps.diffusion = search_result.as_double(); }

	search_result = node.get("dt_mechanics");
	if( search_result )
	{ time_steps.mechanics = search_result.as_double(); }

	search_result = node.get("dt_phenotype");
	if( search_result )
	{ time_steps.phenotype = search_result.as_double(); }

	

	
	// save options 
	
	node = root.get("save");
	
	folder = node.get("folder").as_string("output");
	
	if (auto full_data = node.get("full_data"))
	{
		full_save_interval = full_data.get("interval").as_double(full_save_interval);
		enable_full_saves = full_data.get("enable").as_bool();
	}

	// legacy and other options 
	
	Config_Node node_options;
	
	node_options = root.get("options");
    gpu_mechanics_work = parse_mechanics_work(
        node_options.get("gpu_mechanics_work").as_string("spatial"), "options.gpu_mechanics_work");
	if (node_options)
	{
		bool settings;

		if (node_options.get("legacy_random_points_on_sphere_in_divide").as_bool())
			throw std::invalid_argument(
			    "Legacy random division orientation is unsupported in resident CUDA mode");

		settings = node_options.get("disable_automated_spring_adhesions").as_bool();
		if (settings)
		{
			std::cout << "Disabling automated spring adhesions and detachments!" << std::endl;
			disable_automated_spring_adhesions = true;
		}

		Config_Node random_seed_node = node_options.get("random_seed");
		std::string random_seed = ""; // default is system clock, even if this element is not present
		if (random_seed_node)
		{ random_seed = random_seed_node.as_string(); }

		if (random_seed == "" || random_seed == "random" || random_seed == "system_clock")
		{
			std::cout << "Using system clock for random seed" << std::endl;
			random.set_seed(std::chrono::system_clock::now().time_since_epoch().count());
		}
		else
		{
			unsigned int seed{};
			const auto [end, error] =
			    std::from_chars(random_seed.data(), random_seed.data() + random_seed.size(), seed);
			if (error != std::errc{} || end != random_seed.data() + random_seed.size())
				throw std::invalid_argument("options.random_seed must be a nonnegative integer or random");
			random.set_seed(seed);
		}

		// other options can go here, eventually
	}

	// domain options 
	
	node = root.require("domain");

	double xmin = node.require("x_min").as_double();
	double xmax = node.require("x_max").as_double();
	double ymin = node.require("y_min").as_double();
	double ymax = node.require("y_max").as_double();
	double zmin = node.require("z_min").as_double();
	double zmax = node.require("z_max").as_double();
	double dx = node.require("dx").as_double();
	double dy = node.require("dy").as_double();
	double dz = node.require("dz").as_double();
	
	field_options.simulate_2D = node.get("use_2D").as_bool();

	if( field_options.simulate_2D == true )
	{
		zmin = -0.5 * dz; 
		zmax = 0.5 * dz; 
	}			
	if (dx <= 0 || dy <= 0 || dz <= 0 || xmax <= xmin || ymax <= ymin || zmax <= zmin)
		throw std::invalid_argument(
		    "Domain spacing must be positive and each maximum must exceed its minimum");

	field_options.X_range = {xmin, xmax};
	field_options.Y_range = {ymin, ymax};
	field_options.Z_range = {zmin, zmax};

	field_options.dx = dx;
	field_options.dy = dy;
	field_options.dz = dz;



	// random seed options 
	
	return; 
}

/* parameters functions */ 

static bool configure_microenvironment(Config_Node root, Microenvironment& field)
{
    const auto model = root.get("microenvironment_setup");
    if (!model)
        return false;

    auto& options = field.options;
    const auto substrates = model.get("substrates").items();
    if (substrates.empty())
        throw std::invalid_argument("microenvironment_setup.substrates must contain at least one substrate");

    constexpr std::array<std::string_view, 6> faces{"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"};
    bool any_default_boundary = false;
    bool any_fixed_face = false;
    options.initial_condition_vector.clear();
    for (const auto substrate : substrates)
    {
        const auto name = substrate.get("name").as_string();
        const auto units = substrate.get("units").as_string();
        if (options.initial_condition_vector.empty())
            field.set_density(0, name, units);
        else
            field.add_density(name, units);
        const auto physical = substrate.get("physical_parameter_set");
        field.diffusion_coefficients.back() = physical.get("diffusion_coefficient").as_double();
        field.decay_rates.back() = physical.get("decay_rate").as_double();
        options.initial_condition_vector.push_back(substrate.get("initial_condition").as_double());

        const bool default_boundary = substrate.get("Dirichlet_boundary_condition").get("enabled").as_bool();
        any_default_boundary |= default_boundary;
        bool all_faces = default_boundary;
        std::array<bool, faces.size()> enabled;
        enabled.fill(default_boundary);
        for (const auto override : substrate.get("Dirichlet_options").items())
        {
            const std::string_view id = override.get("ID").as_string();
            const bool value = override.get("enabled").as_bool();
            for (std::size_t face = 0; face < faces.size(); ++face)
                if (id.find(faces[face]) != std::string_view::npos)
                {
                    enabled[face] = value;
                    all_faces &= value;
                }
        }
        const auto end_face = options.simulate_2D ? enabled.begin() + 4 : enabled.end();
        any_fixed_face |= all_faces || std::any_of(enabled.begin(), end_face, [](bool value) { return value; });
    }

    const auto field_options = model.get("options");
    options.fixed_boundaries = (any_default_boundary && any_fixed_face) ||
        field_options.get("dirichlet_nodes").get("enabled").as_bool();
    options.track_internalized_substrates_in_each_agent =
        field_options.get("track_internalized_substrates_in_each_agent").as_bool();

    const auto initial = field_options.get("initial_condition");
    if (initial.get("enabled").as_bool())
    {
        const std::string_view format = initial.get("type").as_string();
        if (format != "matlab" && format != "csv" && format != "CSV")
            throw std::invalid_argument("Unsupported initial field format " + std::string(format));
        options.initial_field_file = BioFVM::Initial_Field_File{
            format == "matlab" ? BioFVM::Initial_Field_Format::matlab : BioFVM::Initial_Field_Format::csv,
            initial.get("filename").as_string()
        };
    }
    return true;
}

}
