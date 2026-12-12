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

namespace PhysiCell{
	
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
        settings.omp_num_threads < 1 ||
        (settings.enable_full_saves && !positive(settings.full_save_interval)))
        throw std::invalid_argument("Invalid simulation time, step, thread count, or snapshot interval");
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

	// parallel options 
	
	omp_num_threads = 4; 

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

	// parallel options 

	node = root.get("parallel");
	omp_num_threads = node.get("omp_num_threads").as_int(omp_num_threads);
	

	
	// legacy and other options 
	
	Config_Node node_options;
	
	node_options = root.get("options");
	gpu_mechanics_work = node_options.get("gpu_mechanics_work").as_string("spatial");
	if (gpu_mechanics_work != "dense" && gpu_mechanics_work != "spatial" && gpu_mechanics_work != "slab")
		throw std::invalid_argument("options.gpu_mechanics_work must be dense, spatial, or slab");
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

template <class T>
Parameter<T>::Parameter()
{
	name = "unnamed"; 
	units= "none"; 
/*	
	T* pT; 
	pT = new T; 
	value = *pT; 
*/
	value = (T) 0;
//	value = 1-1; 
	return; 
}

template <> Parameter<std::string>::Parameter()
{
	name = "unnamed"; 
	units= "none"; 
	value = "none";
	return; 
}

template <class T>
Parameter<T>::Parameter( std::string my_name )
{
	name = my_name; 
	units = "dimensionless"; 
/*
	T* pT; 
	pT = new T; 
	value = *pT; 
*/
	value = (T) 0; 
	return; 
}

template <> Parameter<std::string>::Parameter( std::string my_name )
{
	name = my_name;  
	units= "none"; 
	value = "none";
	return; 
}

template <class T>
void Parameter<T>::operator=( T& rhs )
{
	value = rhs; 
	return; 
} 

template <class T>
void Parameter<T>::operator=( T rhs )
{
	value = rhs; 
	return; 
} 

template <class T>
void Parameter<T>::operator=( Parameter& p )
{
	name = p.name; 
	units = p.units; 
	value = p.value; 
	return; 
} 

template <class T>
std::ostream& operator<<(std::ostream& os, const Parameter<T>& param)
{
	os << param.name << ": " << param.value << " [" << param.units << "]"; 
	return os; 
}

template <class T>
int Parameters<T>::size( void ) const
{ return parameters.size(); } 

template <class T>
T& Parameters<T>::operator()( int i )
{
	return parameters[i].value; 
}

template <class T>
T& Parameters<T>::operator()( std::string str )
{
	return (*this)[std::move(str)].value;
}

template <class T>
Parameter<T>& Parameters<T>::operator[]( int i )
{
	return parameters[i]; 
}

template <class T>
Parameter<T>& Parameters<T>::operator[]( std::string str )
{
	const auto found = name_to_index_map.find(str);
	if (found == name_to_index_map.end())
		throw std::invalid_argument("Unknown parameter " + str);
	return parameters[found->second];
}


template <class T>
int Parameters<T>::find_index( std::string search_name )
{
	auto out = name_to_index_map.find( search_name ); 
	if( out != name_to_index_map.end() )
	{ return out->second; }
	return -1; 
	// return name_to_index_map[ search_name ]; 
}


template <class T>
std::ostream& operator<<( std::ostream& os , const Parameters<T>& params )
{
	for( int i=0; i < params.parameters.size() ; i++ )
	{
		os <<  params.parameters[i] << std::endl; 
	}
	return os; 
}

template <class T>
Parameters<T>::Parameters()
{
	parameters.resize( 0 ); 
	name_to_index_map.clear(); 
	return; 
}

template <class T>
void Parameters<T>::add_parameter( std::string my_name )
{
	// this function is not currently (2024-06-03) called in the code, so these defaults largely do not matter; very unlikely others are directly calling this function, let alone this implementation
	T my_value = T(); // for {int, double, bool, string} this will be {0, 0.0, false, ""} (this would technically change the behavior for strings since it is hardcoded above to default to "none", but nobody should rely on the default value of a string being "none")
	return add_parameter( my_name , my_value );
}

template <class T>
void Parameters<T>::add_parameter( std::string my_name , T my_value )
{
	// this function is not currently (2024-06-03) called in the code, so these defaults largely do not matter; very unlikely others are directly calling this function, let alone this implementation
	std::string my_units = "dimensionless"; // technically this would change the behavior for strings since it is hardcoded above to default to "none", but nobody should be using units on strings; also, if the xml does not have units, then "dimensionless" is used even for strings
	return add_parameter( my_name , my_value , my_units );
}

template <class T>
void Parameters<T>::add_parameter( std::string my_name , T my_value , std::string my_units )
{
    Parameter<T> parameter;
    parameter.name = std::move(my_name);
    parameter.value = std::move(my_value);
    parameter.units = std::move(my_units);
    add_parameter(std::move(parameter));
}

template <class T>
void Parameters<T>::add_parameter( Parameter<T> param )
{
	assert_not_exists(param.name);

	int n = parameters.size(); 
	parameters.push_back( param); 
	name_to_index_map[ param.name ] = n; 
	return; 
}

template <class T>
void Parameters<T>::assert_not_exists( std::string search_name )
{
	if( find_index( search_name ) == -1 )
	{ return; }

	std::ostringstream message;
	message << "ERROR: Parameter " << search_name
	          << " already exists. Make sure all parameters (of a given type) have unique names.";
	throw std::invalid_argument(message.str());
}

std::ostream& operator<<( std::ostream& os , const User_Parameters up )
{
	os << "Bool parameters:: " << std::endl << up.bools << std::endl; 
	os << "Int parameters:: " << std::endl << up.ints << std::endl; 
	os << "Double parameters:: " << std::endl << up.doubles << std::endl; 
	os << "String parameters:: " << std::endl << up.strings << std::endl; 
	return os; 
}

void User_Parameters::read_config(Config_Node root)
{
	for (const auto& [name, node1] : root.get("user_parameters").members())
	{
		std::string units = node1.get( "units" ).as_string();
		if( units == "" )
		{ units = "dimensionless"; } 
		
		std::string type = node1.get( "type" ).as_string();

		if (type == "bool")
		{
			bool value = node1.get("value").as_bool();
			bools.add_parameter(name, value, units);
		}
		else if (type == "int")
		{
			int value = node1.get("value").as_int();
			ints.add_parameter(name, value, units);
		}
		else if (type == "double")
		{
			double value = node1.get("value").as_double();
			doubles.add_parameter(name, value, units);
		}
		else if (type == "string")
		{
			std::string value = node1.get("value").as_string();
			strings.add_parameter(name, value, units);
		}
		else // default if no type specified
		{
			double value = node1.get("value").as_double();
			doubles.add_parameter(name, value, units);
		}


	}
	
	std::cout << "User parameters in YAML config file: " << std::endl;
	std::cout << *this << std::endl; 
	
	return; 
}

// need this so that the template gets filled and compiled prior to linking 
template class Parameter<bool>;
template class Parameter<int>;
template class Parameter<double>;
template class Parameter<std::string>;
 
template class Parameters<bool>;
template class Parameters<int>;
template class Parameters<double>;
template class Parameters<std::string>;


template std::ostream& operator<<(std::ostream& os, const Parameter<bool>& param);
template std::ostream& operator<<(std::ostream& os, const Parameter<int>& param);
template std::ostream& operator<<(std::ostream& os, const Parameter<double>& param);
template std::ostream& operator<<(std::ostream& os, const Parameter<std::string>& param);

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
