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

#include <sstream>

#include <filesystem>
#include <stdexcept>
#include "initial_tissue.h"
#include <fstream>

namespace PhysiCell{

// square fills 

static void load_cells_csv(const std::string& filename, const Signal_Behavior& signals,
                           const Cell_Definitions& definitions, const Initial_Cell_Loader& loader);

static void load_cells_csv_v1(const std::string& filename, const Cell_Definitions& definitions, const Initial_Cell_Loader& loader)
{
	std::ifstream file( filename, std::ios::in );
	if( !file )
	{ 
		std::ostringstream message;
		message << "Error: " << filename << " not found during cell loading. Quitting.";
		throw std::invalid_argument(message.str());
	}
	else
	{
		std::cout << "Loading cells from simple (v1) CSV file " << filename << " ... " << std::endl; 
	}

	std::string line;
	while (std::getline(file, line))
	{
		std::vector<double> data;
		csv_to_vector( line.c_str() , data ); 

		if( data.size() != 4 )
		{
			std::ostringstream message;
			message << "Error! Importing cells from a CSV file expects each row to be x,y,z,typeID.";
			throw std::invalid_argument(message.str());
		}

		std::vector<double> position = { data[0] , data[1] , data[2] };

		int my_type = (int) data[3]; 
		Cell_Definition* pCD = find_cell_definition(definitions, my_type);
		if( pCD != NULL )
		{

			loader.append(*pCD, {{data[0], data[1], data[2]}});
		}
		else
		{
			std::cout << "Warning! No cell definition found for index " << my_type << "!" << std::endl
			<< "\tIgnoring cell in " << filename << " at position " << position << std::endl; 
		}

	}

	file.close(); 	
}

Initial_Tissue configure_initial_tissue(Config_Node root, User_Parameters& parameters)
{
	Initial_Tissue tissue;
	tissue.cells_per_type = std::max(parameters.ints("number_of_cells"), 0);
	const auto positions = root.get("initial_conditions").get("cell_positions");
	if (positions.get("enabled").as_bool())
	{
		const std::string_view type = positions.get("type").as_string("csv");
		if (type != "csv" && type != "CSV")
			throw std::invalid_argument("Cell positions require CSV");
		const std::filesystem::path filename = positions.get("filename").as_string();
		if (filename.empty())
			throw std::invalid_argument("Enabled cell_positions requires a filename");
		const std::filesystem::path folder = positions.get("folder").as_string();
		tissue.positions = (folder / filename).string();
	}
	for (const auto type : root.get("cell_definitions").items())
	{
		const auto group = type.get("initial_parameter_distributions");
		if (!group || !group.get("enabled").as_bool(true))
			continue;
		for (const auto distribution : group.get("distributions").items())
		{
			if (!distribution.get("enabled").as_bool(true))
				continue;
			auto& value = tissue.distributions.emplace_back();
			value.cell_type = type.get("name").as_string();
			value.behavior = distribution.get("behavior").as_string();
			const std::string_view kind = distribution.get("type").as_string();
			if (kind == "Uniform") value.kind = Distribution_Kind::uniform;
			else if (kind == "LogUniform") value.kind = Distribution_Kind::log_uniform;
			else if (kind == "Normal") value.kind = Distribution_Kind::normal;
			else if (kind == "LogNormal") value.kind = Distribution_Kind::log_normal;
			else if (kind == "Log10Normal") value.kind = Distribution_Kind::log10_normal;
			else throw std::invalid_argument("Unknown initial parameter distribution " + std::string(kind));
			if (value.behavior.empty())
				throw std::invalid_argument("An initial parameter distribution requires a behavior");
			value.check_base = distribution.get("check_base").as_bool(true);
			value.min = distribution.get("min").as_double();
			value.max = distribution.get("max").as_double();
			value.mu = distribution.get("mu").as_double();
			value.sigma = distribution.get("sigma").as_double();
			if (const auto lower = distribution.get("lower_bound"))
				value.lower = lower.as_double();
			if (const auto upper = distribution.get("upper_bound"))
				value.upper = upper.as_double();
		}
	}
	return tissue;
}

static void get_log_normal_bounds(const Initial_Distribution&, const std::string&, Cell_Definition*,
                                  double&, double&, double, bool);
static void print_drawing_expectations(double, double, double, double, int);

static void set_distributed_parameter(Cell_Definition *pCD, const Initial_Distribution& distribution,
    Host_Random& random, const Signal_Behavior& signals,
                         const Initial_Cell_Loader& loader)
{
	const auto& behavior = distribution.behavior;
	const auto count = loader.size();
	const int behavior_index = strcmpi(behavior, "volume") ? initial_volume : signals.find_behavior_index(behavior);
	if (behavior_index < 0 && !strcmpi(behavior, "volume"))
		throw std::invalid_argument("Unknown initial distribution behavior " + behavior);
	double base_value;
	if (strcmpi(behavior, "volume"))
	{
		base_value = pCD->phenotype.volume.total;
	}
	else
	{
		base_value = signals.get_single_base_behavior(*pCD, behavior);
	}
	const bool check_base = distribution.check_base;
	if (distribution.kind == Distribution_Kind::uniform)
	{
		double min = distribution.min;
		double max = distribution.max;
		if (check_base && (base_value < min || base_value > max))
		{
			std::ostringstream message;
			message << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
					  << "\tThis value is outside the range of the uniform distribution." << std::endl
					  << "\tmin = " << min << ", max = " << max << "." << std::endl
					  << "\tIf you want to allow the base value to be outside the range, set check_base to false.";
			throw std::invalid_argument(message.str());
		}
		double dv = max - min;
		if (dv < 0)
		{
			std::ostringstream message;
			message << "ERROR: The min and max values for " << behavior << " in " << pCD->name << " do not satisfy min <= max." << std::endl
					  << "\tmin = " << min << ", max = " << max;
			throw std::invalid_argument(message.str());
		}
		for (unsigned int i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val = min + dv * random.uniform();
			loader.set(i, behavior_index, val);
		}
	}
	else if (distribution.kind == Distribution_Kind::log_uniform)
	{
		double min = distribution.min;
		if (min <= 0)
		{
			std::ostringstream message;
			message << "ERROR: The log uniform distirbution must be defined on a positive interval." << std::endl
					  << "\tThe min value for " << behavior << " in " << pCD->name << " is " << min << std::endl
					  << "\tSet the min and max as the bounds on the value you want, not the bounds on the exponent." << std::endl
					  << "\tFor example, if you want a value between 0.1 and 10, set min=0.1 and max=10, not min=-1 and max=1.";
			throw std::invalid_argument(message.str());
		}
		double max = distribution.max;
		if (check_base && (base_value < min || base_value > max))
		{
			std::ostringstream message;
			message << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
					  << "\tThis value is outside the range of the loguniform distribution." << std::endl
					  << "\tmin = " << min << ", max = " << max << "." << std::endl
					  << "\tIf you want to allow the base value to be outside the range, set check_base to false.";
			throw std::invalid_argument(message.str());
		}
		min = log(min);
		max = log(max);
		double dv = max - min;
		if (dv < 0)
		{
			std::ostringstream message;
			message << "ERROR: The min and max values for " << behavior << " in " << pCD->name << " do not satisfy min <= max." << std::endl
					  << "\tmin = " << min << ", max = " << max;
			throw std::invalid_argument(message.str());
		}
		for (unsigned int i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val = exp(min + dv * random.uniform());
			loader.set(i, behavior_index, val);
		}
	}
	else if (distribution.kind == Distribution_Kind::normal)
	{
		double mu = distribution.mu;
		double sigma = distribution.sigma;
		double lb = -9e99;
		double ub = 9e99;
		if (distribution.lower)
		{ lb = *distribution.lower; }
		if (distribution.upper)
		{ ub = *distribution.upper; }
		if (lb > ub)
		{
			std::ostringstream message;
			message << "ERROR: The lower and upper bounds for " << behavior << " in " << pCD->name << " do not satisfy lb <= ub." << std::endl
					  << "\tlb = " << lb << ", ub = " << ub;
			throw std::invalid_argument(message.str());
		}
		if (check_base && (base_value < lb || base_value > ub))
		{
			std::ostringstream message;
			message << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
					  << "\tThis value is outside the range of the truncated normal distribution." << std::endl
					  << "\tExpecting values between " << lb << " and " << ub << "." << std::endl
					  << "\tIf you want to allow the base value to be outside the range, set check_base to false.";
			throw std::invalid_argument(message.str());
		}
		print_drawing_expectations(mu, sigma, lb, ub, count);
		for (unsigned int i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val=lb;
			while (val<=lb || val>=ub)
			{ val = random.normal(mu, sigma); }
			loader.set(i, behavior_index, val);
		}
	}
	else if (distribution.kind == Distribution_Kind::log_normal)
	{
		double mu = distribution.mu;
		double sigma = distribution.sigma;
		double lb = 0;
		double ub = 9e99;
		get_log_normal_bounds(distribution, behavior, pCD, lb, ub, base_value, check_base);
		print_drawing_expectations(mu, sigma, log(lb), log(ub), count);
		for (unsigned int i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val=lb;
			while (val<=lb || val>=ub)
			{ val = exp(random.normal(mu, sigma)); }
			loader.set(i, behavior_index, val);
		}
	}
	else if (distribution.kind == Distribution_Kind::log10_normal)
	{
		static double log10_ = log(10.0);
		double mu = distribution.mu;
		double sigma = distribution.sigma;
		double lb = -9e99;
		double ub = 9e99;
		get_log_normal_bounds(distribution, behavior, pCD, lb, ub, base_value, check_base);
		print_drawing_expectations(mu, sigma, log(lb), log(ub), count);
		for (unsigned int i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val=lb;
			while (val<=lb || val>=ub)
			{ val = exp(log10_ * random.normal(mu, sigma)); }
			loader.set(i, behavior_index, val);
		}
	}
	return;
}

void load_initial_tissue(const Initial_Tissue& tissue, const Cell_Definitions& definitions, Microenvironment& microenvironment,
                         Host_Random& random, const Signal_Behavior& signals,
                         const Initial_Cell_Loader& loader)
{
	const auto& bounds = microenvironment.mesh.bounding_box;
	const bool planar = microenvironment.options.simulate_2D;
	const std::array<double, 3> minimum{bounds[0], bounds[1], planar ? 0.0 : bounds[2]};
	const std::array<double, 3> extent{bounds[3] - bounds[0], bounds[4] - bounds[1],
	                                  planar ? 0.0 : bounds[5] - bounds[2]};
	for (const auto& type : definitions.ordered)
	{
		std::cout << "Placing cells of type " << type->name << " ... " << std::endl;
		for (int n = 0; n < tissue.cells_per_type; ++n)
		{
			std::array<double, 3> position;
			for (std::size_t axis = 0; axis < position.size(); ++axis)
				position[axis] = minimum[axis] + random.uniform() * extent[axis];
			loader.append(*type, position);
		}
	}

	if (tissue.positions)
		load_cells_csv(*tissue.positions, signals, definitions, loader);
	for (const auto& distribution : tissue.distributions)
		set_distributed_parameter(find_cell_definition(definitions, distribution.cell_type), distribution, random, signals, loader);
}

static void get_log_normal_bounds(const Initial_Distribution& distribution, const std::string& behavior, Cell_Definition *pCD, double &lb, double &ub, double base_value, bool check_base)
{
	if (distribution.lower)
	{
		lb = *distribution.lower;
		if (lb < 0)
		{
			std::ostringstream message;
			message << "ERROR: The lower bound for a lognormal/log10normal distribution only matters if it is non-negative." << std::endl
					  << "\tThe lower bound for " << behavior << " in " << pCD->name << " is " << lb << "." << std::endl
					  << "\tThe lower bound is for the actual assigned value while the mean and standard deviation are for the log/log10 of the value." << std::endl
					  << "\tSince this seems to imply (understandable!) confusion about the lognormal/log10normal distribution, I'm going to exit.";
			throw std::invalid_argument(message.str());
		}
	}
	if (distribution.upper)
	{
		ub = *distribution.upper;
	}
	if (lb > ub)
	{
		std::ostringstream message;
		message << "ERROR: The lower and upper bounds for " << behavior << " in " << pCD->name << " do not satisfy lb <= ub." << std::endl
				  << "\tlb = " << lb << ", ub = " << ub;
		throw std::invalid_argument(message.str());
	}
	if (check_base && (base_value < lb || base_value > ub))
	{
		std::ostringstream message;
		message << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
				  << "\tThis value is outside the range of the lognormal/log10normal distribution." << std::endl
				  << "\tExpecting values between " << lb << " and " << ub << "." << std::endl
				  << "\tIf you want to allow the base value to be outside the range, set check_base to false.";
		throw std::invalid_argument(message.str());
	}
}

void print_drawing_expectations(double mu, double sigma, double lb, double ub, int n)
{
	// calculate the z-scores for lb and ub
    double z_lb = (lb - mu) / sigma;
    double z_ub = (ub - mu) / sigma;

    // calculate the probabilities for lb and ub
    double p_lb = 0.5 * (1 + std::erf(z_lb / std::sqrt(2)));
    double p_ub = 0.5 * (1 + std::erf(z_ub / std::sqrt(2)));

    // the probability of finding a value between lb and ub is the difference between the probabilities for ub and lb
    double success_probability = p_ub - p_lb;
	double num_expected = n / success_probability;
	
	std::cout << "Drawing up to " << n << " values from a normal distribution with mu=" << mu << " and sigma=" << sigma << std::endl
			  << "\tExpecting values between " << lb << " and " << ub << std::endl
			  << "\tIt will take about " << num_expected << " draws to get " << n << " values in the range." << std::endl
			  << "\tIf one draw takes 1 microsecond, this will take about " << num_expected * 1e-6 / 60 << " minutes." << std::endl;
}

bool strcmpi(std::string x, std::string y)
{
	// case-Insensitive compare strings
	for (auto& a : x) {
        a = tolower(a);
    }
	for (auto& a : y) {
        a = tolower(a);
    }
	return x==y;
}

static std::vector<std::string> split_csv_labels(const std::string& labels_line)
{
	std::vector< std::string > label_tokens; 
	std::string s; 

	std::stringstream stream(labels_line); 
	while( std::getline( stream , s , ',' ) )
	{ label_tokens.push_back(s); }

	return label_tokens;
}

static double parse_cell_csv_number(const std::string& value, std::string_view column)
{
    const char* start = value.c_str();
    char* end = nullptr;
    const double number = std::strtod(start, &end);
    if (end == start || !std::isfinite(number) ||
        value.find_first_not_of(" \t\r", end - start) != std::string::npos)
        throw std::invalid_argument(
            "Invalid initial cell CSV number '" + value + "' in column " + std::string(column));
    return number;
}

static void process_csv_v2_line(const std::string& line, const std::vector<std::string>& labels,
    const Signal_Behavior& signals, const Cell_Definitions& definitions, const Initial_Cell_Loader& loader)
{
	// split the line into tokens 
	std::vector< std::string > tokens; 

	std::stringstream stream(line); 
	std::string s; 
	while( std::getline( stream , s , ',' ) )
	{ tokens.push_back(s); }

	// get the cell position 
	if (tokens.size() < 4 || tokens.size() > labels.size())
		throw std::invalid_argument("Invalid number of columns in initial cell CSV");
	std::array<double, 3> position{};
	for (std::size_t axis = 0; axis < position.size(); ++axis)
		position[axis] = parse_cell_csv_number(tokens[axis], labels[axis]);

	// the cell type 
	std::string celltype = tokens[3]; 
	Cell_Definition* pCD = find_cell_definition(definitions, celltype);
	if( pCD == NULL )
	{
		std::cout << "Warning! CSV file requests creating cell type " << celltype << std::endl 
			<< "\tat " << position[0] << "," << position[1] << "," << position[2] << " but I don't recognize that type. Skipping cell!" << std::endl << std::endl;
		return;
	}

	// create the cell IF the definition was found 

	loader.append(*pCD, position);
	const auto slot = loader.size() - 1;

	// now write any extra data 

	for( int k=4 ; k < tokens.size(); k++ )
	{
		bool processed = false; 
		bool skip = false; 


		// if the string is empty, skip 
		if( tokens[k].size() == 0 )
		{ skip = true; }
		else
		{
			char c = tokens[k].c_str()[0]; 
			// use 's' or 'S' to skip the entry 
			if( c == 's' || c == 'S' )
			{ skip = true; }
		}

		// special cases: 

			// volume 
		if( labels[k] == "volume" && skip == false )
		{ 
			loader.set(slot, initial_volume, parse_cell_csv_number(tokens[k], labels[k]));
			processed = true; 
		}

		// check behavior dictionary 

		if( processed == false && skip == false )
		{
			// if the behavior is found in the dictionary, process it 
			const auto behavior = signals.find_behavior_index(labels[k]);
			if (behavior >= 0)
			{
				loader.set(slot, behavior, parse_cell_csv_number(tokens[k], labels[k]));
				processed = true; 
			}
		}

		// warning message for any unprocessed variables 
		if( processed == false && skip == false )
		{
			std::cout << "\tWarning: I don't know how to process " << labels[k] 
			<< " so I skipped it." << std::endl;
		}
		// give a notation for any intentinoally skipped variables 
		if( skip == true )
		{
			std::cout << "\tNote: Skipping " << labels[k] 
			<< " for this cell." << std::endl;
		}


	}

}

static void load_cells_csv_v2(const std::string& filename, const Signal_Behavior& signals,
                           const Cell_Definitions& definitions, const Initial_Cell_Loader& loader)
{
	// open file 
	std::ifstream file( filename, std::ios::in );
	if( !file )
	{ 
		std::ostringstream message;
		message << "Error: " << filename << " not found during cell loading. Quitting.";
		throw std::invalid_argument(message.str());
	}
	else
	{
		std::cout << "Loading cells from detailed (v2) CSV file " << filename << " ... " << std::endl; 
	}

	// get the first line (labels)

	std::string line; 
	std::getline(file, line);
	if (!line.empty() && line.back() == '\r')
		line.pop_back();

	// tokenize the labels 

	std::vector<std::string> labels = split_csv_labels( line ); 

	// process all remaining lines 

	while (std::getline(file, line))
	{
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		if (!line.empty())
			process_csv_v2_line(line, labels, signals, definitions, loader);
	}

	// close the file 

	file.close(); 
	std::cout << "Done! " << std::endl << std::endl; 

	return; 
}

static void load_cells_csv(const std::string& filename, const Signal_Behavior& signals,
                           const Cell_Definitions& definitions, const Initial_Cell_Loader& loader)
{
	// open file 
	std::ifstream file( filename, std::ios::in );
	if( !file )
	{ 
		std::ostringstream message;
		message << "Error: " << filename << " not found during cell loading. Quitting.";
		throw std::invalid_argument(message.str());
	}

	// determine version 
	std::string line; 
	std::getline( file , line );
	char c = line.c_str()[0]; 

	file.close(); 

	if( c == 'X' || c == 'x' )
	{ 
		// v2
		return load_cells_csv_v2(filename, signals, definitions, loader);
	}
	else
	{
		// v1
		return load_cells_csv_v1(filename, definitions, loader);
	}

	return; 
}


};
