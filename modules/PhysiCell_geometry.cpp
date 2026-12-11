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

#include <stdexcept>
#include "./PhysiCell_geometry.h"

namespace PhysiCell{

// square fills 

static void load_cells_csv(const std::string& filename, const Initial_Cell_Loader& loader);

static void load_cells_csv_v1(const std::string& filename, const Initial_Cell_Loader& loader)
{
	std::ifstream file( filename, std::ios::in );
	if( !file )
	{ 
		std::cout << "Error: " << filename << " not found during cell loading. Quitting." << std::endl; 
		exit(-1);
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
			std::cout << "Error! Importing cells from a CSV file expects each row to be x,y,z,typeID." << std::endl;
			exit(-1);
		}

		std::vector<double> position = { data[0] , data[1] , data[2] };

		int my_type = (int) data[3]; 
		Cell_Definition* pCD = find_cell_definition( my_type );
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

bool load_cells_from_pugixml(pugi::xml_node root, const Initial_Cell_Loader& loader)
{
	pugi::xml_node node = root.child( "initial_conditions" ); 
	if( !node )
	{ 
		std::cout << "Warning: XML-based cell positions has wrong formating. Ignoring!" << std::endl; 
		return false;
	}

	node = node.child( "cell_positions" ); 
	if( !node )
	{
		std::cout << "Warning: XML-based cell positions has wrong formating. Ignoring!" << std::endl; 
		 return false;
	}

	// enabled? 
	if( node.attribute("enabled").as_bool() == false )
	{ return false; }

	// get filename 

	std::string folder = xml_get_string_value( node, "folder" ); 
	std::string filename = xml_get_string_value( node, "filename" ); 
	std::string input_filename = folder + "/" + filename; 

	std::string filetype = node.attribute("type").value() ; 

	if (filetype != "csv" && filetype != "CSV")
		throw std::runtime_error("Unsupported cell position format: " + filetype);

	load_cells_csv(input_filename, loader);

	return true; 
}

static void set_distributed_parameters(pugi::xml_node, Cell_Definition*, const Initial_Cell_Loader&);
static void set_distributed_parameter(pugi::xml_node, Cell_Definition*, const Initial_Cell_Loader&);
static void set_distributed_parameter(Cell_Definition*, std::string, std::string, pugi::xml_node, const Initial_Cell_Loader&);
static void get_log_normal_bounds(pugi::xml_node, std::string, Cell_Definition*, double&, double&, double, bool);
static void print_drawing_expectations(double, double, double, double, int);

void set_parameters_from_distributions(pugi::xml_node root, const Initial_Cell_Loader& loader)
{
	// find the start of cell definitions 
	pugi::xml_node node = root.child( "cell_definitions" ); 
	
	// find the first cell definition 
	node = node.child( "cell_definition" ); 

	std::string celltype;
	Cell_Definition *pCD;
	while (node)
	{
		pugi::xml_node node_ipd = node.child("initial_parameter_distributions");
		if (node_ipd && (node_ipd.attribute("enabled").empty() || node_ipd.attribute("enabled").as_bool()))
		{
			celltype = node.attribute("name").as_string();
			pCD = find_cell_definition(celltype);
			set_distributed_parameters(node_ipd, pCD, loader);
		}
		node = node.next_sibling("cell_definition");
	}
	return;
}

static void set_distributed_parameters(pugi::xml_node node_ipd, Cell_Definition *pCD, const Initial_Cell_Loader& loader)
{
	pugi::xml_node node_dist = node_ipd.child("distribution");
	while (node_dist)
	{
		if (node_dist.attribute("enabled").empty() || node_dist.attribute("enabled").as_bool()) // if enabled attribute is missing or true, set the distribution (I put this here rather than in the function because the logic is clearer this way without negations)
		{
			set_distributed_parameter(node_dist, pCD, loader);
		}
		node_dist = node_dist.next_sibling("distribution");
	}
	return;
}

static void set_distributed_parameter(pugi::xml_node node_dist, Cell_Definition *pCD, const Initial_Cell_Loader& loader)
{
	static std::vector<std::string> supported_distributions = {"Uniform","LogUniform","Normal","LogNormal","Log10Normal"};
	std::string type = node_dist.attribute("type").as_string();
	std::string behavior = xml_get_string_value(node_dist, "behavior");
	if (!is_in(type, supported_distributions))
	{
		std::cout << "ERROR: Only supporting these distributions:" << std::endl
				  << "\t\t" << supported_distributions << std::endl
				  << "\tBut " << behavior << " for " << pCD->name << " using " << type << "." << std::endl;
		exit(-1);
	}

	if (!strcmpi(behavior,"volume") && find_behavior_index(behavior) == -1)
	{
		std::cout << "ERROR: Initial parameter distributions can only be set for volume and cell behaviors." << std::endl
				  << "\t" << behavior << " is not among these." << std::endl;
		exit(-1);
	}
	set_distributed_parameter(pCD, behavior, type, node_dist, loader);
	return;
}

bool is_in(const std::string x, const std::vector<std::string> A)
{
	// checks if x is in A
	for (unsigned int i = 0; i < A.size(); i++)
	{
		if (strcmpi(x, A[i]))
		{ return true; }
	}
	return false;
}

static void set_distributed_parameter(Cell_Definition *pCD, std::string behavior, std::string type, pugi::xml_node node_dist,
    const Initial_Cell_Loader& loader)
{
	const auto count = loader.size();
	const int behavior_index = strcmpi(behavior, "volume") ? initial_volume : find_behavior_index(behavior);
	double base_value;
	if (strcmpi(behavior, "volume"))
	{
		base_value = pCD->phenotype.volume.total;
	}
	else
	{
		base_value = get_single_base_behavior(pCD, behavior);
	}
	bool check_base = node_dist.attribute("check_base").empty() || node_dist.attribute("check_base").as_bool(); // if check_base not provided, default to true
	if (strcmpi(type,"uniform"))
	{
		double min = xml_get_double_value(node_dist, "min");
		double max = xml_get_double_value(node_dist, "max");
		if (check_base && (base_value < min || base_value > max))
		{
			std::cout << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
					  << "\tThis value is outside the range of the uniform distribution." << std::endl
					  << "\tmin = " << min << ", max = " << max << "." << std::endl
					  << "\tIf you want to allow the base value to be outside the range, set check_base to false." << std::endl;
			exit(-1);
		}
		double dv = max - min;
		if (dv < 0)
		{
			std::cout << "ERROR: The min and max values for " << behavior << " in " << pCD->name << " do not satisfy min <= max." << std::endl
					  << "\tmin = " << min << ", max = " << max << std::endl;
			exit(-1);
		}
		for (unsigned int i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val = min + dv * UniformRandom();
			loader.set(i, behavior_index, val);
		}
	}
	else if (strcmpi(type,"loguniform"))
	{
		double min = xml_get_double_value(node_dist, "min");
		if (min <= 0)
		{
			std::cout << "ERROR: The log uniform distirbution must be defined on a positive interval." << std::endl
					  << "\tThe min value for " << behavior << " in " << pCD->name << " is " << min << std::endl
					  << "\tSet the min and max as the bounds on the value you want, not the bounds on the exponent." << std::endl
					  << "\tFor example, if you want a value between 0.1 and 10, set min=0.1 and max=10, not min=-1 and max=1." << std::endl;
			exit(-1);
		}
		double max = xml_get_double_value(node_dist, "max");
		if (check_base && (base_value < min || base_value > max))
		{
			std::cout << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
					  << "\tThis value is outside the range of the loguniform distribution." << std::endl
					  << "\tmin = " << min << ", max = " << max << "." << std::endl
					  << "\tIf you want to allow the base value to be outside the range, set check_base to false." << std::endl;
			exit(-1);
		}
		min = log(min);
		max = log(max);
		double dv = max - min;
		if (dv < 0)
		{
			std::cout << "ERROR: The min and max values for " << behavior << " in " << pCD->name << " do not satisfy min <= max." << std::endl
					  << "\tmin = " << min << ", max = " << max << std::endl;
			exit(-1);
		}
		for (unsigned int i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val = exp(min + dv * UniformRandom());
			loader.set(i, behavior_index, val);
		}
	}
	else if (strcmpi(type,"normal"))
	{
		double mu = xml_get_double_value(node_dist, "mu");
		double sigma = xml_get_double_value(node_dist, "sigma");
		double lb = -9e99;
		double ub = 9e99;
		if (node_dist.child("lower_bound"))
		{ lb = xml_get_double_value(node_dist, "lower_bound"); }
		if (node_dist.child("upper_bound"))
		{ ub = xml_get_double_value(node_dist, "upper_bound"); }
		if (lb > ub)
		{
			std::cout << "ERROR: The lower and upper bounds for " << behavior << " in " << pCD->name << " do not satisfy lb <= ub." << std::endl
					  << "\tlb = " << lb << ", ub = " << ub << std::endl;
			exit(-1);
		}
		if (check_base && (base_value < lb || base_value > ub))
		{
			std::cout << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
					  << "\tThis value is outside the range of the truncated normal distribution." << std::endl
					  << "\tExpecting values between " << lb << " and " << ub << "." << std::endl
					  << "\tIf you want to allow the base value to be outside the range, set check_base to false." << std::endl;
			exit(-1);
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
			{ val = NormalRandom(mu, sigma); }
			loader.set(i, behavior_index, val);
		}
	}
	else if (strcmpi(type,"lognormal"))
	{
		double mu = xml_get_double_value(node_dist, "mu");
		double sigma = xml_get_double_value(node_dist, "sigma");
		double lb = 0;
		double ub = 9e99;
		get_log_normal_bounds(node_dist, behavior, pCD, lb, ub, base_value, check_base);
		print_drawing_expectations(mu, sigma, log(lb), log(ub), count);
		for (unsigned int i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val=lb;
			while (val<=lb || val>=ub)
			{ val = exp(NormalRandom(mu, sigma)); }
			loader.set(i, behavior_index, val);
		}
	}
	else if (strcmpi(type,"log10normal"))
	{
		static double log10_ = log(10.0);
		double mu = xml_get_double_value(node_dist, "mu");
		double sigma = xml_get_double_value(node_dist, "sigma");
		double lb = -9e99;
		double ub = 9e99;
		get_log_normal_bounds(node_dist, behavior, pCD, lb, ub, base_value, check_base);
		print_drawing_expectations(mu, sigma, log(lb), log(ub), count);
		for (unsigned int i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val=lb;
			while (val<=lb || val>=ub)
			{ val = exp(log10_ * NormalRandom(mu, sigma)); }
			loader.set(i, behavior_index, val);
		}
	}
	return;
}

void get_log_normal_bounds(pugi::xml_node node_dist, std::string behavior, Cell_Definition *pCD, double &lb, double &ub, double base_value, bool check_base)
{
	if (node_dist.child("lower_bound"))
	{
		lb = xml_get_double_value(node_dist, "lower_bound");
		if (lb < 0)
		{
			std::cout << "ERROR: The lower bound for a lognormal/log10normal distribution only matters if it is non-negative." << std::endl
					  << "\tThe lower bound for " << behavior << " in " << pCD->name << " is " << lb << "." << std::endl
					  << "\tThe lower bound is for the actual assigned value while the mean and standard deviation are for the log/log10 of the value." << std::endl
					  << "\tSince this seems to imply (understandable!) confusion about the lognormal/log10normal distribution, I'm going to exit." << std::endl;
			exit(-1);
		}
	}
	if (node_dist.child("upper_bound"))
	{
		ub = xml_get_double_value(node_dist, "upper_bound");
	}
	if (lb > ub)
	{
		std::cout << "ERROR: The lower and upper bounds for " << behavior << " in " << pCD->name << " do not satisfy lb <= ub." << std::endl
				  << "\tlb = " << lb << ", ub = " << ub << std::endl;
		exit(-1);
	}
	if (check_base && (base_value < lb || base_value > ub))
	{
		std::cout << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
				  << "\tThis value is outside the range of the lognormal/log10normal distribution." << std::endl
				  << "\tExpecting values between " << lb << " and " << ub << "." << std::endl
				  << "\tIf you want to allow the base value to be outside the range, set check_base to false." << std::endl;
		exit(-1);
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

static void process_csv_v2_line(const std::string& line, const std::vector<std::string>& labels,
    const Initial_Cell_Loader& loader)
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
	char* pTemp;
	for( int i=0; i < 3 ; i++ )
	{ position[i] = strtod(tokens[i].c_str(), &pTemp); }

	// the cell type 
	std::string celltype = tokens[3]; 
	Cell_Definition* pCD = find_cell_definition( celltype ); 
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
		double dval = strtod(tokens[k].c_str() , &pTemp ); 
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
			loader.set(slot, initial_volume, dval);
			processed = true; 
		}

		// check behavior dictionary 

		if( processed == false && skip == false )
		{
			// if the behavior is found in the dictionary, process it 
			const auto behavior = find_behavior_index(labels[k]);
			if (behavior >= 0)
			{
				loader.set(slot, behavior, dval);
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

static void load_cells_csv_v2(const std::string& filename, const Initial_Cell_Loader& loader)
{
	// open file 
	std::ifstream file( filename, std::ios::in );
	if( !file )
	{ 
		std::cout << "Error: " << filename << " not found during cell loading. Quitting." << std::endl; 
		exit(-1);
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
			process_csv_v2_line(line, labels, loader);
	}

	// close the file 

	file.close(); 
	std::cout << "Done! " << std::endl << std::endl; 

	return; 
}

static void load_cells_csv(const std::string& filename, const Initial_Cell_Loader& loader)
{
	// open file 
	std::ifstream file( filename, std::ios::in );
	if( !file )
	{ 
		std::cout << "Error: " << filename << " not found during cell loading. Quitting." << std::endl; 
		exit(-1);
	}

	// determine version 
	std::string line; 
	std::getline( file , line );
	char c = line.c_str()[0]; 

	file.close(); 

	if( c == 'X' || c == 'x' )
	{ 
		// v2
		return load_cells_csv_v2(filename, loader);
	}
	else
	{
		// v1
		return load_cells_csv_v1(filename, loader);
	}

	return; 
}


};
