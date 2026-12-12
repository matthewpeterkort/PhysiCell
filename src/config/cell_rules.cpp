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

#include "cell_rules.h"

#include "yaml_config.h"
#include "cell_model/cell.h"
#include "cell_model/rules.h"
#include "cell_model/signal_behavior.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace PhysiCell
{
namespace
{

void add_hypothesis_ruleset(const Signal_Behavior& signals, Cell_Definition* definition)
{
    if (!definition->ruleset.pCell_Definition)
        definition->ruleset.sync_to_cell_definition(signals, definition);
}

void initialize_hypothesis_rulesets(const Signal_Behavior& signals, Cell_Definitions& definitions)
{
    for (const auto& definition : definitions.ordered)
        add_hypothesis_ruleset(signals, definition.get());
}

void add_rule(const Signal_Behavior& signals, Cell_Definitions& definitions, std::string cell_type, std::string signal, std::string behavior , std::string response , bool use_for_dead )
{
	Cell_Definition* pCD = find_cell_definition(definitions, cell_type);
    if( !pCD )
    {
        std::ostringstream message;
        message << "Warning: Attempted to add rule for " << cell_type
            << ", but no cell definition found for this type.";
        throw std::invalid_argument(message.str());
    }

	Hypothesis_Ruleset* pHRS = &pCD->ruleset;
    if( !pHRS )
    {
        std::ostringstream message;
        message << "Warning: Attempted to add rule for " << cell_type
            << ", but no hypothesis ruleset found for this type.";
        throw std::invalid_argument(message.str());
    }

	if( pHRS->find_behavior(behavior) )
	{
		if( (*pHRS)[behavior].behavior != behavior )
		{ (*pHRS)[behavior].behavior = behavior; std::cout << "wha?" << std::endl; }
	}

	pHRS->add_behavior(signals, behavior);

	(*pHRS)[behavior].add_signal(signals, signal, response);

	// set dead flag

	int n = (*pHRS)[behavior].find_signal(signal);
	(*pHRS)[behavior].applies_to_dead_cells[n] = use_for_dead;

	return;
}



void set_hypothesis_parameters(Cell_Definitions& definitions, std::string cell_type, std::string signal, std::string behavior ,
   double half_max, double hill_power )
{
	Cell_Definition* pCD = find_cell_definition(definitions, cell_type);
    if( !pCD )
    {
        std::ostringstream message;
        message << "Warning: Attempted to set parameters for "
          << behavior << " modulated by " << signal
          << " in " << cell_type
            << ", but no cell definition found for this type.";
        throw std::invalid_argument(message.str());
    }



	if( pCD->ruleset.find_behavior(behavior) == NULL )
	{
        std::ostringstream message;
        message << "Warning: Attempted to set parameters for "
          << behavior << " modulated by " << signal
          << " in " << cell_type
            << ", but the cell type has no rules for this behavior.";
        throw std::invalid_argument(message.str());

     // std::cout << "Error. No " << behavior << " rules for " << cell_type << ". Ignoring."<< std::endl; return;
    }

	if( pCD->ruleset[behavior].find_signal(signal) < 0 )
	{
        std::ostringstream message;
        message << "Warning: Attempted to set parameters for "
          << behavior << " modulated by " << signal
          << " in " << cell_type
            << ", but the cell type's behavior does not vary with this signal.";
        throw std::invalid_argument(message.str());
    }

	pCD->ruleset[behavior].set_half_max(signal,half_max);
	pCD->ruleset[behavior].set_hill_power(signal,hill_power);

	return;
}

void set_behavior_base_value(Cell_Definitions& definitions, std::string cell_type, std::string behavior, double base_value)
{
	Cell_Definition* pCD = find_cell_definition(definitions, cell_type);
    if( !pCD )
    {
        std::ostringstream message;
        message << "Warning: Attempted to set base parameter for "
          << behavior << " in " << cell_type
            << ", but the cell definition is not found.";
        throw std::invalid_argument(message.str());
    }



	if( pCD->ruleset.find_behavior(behavior) == NULL )
    {
        std::ostringstream message;
        message << "Warning: Attempted to set base parameter for "
          << behavior << " in " << cell_type
            << ", but no rule for this behavior found for this cell type.";
        throw std::invalid_argument(message.str());
    }

	pCD->ruleset[behavior].base_value = base_value;

	return;
}

void set_behavior_min_value(Cell_Definitions& definitions, std::string cell_type, std::string behavior, double min_value)
{
	Cell_Definition* pCD = find_cell_definition(definitions, cell_type);
    if( !pCD )
    {
        std::ostringstream message;
        message << "Warning: Attempted to set base parameter for "
          << behavior << " in " << cell_type
            << ", but the cell definition is not found.";
        throw std::invalid_argument(message.str());
    }



	if( pCD->ruleset.find_behavior(behavior) == NULL )
    {
        std::ostringstream message;
        message << "Warning: Attempted to set base parameter for "
          << behavior << " in " << cell_type
            << ", but no rule for this behavior found for this cell type.";
        throw std::invalid_argument(message.str());
    }

	if ( min_value < pCD->ruleset[behavior].min_value )
	{ pCD->ruleset[behavior].min_value = min_value; }

	return;
}

void set_behavior_max_value(Cell_Definitions& definitions, std::string cell_type, std::string behavior, double max_value)
{
	Cell_Definition* pCD = find_cell_definition(definitions, cell_type);
    if( !pCD )
    {
        std::ostringstream message;
        message << "Warning: Attempted to set base parameter for "
          << behavior << " in " << cell_type
            << ", but the cell definition is not found.";
        throw std::invalid_argument(message.str());
    }



	if( pCD->ruleset.find_behavior(behavior) == NULL )
    {
        std::ostringstream message;
        message << "Warning: Attempted to set base parameter for "
          << behavior << " in " << cell_type
            << ", but no rule for this behavior found for this cell type.";
        throw std::invalid_argument(message.str());
    }

	if ( max_value > pCD->ruleset[behavior].max_value )
	{ pCD->ruleset[behavior].max_value = max_value; }

	return;
}



void split_csv( std::string input , std::vector<std::string>& output , char delim )
{
	output.resize(0);

	std::istringstream is(input);
	std::string part;
	while( getline(is, part, delim ) )
	{ output.push_back(part); }

	return;
}

void parse_csv_rule_v3(const Signal_Behavior& signals, Cell_Definitions& definitions, std::vector<std::string> input )
{
    if (input.size() != 8 ||
        std::any_of(input.begin(), input.end(), [](const auto& value) { return value.empty(); }))
        throw std::invalid_argument("Expected eight nonempty columns in a CBHG v3 rule");

    const auto parse_number = [](const std::string& value) {
        const char* start = value.c_str();
        char* end = nullptr;
        const double number = std::strtod(start, &end);
        if (end == start || !std::isfinite(number) ||
            value.find_first_not_of(" \t\r", end - start) != std::string::npos)
            throw std::invalid_argument("Invalid CBHG rule number " + value);
        return number;
    };
    const auto& cell_type = input[0];
    const auto& signal = input[1];
    const auto& response = input[2];
    const auto& behavior = input[3];
    const double max_response = parse_number(input[4]);
    const double half_max = parse_number(input[5]);
    const double hill_power = parse_number(input[6]);
    const bool use_for_dead = parse_number(input[7]) != 0.0;

	// add_rule(cell_type,signal,behavior,response);
	add_rule(signals, definitions, cell_type, signal, behavior, response, use_for_dead);
	set_hypothesis_parameters(definitions, cell_type,signal,behavior,half_max,hill_power);

	// compare to base behavior value in cell def for discrepancies
	Cell_Definition* pCD = find_cell_definition(definitions, cell_type);
	double ref_base_value = signals.get_single_base_behavior(*pCD, behavior);

	set_behavior_base_value(definitions, cell_type,behavior,ref_base_value);
	if( response == "increases")
	{
		set_behavior_min_value(definitions, cell_type,behavior,ref_base_value);
		set_behavior_max_value(definitions, cell_type,behavior,max_response);
	}
	else
	{
		set_behavior_min_value(definitions, cell_type,behavior,max_response);
		set_behavior_max_value(definitions, cell_type,behavior,ref_base_value);
	}
	return;
}

void parse_csv_rule_v3(const Signal_Behavior& signals, Cell_Definitions& definitions, std::string input )
{
	std::vector<std::string> tokenized_string;
	split_csv( input , tokenized_string , ',');

	// Make sure it was truly comma-separated.
	// If not, try tab.
	if( tokenized_string.size() != 8 )
	{ split_csv( input , tokenized_string , '\t');  }

    parse_csv_rule_v3(signals, definitions, tokenized_string);
}

void parse_csv_rules_v3(const Signal_Behavior& signals, Cell_Definitions& definitions, std::string filename)
{
    std::ifstream file(filename);
    if (!file)
        throw std::runtime_error("Cannot open cell rules file " + filename);

    std::cout << "Processing rules in file " << filename << " ... " << std::endl;
    std::size_t line_number = 0;
    std::string line;
    while (std::getline(file, line))
    {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line.compare(first, 2, "//") == 0)
            continue;
        try
        {
            parse_csv_rule_v3(signals, definitions, line);
        }
        catch (const std::exception& error)
        {
            throw std::invalid_argument(filename + ":" + std::to_string(line_number) + ": " + error.what());
        }
    }
    if (!file.eof())
        throw std::runtime_error("Error reading cell rules file " + filename);
    std::cout << "Done!" << std::endl << std::endl;
}

}

bool setup_cell_rules(Config_Node rules, const Signal_Behavior& signals, Cell_Definitions& definitions)
{
	bool enabled = false;
	initialize_hypothesis_rulesets(signals, definitions);
	for (const auto rule : rules.items())
	{
		if (!rule.get("enabled").as_bool())
			continue;
		const std::string_view format = rule.get("format").as_string("csv");
		const std::string_view protocol = rule.get("protocol").as_string("CBHG");
		const auto version = rule.get("version").as_double(3.0);
		if ((format != "csv" && format != "CSV") || protocol != "CBHG" || version < 3.0 - 1e-10)
			throw std::invalid_argument("Cell rules require CBHG v3 CSV");
		const std::filesystem::path filename = rule.get("filename").as_string();
		if (filename.empty())
			throw std::invalid_argument("An enabled cell ruleset requires a filename");
		const std::filesystem::path folder = rule.get("folder").as_string();
		parse_csv_rules_v3(signals, definitions, (folder / filename).string());
		enabled = true;
	}
	return enabled;
}

}
