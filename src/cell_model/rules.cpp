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

#include "rules.h"

#include "cell.h"
#include "signal_behavior.h"

#include <iostream>
#include <sstream>
#include <stdexcept>

namespace PhysiCell
{

Hypothesis_Rule::Hypothesis_Rule()
{
	signals_map.clear();

	behavior = "none";
	base_value = 1.0;
	max_value = 10.0;
	min_value = 0.1;

	signals.resize(0);
	responses.resize(0);
	half_maxes.resize(0);
	hill_powers.resize(0);
	applies_to_dead_cells.resize(0);

	up_signals.resize(0);
	up_half_maxes.resize(0);
	up_hill_powers.resize(0);
	up_applies_to_dead_cells.resize(0);

	down_signals.resize(0);
	down_half_maxes.resize(0);
	down_hill_powers.resize(0);
	down_applies_to_dead_cells.resize(0);

	cell_type = "none";
	pCell_Definition = NULL;

	return;
}

void Hypothesis_Rule::add_signal(const Signal_Behavior& signals, std::string signal , double half_max , double hill_power , std::string response )
{
    // check: is this a valid signal? (is it in the dictionary?)
    if( signals.find_signal_index(signal) < 0 )
    {
        std::ostringstream message;
        message << "Error! Attempted to add signal " << signal << " which is not in the dictionary." << std::endl;
        message << "Either fix your model or add the missing signal to the simulation." << std::endl;

		message << "\t\tSee possible fixes at https://github.com/physicell-training/PhysiCell_common_errors\n\n";

        throw std::invalid_argument(message.str());
    }

	// check to see if the signal and response already there
	int n = find_signal(signal);
	bool bResponse = false; // true if up-regulate, false if down
	if( response == "increase" || response == "increases" || response == "promotes" )
	{ bResponse = true; }

	// if so, then just warn and exit.
	if( n > -1 && responses[n] == bResponse)
	{
		std::ostringstream message;
		message << "Error! Signal " << signal << " and Response " << response << " were already part of the rule." <<
		std::endl;

		message << "\t\tSee possible fixes at https://github.com/physicell-training/PhysiCell_common_errors\n\n";

		throw std::invalid_argument(message.str());
	}

	// add the signal;
	signals_map[signal] = signals_map.size();

	this->signals.push_back( signal );
	half_maxes.push_back( half_max );
	hill_powers.push_back( hill_power );
	responses.push_back( bResponse );
	applies_to_dead_cells.push_back( false );

	// separate into up and down for our convenience
	if( bResponse == true )
	{
		up_signals.push_back( signal );
		up_half_maxes.push_back( half_max );
		up_hill_powers.push_back( hill_power );
		up_applies_to_dead_cells.push_back( false );
	}
	else
	{
		down_signals.push_back( signal );
		down_half_maxes.push_back( half_max );
		down_hill_powers.push_back( hill_power );
		down_applies_to_dead_cells.push_back( false );
	}
	return;
}

void Hypothesis_Rule::add_signal(const Signal_Behavior& signals, std::string signal , std::string response )
{ return add_signal( signals, signal, 0.5 , 3.0 , response ); }

void Hypothesis_Rule::sync_to_cell_definition(const Signal_Behavior& signals, Cell_Definition* pCD )
{
	if( pCD == NULL )
	{ return; }

	cell_type = pCD->name;
	pCell_Definition = pCD;

	// sync base behavior
	base_value = signals.get_single_base_behavior(*pCD, behavior);

	return;
}


int Hypothesis_Rule::find_signal( std::string name )
{
	auto search = signals_map.find(name);

	if( search == signals_map.end() )
	{ return -1; }

	return search->second;
}

void Hypothesis_Rule::set_half_max( std::string name , double hm )
{
	int n = find_signal( name );
	if( n < 0 )
	{ return; }

	half_maxes[n] = hm;

	if( responses[n] == true )
	{
		for( int m=0; m < up_signals.size(); m++ )
		{
			if( up_signals[m] == name )
			{ up_half_maxes[m] = hm; }
		}
	}
	else
	{
		for( int m=0; m < down_signals.size(); m++ )
		{
			if( down_signals[m] == name )
			{ down_half_maxes[m] = hm; }
		}
	}
	return;
}

void Hypothesis_Rule::set_hill_power( std::string name , double hp )
{
	int n = find_signal( name );
	if( n < 0 )
	{ return; }

	hill_powers[n] = hp;
	if( responses[n] == true )
	{
		for( int m=0; m < up_signals.size(); m++ )
		{
			if( up_signals[m] == name )
			{ up_hill_powers[m] = hp; }
		}
	}
	else
	{
		for( int m=0; m < down_signals.size(); m++ )
		{
			if( down_signals[m] == name )
			{ down_hill_powers[m] = hp; }
		}
	}
	return;
}

Hypothesis_Ruleset::Hypothesis_Ruleset()
{
	cell_type = "none";
	pCell_Definition = NULL;

	rules.resize(0);
	rules_map.clear();

	return;
}

void Hypothesis_Ruleset::sync_to_cell_definition(const Signal_Behavior& signals, Cell_Definition* pCD )
{
	pCell_Definition = pCD;
	cell_type = pCD->name;

	for( int i=0; i < rules.size(); i++ )
	{ rules[i]->sync_to_cell_definition(signals, pCD); }

	return;
}

Hypothesis_Rule* Hypothesis_Ruleset::add_behavior(const Signal_Behavior& signals, std::string behavior , double min_behavior, double max_behavior )
{
    // check: is this a valid signal? (is it in the dictionary?)
    if( signals.find_behavior_index(behavior) < 0 )
    {
        std::ostringstream message;
        message << "Warning! Attempted to add behavior " << behavior << " which is not in the dictionary." << std::endl;
        message << "Either fix your model or add the missing behavior to the simulation." << std::endl;

		message << "\t\tSee possible fixes at https://github.com/physicell-training/PhysiCell_common_errors\n\n";

        throw std::invalid_argument(message.str());
    }

	// first, check. Is there already a ruleset?
	auto search = rules_map.find( behavior );

		// if not, add it
	if( search == rules_map.end() )
	{
		auto rule = std::make_unique<Hypothesis_Rule>();
		auto* pHR = rule.get();

		pHR->behavior = behavior;

		pHR->sync_to_cell_definition(signals, pCell_Definition);

		pHR->min_value = min_behavior;
		pHR->max_value = max_behavior;

		rules.push_back(std::move(rule));
		rules_map[ behavior ] = pHR;

		return pHR;
	}

		// otherwise, edit it
	Hypothesis_Rule* pHR = search->second;

	/*
		// March 28 2023 fix  : let's not overwrite eixsting values
	pHR->min_value = min_behavior;
	pHR->max_value = max_behavior;
	*/

	return pHR;
}

Hypothesis_Rule* Hypothesis_Ruleset::add_behavior(const Signal_Behavior& signals, std::string behavior )
{
	double min_behavior = 9e99; // Min behaviour high value
	double max_behavior = -9e99; // Max behaviour low value
	return Hypothesis_Ruleset::add_behavior( signals, behavior, min_behavior, max_behavior );
}


Hypothesis_Rule* Hypothesis_Ruleset::find_behavior( std::string name )
{
    auto search = rules_map.find( name);
	if( search == rules_map.end() )
	{
		// std::cout << "Warning! Ruleset does not contain " << name << std::endl;
		// std::cout << "         Returning NULL." << std::endl;
		return NULL;
	}

	return search->second;
}

Hypothesis_Rule& Hypothesis_Ruleset::operator[]( std::string name )
{
	Hypothesis_Rule* pHR = find_behavior(name);
	return *pHR;
}

}
