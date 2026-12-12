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

#include "cell.h"
#include "cell_config.h"
#include "utilities.h"
#include "constants.h"
#include "microenvironment/vector.h"

#include<limits.h>

#include <signal.h>  // for segfault

#include <algorithm>
#include <stdexcept>
#include <iterator>
#include <unordered_set>

namespace PhysiCell{

Cell_Definition::Cell_Definition(Microenvironment& field, const Cell_Definitions& definitions)
    : type(0), name("unnamed"), is_movable(true), pMicroenvironment(&field)
{
    phenotype.cell_interactions.sync_to_cell_definitions(definitions);
    phenotype.cell_transformations.sync_to_cell_definitions(definitions);
    phenotype.cycle.asymmetric_division.sync_to_cell_definitions(definitions);
    phenotype.motility.sync_to_microenvironment(&field);
    phenotype.secretion.sync_to_microenvironment(&field);
    phenotype.molecular.sync_to_microenvironment(&field);
    phenotype.mechanics.sync_to_cell_definitions(definitions);
}

Cell_Definition& Cell_Definition::operator=( const Cell_Definition& cd )
{
	// set the microenvironment pointer
	pMicroenvironment = cd.pMicroenvironment;

	// set up the default parameters
		// the default Cell_Parameters constructor should take care of this

	type = cd.type;
	name = cd.name;

	custom_data = cd.custom_data;
	behavior = cd.behavior;
	cycle_model = cd.cycle_model;
	relative_rupture_volume = cd.relative_rupture_volume;
	phenotype = cd.phenotype;

	// this is the whole reason we need ot make a copy constructor

	// commented out on March 10, 2020
	// ordered.push_back( this );

	return *this;
}



Cell_Definition& Cell_Definitions::add(Microenvironment& field)
{
    ordered.push_back(std::make_unique<Cell_Definition>(field, *this));
    return *ordered.back();
}

Cell_Definition& default_cell_definition(Cell_Definitions& definitions)
{
    if (definitions.ordered.empty())
        throw std::logic_error("Cell definitions require a default definition");
    return *definitions.ordered.front();
}

static void prebuild_cell_definition_index_maps(const std::vector<Config_Node>& config, Cell_Definitions& definitions)
{
	for (std::size_t index = 0; index < config.size(); ++index)
	{
		const auto definition = config[index];
		const int id = definition.require("ID").as_int();
		const std::string name = definition.require("name").as_string();
		if (id < 0 || name.empty())
			throw std::invalid_argument("Cell definitions require a nonnegative ID and a name");
		if (!definitions.cell_definition_indices_by_name.emplace(name, index).second ||
		    !definitions.cell_definition_indices_by_type.emplace(id, index).second)
			throw std::invalid_argument("Duplicate cell definition name or ID for " + name);
	}
}

static void build_cell_definitions_maps(Cell_Definitions& definitions)
{
    for (std::size_t index = 0; index < definitions.ordered.size(); ++index)
    {
        const auto& cell = *definitions.ordered[index];
        definitions.parsed_by_name[cell.name] = index;
        definitions.parsed_by_type[cell.type] = index;
        definitions.cell_definition_indices_by_name[cell.name] = index;
        definitions.cell_definition_indices_by_type[cell.type] = index;
    }
}

Cell_Definition* find_cell_definition(const Cell_Definitions& definitions, std::string name)
{
    const auto found = definitions.parsed_by_name.find(name);
    if (found != definitions.parsed_by_name.end())
        return definitions.ordered[found->second].get();
    std::cout << "Warning! Cell_Definition for " << name << " not found!" << std::endl;
    return nullptr;
}

Cell_Definition* find_cell_definition(const Cell_Definitions& definitions, int type)
{
    const auto found = definitions.parsed_by_type.find(type);
    if (found != definitions.parsed_by_type.end())
        return definitions.ordered[found->second].get();
    std::cout << "Warning! Cell_Definition for " << type << " not found!" << std::endl;
    return nullptr;
}

static Cell_Definition* initialize_cell_definition(Config_Node cd_node, bool legacy_defaults,
                                                   Microenvironment& microenvironment, Cell_Definitions& definitions)
{
	Cell_Definition* pCD;

	// if this is not "default" then create a new one
	if( std::strcmp( cd_node.get( "name" ).as_string() , "default" ) != 0
	    && cd_node.get("ID").as_int() != 0 )
	{ pCD = &definitions.add(microenvironment); }
	else
	{ pCD = &default_cell_definition(definitions); }

	// set the name
	pCD->name = cd_node.get("name").as_string();

	// set the ID
	if( cd_node.get("ID" ) )
	{ pCD->type = cd_node.get("ID").as_int(); }
	else
	{ pCD->type = -1; }

	// get the parent definition (if any)
	Cell_Definition* pParent = NULL;
	if( cd_node.get( "parent_type" ) )
	{
		if (definitions.parsed_by_name.empty())
			build_cell_definitions_maps(definitions);
		pParent = find_cell_definition(definitions, cd_node.get("parent_type").as_string());
	}
	// if it's not the default and no parent stated, inherit from default
	bool use_default_as_parent_without_specifying = false;
	if( pParent == NULL && pCD != &default_cell_definition(definitions) )
	{
		pParent = &default_cell_definition(definitions);
		use_default_as_parent_without_specifying = true;
	}

	// if we found something to inherit from, then do it!
	if( pParent != NULL )
	{
		// this is where we copy data from the first cell definition, including custom_data
		*pCD = *pParent;

		// but recover the name and ID (type)
		pCD->name = cd_node.get("name").as_string();
		pCD->type = cd_node.get("ID").as_int();
	}

	/* bugfix on April 24, 2022 */
	// If we copied from default_cell_definition() and also wrote
	// more properties to cell defaults, we have messed up
	// some of the rates that are assumed to start at zero.
	// So, let's overwrite with zeros.
	if( use_default_as_parent_without_specifying )
	{

		const bool disable_bugfix = legacy_defaults;

		if( disable_bugfix == false )
		{
			int number_of_substrates = microenvironment.density_names.size();
			int number_of_cell_defs = definitions.cell_definition_indices_by_name.size();

			// motility
			pCD->phenotype.motility.is_motile = false;
			pCD->phenotype.motility.chemotactic_sensitivities.assign(number_of_substrates,0.0);
			pCD->behavior.motility_bias = gpu_motility_bias::none;

			// secretion
			pCD->phenotype.secretion.secretion_rates.assign(number_of_substrates,0.0);
			pCD->phenotype.secretion.uptake_rates.assign(number_of_substrates,0.0);
			pCD->phenotype.secretion.net_export_rates.assign(number_of_substrates,0.0);
			pCD->phenotype.secretion.saturation_densities.assign(number_of_substrates,0.0);

			// interaction
			pCD->phenotype.cell_interactions.apoptotic_phagocytosis_rate = 0.0;
			pCD->phenotype.cell_interactions.necrotic_phagocytosis_rate = 0.0;
			pCD->phenotype.cell_interactions.other_dead_phagocytosis_rate = 0.0;
			pCD->phenotype.cell_interactions.live_phagocytosis_rates.assign(number_of_cell_defs,0.0);
			pCD->phenotype.cell_interactions.attack_rates.assign(number_of_cell_defs,0.0);
			pCD->phenotype.cell_interactions.attack_damage_rate = 1.0;
			pCD->phenotype.cell_interactions.fusion_rates.assign(number_of_cell_defs,0.0);

			// transformation
			pCD->phenotype.cell_transformations.transformation_rates.assign(number_of_cell_defs,0.0);

			// asymmetric division
			pCD->phenotype.cycle.asymmetric_division.asymmetric_division_probabilities.assign(number_of_cell_defs,0.0);
		}
		else
		{
			std::cout << "Warning! You have disabled a bugfix on cell definition inheritance" << std::endl
			<< "\tBe VERY careful that you have manually specified every parameter value" << std::endl
			<< "\tfor every cell cell definition. Set legacy_cell_defaults_copy to false" << std::endl
			<< "\tin the options section of your parameter file to re-enable the bug fix. " << std::endl << std::endl
			<< "\tSome good news: if you used the model builder, this has never affected your results." << std::endl;
		}

	}

	// sync to microenvironment
	pCD->pMicroenvironment = &microenvironment;

	// figure out if this ought to be 2D
	if( microenvironment.options.simulate_2D )
	{
		std::cout << "Note: setting cell definition to 2D based on microenvironment domain settings ... "
		<< std::endl;
		pCD->phenotype.geometry.polarity = 1.0;
		pCD->phenotype.motility.restrict_to_2D = true;
	}

	// make sure phenotype.secretions are correctly sized

	// pCD->phenotype.secretion.sync_to_current_microenvironment();
	pCD->phenotype.secretion.sync_to_microenvironment( (pCD->pMicroenvironment) );
	pCD->phenotype.molecular.sync_to_microenvironment( (pCD->pMicroenvironment) );

	// make sure that interactions and transfomations are correctly sized
	// this requires that prebuild_cell_definition_index_maps was already run
	pCD->phenotype.cell_interactions.sync_to_cell_definitions(definitions);
	pCD->phenotype.cell_transformations.sync_to_cell_definitions(definitions);
	pCD->phenotype.cycle.asymmetric_division.sync_to_cell_definitions(definitions);
	pCD->phenotype.mechanics.sync_to_cell_definitions(definitions);

	configure_cycle_and_death(*pCD, pParent, cd_node, definitions);
	configure_volume_mechanics_motility(*pCD, cd_node, microenvironment, definitions);
	configure_secretion_and_interactions(*pCD, cd_node, microenvironment, definitions);

	// set up custom data
	const auto node = cd_node.get( "custom_data" );
	for (const auto& [name, node1] : node.members())
	{

		// units
		std::string units = node1.get( "units").as_string();
		std::vector<double> values; // ( length, 0.0 );

		// conserved quantity
		bool conserved = node1.get( "conserved").as_bool();

		// get value(s)
		std::string str_values = node1.get("value").as_string();
		csv_to_vector( str_values.c_str() , values );

		// add variable if cell defaults
		// if the custom data is not yet found, add it
		// first, try scalar
		if( values.size() == 1 )
		{
			// find the variable
			int n = pCD->custom_data.find_variable_index( name );
			// if it exists, overwrite
			if( n > -1 )
			{
				pCD->custom_data[n] = values[0];
				pCD->custom_data.set_scalar_conserved(n, conserved);
			}
			// otherwise, add
			else
			{ pCD->custom_data.add_variable(name, units, values[0], conserved); }
		}
		// or vector
		else
		{
			// find the variable
			int n = pCD->custom_data.find_vector_variable_index( name );
			// if it exists, overwrite
			if( n > -1 )
			{
				pCD->custom_data.vector_value(n) = std::move(values);
				pCD->custom_data.set_vector_conserved(n, conserved);
			}
			// otherwise, add
			else
			{ pCD->custom_data.add_vector_variable(name, units, values, conserved); }
		}

		// set conserved attribute
	}

	return pCD;
}

void configure_cell_definitions(Config_Node root, Microenvironment& microenvironment, Cell_Definitions& definitions)
{
	const auto options = root.get("options");
	default_cell_definition(definitions).behavior.virtual_wall = options.get("virtual_wall_at_domain_edge").as_bool();
	const bool legacy_defaults = options.get("legacy_cell_defaults_copy").as_bool();
	const auto definitions_config = root.get("cell_definitions").items();
	if (definitions_config.empty())
		throw std::invalid_argument("Model configuration requires at least one cell definition");
	prebuild_cell_definition_index_maps(definitions_config, definitions);
	for (const auto definition : definitions_config)
	{
		std::cout << "Processing " << definition.get("name").as_string() << " ... " << std::endl;
		initialize_cell_definition(definition, legacy_defaults, microenvironment, definitions);
		build_cell_definitions_maps(definitions);
	}
}

int find_cell_definition_index(const Cell_Definitions& definitions, std::string search_string)
{
	auto search = definitions.cell_definition_indices_by_name.find( search_string );
	// safety first!
	if( search != definitions.cell_definition_indices_by_name.end() )
	{
		// if the target is found, set the appropriate rate
		return search->second;
	}
	return -1;
}


int find_cell_definition_index(const Cell_Definitions& definitions, int search_type)
{
	auto search = definitions.cell_definition_indices_by_type.find( search_type );
	// safety first!
	if( search != definitions.cell_definition_indices_by_type.end() )
	{
		// if the target is found, set the appropriate rate
		return search->second;
	}
	return -1;
}



};
