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

#include "PhysiCell_cell.h"
#include "PhysiCell_cell_container.h"
#include "PhysiCell_utilities.h"
#include "PhysiCell_constants.h"
#include "../BioFVM/BioFVM_vector.h" 

#include<limits.h>

#include <signal.h>  // for segfault

#include <algorithm>
#include <stdexcept>
#include <iterator>
#include <unordered_set>

namespace PhysiCell{

std::unordered_map<std::string,Cell_Definition*> cell_definitions_by_name;
std::unordered_map<int,Cell_Definition*> cell_definitions_by_type;
std::vector<Cell_Definition*> cell_definitions_by_index;

std::unordered_map<std::string,int> cell_definition_indices_by_name;
std::unordered_map<int,int> cell_definition_indices_by_type;

Cell_Definition::Cell_Definition()
{
	// set the microenvironment pointer
	pMicroenvironment = NULL;
	if( BioFVM::get_default_microenvironment() != NULL )
	{ pMicroenvironment = BioFVM::get_default_microenvironment(); }

//	extern std::unordered_map<std::string,int> cell_definition_indices_by_name;
//	int number_of_cell_defs = cell_definition_indices_by_name.size();

	// set up the default parameters
		// the default Cell_Parameters constructor should take care of this
		
	type = 0;
	name = "unnamed";

	is_movable = true;

		
	// set up the default custom data
		// the default Custom_Cell_Data constructor should take care of this
		
	// new March 2022 : make sure Cell_Interactions and Cell_Transformations
	// 					are appropriately sized. Same on motiltiy.
	phenotype.cell_interactions.sync_to_cell_definitions();
	phenotype.cell_transformations.sync_to_cell_definitions();
	phenotype.cycle.asymmetric_division.sync_to_cell_definitions();
	phenotype.motility.sync_to_current_microenvironment();
	phenotype.mechanics.sync_to_cell_definitions();

	cell_definitions_by_index.push_back( this );

	return;
}

Cell_Definition::Cell_Definition( Cell_Definition& cd )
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
	
	cell_definitions_by_index.push_back( this );
	
	return; 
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
	// cell_definitions_by_index.push_back( this );
	
	return *this;
}

Cell_Definition cell_defaults;

static bool cell_definitions_by_name_constructed = false;

static void prebuild_cell_definition_index_maps(const std::vector<Config_Node>& definitions)
{
	for (std::size_t index = 0; index < definitions.size(); ++index)
	{
		const auto definition = definitions[index];
		const int id = definition.require("ID").as_int();
		const std::string name = definition.require("name").as_string();
		if (id < 0 || name.empty())
			throw std::invalid_argument("Cell definitions require a nonnegative ID and a name");
		if (!cell_definition_indices_by_name.emplace(name, index).second ||
		    !cell_definition_indices_by_type.emplace(id, index).second)
			throw std::invalid_argument("Duplicate cell definition name or ID for " + name);
	}
}

void build_cell_definitions_maps( void )
{
//	cell_definitions_by_name.
//	cell_definitions_by_index

	for( int n=0; n < cell_definitions_by_index.size() ; n++ )
	{
		Cell_Definition* pCD = cell_definitions_by_index[n]; 
		cell_definitions_by_name[ pCD->name ] = pCD; 
		cell_definitions_by_type[ pCD->type ] = pCD; 
		
		cell_definition_indices_by_name[ pCD->name ] = n; 
		cell_definition_indices_by_type[ pCD->type ] = n; 
	}

	cell_definitions_by_name_constructed = true; 
	
	return;
}

Cell_Definition* find_cell_definition( std::string search_string )
{
	// if the registry isn't built yet, then do it! 
	if( cell_definitions_by_name_constructed == false )
	{
		build_cell_definitions_maps(); 
	}
	
	Cell_Definition* output = NULL;
	if( cell_definitions_by_name.count( search_string ) > 0 )
	{ 
		output = cell_definitions_by_name.find( search_string )->second; 
	} 
	
	if( output == NULL )
	{
		std::cout << "Warning! Cell_Definition for " << search_string << " not found!" << std::endl; 
	}
	
	return output; 	
}

Cell_Definition* find_cell_definition( int search_type )
{
	// if the registry isn't built yet, then do it! 
	if( cell_definitions_by_name_constructed == false )
	{
		build_cell_definitions_maps(); 
	}
	
	Cell_Definition* output = NULL;
	if( cell_definitions_by_type.count( search_type ) > 0 )
	{ 
		output = cell_definitions_by_type.find( search_type )->second; 
	} 
	
	if( output == NULL )
	{
		std::cout << "Warning! Cell_Definition for " << search_type << " not found!" << std::endl; 
	}
	
	return output; 	
}

Cell_Definition& get_cell_definition( std::string search_string )
{
	// if the registry isn't built yet, then do it! 
	if( cell_definitions_by_name_constructed == false )
	{
		build_cell_definitions_maps(); 
	}
	
	if( cell_definitions_by_name.count( search_string ) > 0 )
	{ 
		return *(cell_definitions_by_name.find( search_string )->second ); 
	} 
	
	std::cout << "Warning! Cell_Definition for " << search_string << " not found!" << std::endl; 
	std::cout << "Returning the default cell definition instead ... " << std::endl; 
	
	return cell_defaults; 	
}

Cell_Definition& get_cell_definition( int search_type )
{
	// if the registry isn't built yet, then do it! 
	if( cell_definitions_by_name_constructed == false )
	{
		build_cell_definitions_maps(); 
	}
	
	if( cell_definitions_by_type.count( search_type ) > 0 )
	{ 
		return *(cell_definitions_by_type.find( search_type )->second); 
	} 
	
	std::cout << "Warning! Cell_Definition for " << search_type << " not found!" << std::endl; 
	std::cout << "Returning the default cell definition instead ... " << std::endl; 
	
	return cell_defaults; 	
}

static Cell_Definition* initialize_cell_definition(Config_Node cd_node, bool legacy_defaults)
{
	Cell_Definition* pCD; 
	
	// if this is not "default" then create a new one 
	if( std::strcmp( cd_node.get( "name" ).as_string() , "default" ) != 0
	    && cd_node.get("ID").as_int() != 0 )
	{ pCD = new Cell_Definition; }
	else
	{ pCD = &cell_defaults; }
	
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
	{ pParent = find_cell_definition( cd_node.get( "parent_type" ).as_string() ); }
	// if it's not the default and no parent stated, inherit from default 
	bool use_default_as_parent_without_specifying = false; 
	if( pParent == NULL && pCD != &cell_defaults )
	{
		pParent = &cell_defaults; 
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
	// If we copied from cell_defaults and also wrote 
	// more properties to cell defaults, we have messed up 
	// some of the rates that are assumed to start at zero. 
	// So, let's overwrite with zeros. 
	if( use_default_as_parent_without_specifying )
	{

		const bool disable_bugfix = legacy_defaults;

		if( disable_bugfix == false )
		{
			int number_of_substrates = microenvironment.density_names.size(); 
			int number_of_cell_defs = cell_definition_indices_by_name.size(); 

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
	pCD->pMicroenvironment = NULL;
	if( BioFVM::get_default_microenvironment() != NULL )
	{ pCD->pMicroenvironment = BioFVM::get_default_microenvironment(); }

	// figure out if this ought to be 2D
	if( default_microenvironment_options.simulate_2D )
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
	pCD->phenotype.cell_interactions.sync_to_cell_definitions(); 
	pCD->phenotype.cell_transformations.sync_to_cell_definitions(); 
	pCD->phenotype.cycle.asymmetric_division.sync_to_cell_definitions();
	pCD->phenotype.mechanics.sync_to_cell_definitions(); 
	
	// set the reference phenotype 
	Config_Node node = cd_node.get( "phenotype" );

	// set up the cell cycle 
	// make sure the standard cycle models are defined 
	create_standard_cycle_and_death_models();

	node = node.get( "cycle" );
	if( node )
	{
		int model; // = node.get("code").as_int() ;
		if( strlen( node.get("code").as_string() ) > 0 )
		{ model = node.get("code").as_int(); }
		else
		{ model = find_cycle_model_code( node.get("name").as_string() ); }
		if( model < 0 )
		{ 
			std::cout << "Error. Unable to identify cycle model " 
				<< node.get("name").as_string()
				<< " (" << node.get("code").as_string() << ")" << std::endl;
			exit(-1);
		}		
		
		// Set the model, but only if it was specified. 
		if( strlen( node.get("code").as_string() ) > 0 )
		{
			// set the model 
			//switch( model )   // do not use a switch stmt to avoid compile errors related to "static const int" on various compilers
			if (model == PhysiCell_constants::advanced_Ki67_cycle_model)
            {
                pCD->cycle_model = Ki67_advanced;
            }
			else if (model == PhysiCell_constants::basic_Ki67_cycle_model)
            {
                pCD->cycle_model = Ki67_basic;
            }
            else if (model == PhysiCell_constants::flow_cytometry_cycle_model) 
            {
                pCD->cycle_model = flow_cytometry_cycle_model;
            }
            else if (model == PhysiCell_constants::live_apoptotic_cycle_model) // ?
            {
                pCD->cycle_model = live;  // ?
                std::cout << "Warning: live_apoptotic_cycle_model not directly supported." << std::endl		
                            << "         Substituting live cells model. Set death rates=0." << std::endl; 
            }
            else if (model == PhysiCell_constants::total_cells_cycle_model) 
            {
                pCD->cycle_model = live;
                std::cout << "Warning: total_cells_cycle_model not directly supported." << std::endl		
                            << "         Substituting live cells model. Set death rates=0." << std::endl; 
            }
            else if (model == PhysiCell_constants::live_cells_cycle_model) 
            {
                pCD->cycle_model = live;
            }
            else if (model == PhysiCell_constants::flow_cytometry_separated_cycle_model) 
            {
                pCD->cycle_model = flow_cytometry_separated_cycle_model;
            }
            else if (model == PhysiCell_constants::cycling_quiescent_model) 
            {
                pCD->cycle_model = cycling_quiescent;
            }
            else
            {
                std::cout << "Warning: Unknown cycle model " << std::endl;
                exit(-1); 
            }
			pCD->phenotype.cycle.sync_to_cycle_model( pCD->cycle_model );
		}
		
		// now, if we inherited from another cell, AND 
		// if that parent type has the same cylce model, 
		// then overwrite with their transition rates 
		
		if( pParent != NULL )
		{
			if( pCD->phenotype.cycle.model().code == pParent->phenotype.cycle.model().code )
			{
				std::cout << "copying data ... " << std::endl; 
				std::cout<< pParent->name << " to " << pCD->name << std::endl; 
				pCD->phenotype.cycle.data = pParent->phenotype.cycle.data; 
			}
		}
		
		// set the transition rates 
		const auto transitions = node.get("phase_transition_rates");
		if (transitions)
		{
			for (const auto node : transitions.items())
			{
				// which rate 
				int start = node.get("start_index").as_int();
				int end = node.get("end_index").as_int();
				// fixed duration? 
				bool fixed = false; 
				if( node.get( "fixed_duration" ) )
				{ fixed = node.get("fixed_duration").as_bool(); }
				// actual value of transition rate 
				double value = node.get("value").as_double();
				
				// set the transition rate 
				pCD->phenotype.cycle.data.transition_rate(start,end) = value; 
				// set it to fixed / non-fixed 
				pCD->phenotype.cycle.model().phase_link(start,end).fixed_duration = fixed; 
				
			}
		}
		
		node = cd_node.get( "phenotype" );
		node = node.get( "cycle" );
		// Check for phase durations (as an alternative to transition rates)
		if (const auto durations = node.get("phase_durations"))
		{
			for (const auto node : durations.items())
			{
				// which duration? 
				int start = node.get("index").as_int();
				// fixed duration? 
				bool fixed = false; 
				if( node.get( "fixed_duration" ) )
				{ fixed = node.get("fixed_duration").as_bool(); }
				// actual value of the duration 
				double value = node.get("value").as_double();
				
				// set the transition rate 
				pCD->phenotype.cycle.data.exit_rate(start) = 1.0 / (value+1e-16); 
				// set it to fixed / non-fixed 
				pCD->phenotype.cycle.model().phase_links[start][0].fixed_duration = fixed; 
				
			}
		}

		node = cd_node.get( "phenotype" );
		node = node.get( "cycle" );
		node = node.get( "standard_asymmetric_division" );
		if( node && node.get("enabled").as_bool() )
		{
			Asymmetric_Division *pAD = &(pCD->phenotype.cycle.asymmetric_division);

			// asymmetric division rates
			for (const auto node_adp : node.get("probabilities").items())
			{
				// get the name of the target cell type
				std::string target_name = node_adp.get("name").as_string();
				// now find its index
				auto search = cell_definition_indices_by_name.find(target_name);
				// safety first!
				if( search != cell_definition_indices_by_name.end() )
				{
					// if the target is found, set the appropriate rate
					int target_index = search->second;

					double asymmetric_division_probability = node_adp.get("value").as_double();
					pAD->asymmetric_division_probabilities[target_index] = asymmetric_division_probability;
				}
				else
				{
					std::cout << "Error: When processing the " << pCD->name << " cell definition: " << std::endl
						<< "\tCould not find cell type " << target_name << " for asymmetric division." << std::endl
						<< "\tRemove this cell type from the asymmetric division probabilities!" << std::endl << std::endl;
					exit(-1);
				}
			}
			std::cout << "Asymmetric division probabilities for " << pCD->name << ": ";
			for (int i = 0; i < pAD->asymmetric_division_probabilities.size(); i++)
			{
				std::cout << pAD->asymmetric_division_probabilities[i] << " ";
			}
			std::cout << std::endl;
			pCD->behavior.asymmetric_division = true;
		}
	}
	
	// here's what it ***should*** do: 
	// parse the model, get its code 
	// look for that model 
	// if the model is not yet there, then add it
	// otherwise, modify properties of that model 
	
	// set up the death models 
//	int death_model_index = 0; 
	node = cd_node.get( "phenotype" );
	node = node.get( "death" );
	if( node )
	{
		for (const auto model_node : node.items())
		{
			node = model_node;

			int model; // = node.get("code").as_int() ;
			if( strlen( node.get("code").as_string() ) > 0 )
			{ model = node.get("code").as_int(); }
			else
			{ model = find_cycle_model_code( node.get("name").as_string() ); }
			if( model < 0 )
			{ 
				std::cout << "Error. Unable to identify death model " 
					<< node.get("name").as_string()
					<< " (" << node.get("code").as_string() << ")" << std::endl;
				exit(-1);
			}		

			
			// check: is that death model already there? 
			
			Death* pD = &( pCD->phenotype.death ); 
			int death_index = pD->find_death_model_index( model );
			bool death_model_already_exists = false; 
			if( pD->rates.size() > death_index )
			{
				if( pD->model(death_index).code == model )
				{ death_model_already_exists = true; } 
			}
			
			// add the death model and its death rate 

			const double rate = node.get("death_rate").as_double();

			// get death model parameters 
			
			Death_Parameters death_params; 
			// if there is a parent and we already found this model, 
			// start with the inherited parameters 
			if( death_model_already_exists && pParent != NULL )
			{
				death_params = pParent->phenotype.death.parameters(death_index);
			}

			if( node.get("parameters" ) )
			{
				node = node.get( "parameters" );
			
				// only read these parameters if they are specified. 
				
				Config_Node node_temp = node.get( "unlysed_fluid_change_rate" );
				if( node_temp )
				{ death_params.unlysed_fluid_change_rate = node_temp.as_double(); }

				node_temp = node.get( "lysed_fluid_change_rate" );
				if( node_temp )
				{ death_params.lysed_fluid_change_rate = node_temp.as_double(); }
			
				node_temp = node.get( "cytoplasmic_biomass_change_rate" );
				if( node_temp )
				{ death_params.cytoplasmic_biomass_change_rate = node_temp.as_double(); }

				node_temp = node.get( "nuclear_biomass_change_rate" );
				if( node_temp )
				{ death_params.nuclear_biomass_change_rate = node_temp.as_double(); }

				node_temp = node.get( "calcification_rate" );
				if( node_temp )
				{ death_params.calcification_rate = node_temp.as_double(); }

				node_temp = node.get( "relative_rupture_volume" );
				if( node_temp )
				{ death_params.relative_rupture_volume = node_temp.as_double(); }

				node_temp = node.get( "lysed_fluid_change_rate" );
				if( node_temp )
				{ death_params.lysed_fluid_change_rate = node_temp.as_double(); }

	//			death_params.time_units = 
	//				get_string_attribute_value( node, "unlysed_fluid_change_rate", "units" ); 
				
				node = model_node;
			}
					
			// set the model 
			// if the model already exists, just overwrite the parameters 
            if (model == PhysiCell_constants::apoptosis_death_model) 
            {
//					pCD->phenotype.death.add_death_model( rate , &apoptosis , apoptosis_parameters );
                if( death_model_already_exists == false )
                {
                    pCD->phenotype.death.add_death_model( rate , &apoptosis , death_params ); 
                    death_index = pD->find_death_model_index( model );
                }
                else
                {
                    pD->set_parameters(death_index, death_params);
                    pCD->phenotype.death.rates[death_index] = rate; 
                }
            }
            else if (model == PhysiCell_constants::necrosis_death_model) 
            {
                // set necrosis parameters 
//					pCD->phenotype.death.add_death_model( rate , &necrosis , necrosis_parameters );
                if( death_model_already_exists == false )
                {
                    pCD->phenotype.death.add_death_model( rate , &necrosis , death_params ); 
                    death_index = pD->find_death_model_index( model );
                }
                else
                {
                    pD->set_parameters(death_index, death_params);
                    pCD->phenotype.death.rates[death_index] = rate; 						
                }
            }
            else if (model == PhysiCell_constants::autophagy_death_model) 
            {
                std::cout << "Warning: autophagy_death_model not yet supported." << std::endl		
                            << "         Skipping this model." << std::endl; 
            }
            else 
            {
                std::cout << "Warning: Unknown death model " << std::endl;
                exit(-1); 
            }
			
			// now get transition rates within the death model 
			// set the rates 
			// node = node.get( "transition_rates" );
			
			
			Config_Node node_death_transitions = node.get( "phase_transition_rates" );
			if( node.get( "transition_rates" ) )
			{
				node_death_transitions = node.get("transition_rates");
				std::cout << "Warning: " << "transition_rates"
					<< " is deprecated. Use death.model.phase_transition_rates." 
					<< std::endl; 				
			}
			
			
			if( node_death_transitions )
			{
				for (const auto node1 : node_death_transitions.items())
				{
					// which rate 
					int start = node1.get("start_index").as_int();
					int end = node1.get("end_index").as_int();
					// fixed duration? 
					bool fixed = false; 
					if( node1.get( "fixed_duration" ) )
					{ fixed = node1.get("fixed_duration").as_bool(); }
					// actual value of transition rate 
					double value = node1.get("value").as_double();
					
					// set the transition rate 
					pD->model(death_index).transition_rate(start,end) = value;
					// set it to fixed / non-fixed 
					pD->model(death_index).phase_link(start,end).fixed_duration = fixed;
					
				}
			}	

			if( node.get( "phase_durations" ) )
			{
				for (const auto node : node.get("phase_durations").items())
				{
					// which duration? 
					int start = node.get("index").as_int();
					// fixed duration? 
					bool fixed = false; 
					if( node.get( "fixed_duration" ) )
					{ fixed = node.get("fixed_duration").as_bool(); }
					// actual value of the duration 
					double value = node.get("value").as_double();
					
					// set the transition rate 
					pD->model(death_index).data.exit_rate(start)
						= 1.0 / (value+1e-16); 
					// set it to fixed / non-fixed 
					pD->model(death_index).phase_links[start][0].fixed_duration
						= fixed; 
					
				}
				
			}				
			
		}
		
	}
	
	// volume 
	node = cd_node.get( "phenotype" );
	node = node.get( "volume" );
	if( node )
	{
		Volume* pV = &(pCD->phenotype.volume);
		
		Config_Node node_vol = node.get( "total" );
		if( node_vol )
		{ pV->total = node_vol.as_double(); }

		node_vol = node.get( "fluid_fraction" );
		if( node_vol )
		{ pV->fluid_fraction = node_vol.as_double(); }
		
		node_vol = node.get( "nuclear" );
		if( node_vol )
		{ pV->nuclear = node_vol.as_double(); }

		auto rates = pV->rates();
		bool has_rate_override = false;
		const auto read_rate = [&](const char* name, double& rate) {
			const auto field = node.get(name);
			if (field)
			{
				rate = field.as_double();
				has_rate_override = true;
			}
		};
		read_rate("fluid_change_rate", rates.fluid_change_rate);
		read_rate("cytoplasmic_biomass_change_rate", rates.cytoplasmic_biomass_change_rate);
		read_rate("nuclear_biomass_change_rate", rates.nuclear_biomass_change_rate);
		read_rate("calcification_rate", rates.calcification_rate);
		if (has_rate_override)
			pV->set_rates(std::make_shared<Volume_Rates>(rates));

		node_vol = node.get("calcified_fraction");
		if (node_vol)
			pV->calcified_fraction = node_vol.as_double();

		node_vol = node.get("relative_rupture_volume");
		if (node_vol)
			pCD->relative_rupture_volume = node_vol.as_double();

		// set all the parameters to be self-consistent 
		
		pV->fluid = pV->fluid_fraction * pV->total; 

		pV->nuclear_fluid = pV->fluid_fraction * pV->nuclear; 
		pV->nuclear_solid = pV->nuclear - pV->nuclear_fluid;

		pV->cytoplasmic = pV->total - pV->nuclear;
		pV->cytoplasmic_fluid = pV->fluid_fraction*pV->cytoplasmic; 
		pV->cytoplasmic_solid = pV->cytoplasmic - pV->cytoplasmic_fluid; 
		

		pV->target_solid_cytoplasmic = pV->cytoplasmic_solid;
		pV->target_solid_nuclear = pV->nuclear_solid;
		pV->target_fluid_fraction = pV->fluid_fraction;
		
		pV->target_cytoplasmic_to_nuclear_ratio = pV->cytoplasmic / (1e-16 + pV->nuclear);
		pV->rupture_volume = pCD->relative_rupture_volume * pV->total;


        // update the geometry (radius, etc.) for consistency 

        pCD->phenotype.geometry.update(pCD->phenotype.volume);
	}
	
	// mechanics 
	node = cd_node.get( "phenotype" );
	node = node.get( "mechanics" );
	if( node )
	{
		Mechanics* pM = &(pCD->phenotype.mechanics);
		
		Config_Node node_mech = node.get( "cell_cell_adhesion_strength" );
		if( node_mech )
		{ pM->cell_cell_adhesion_strength = node_mech.as_double(); }

		node_mech = node.get( "cell_BM_adhesion_strength" );
		if( node_mech )
		{ pM->cell_BM_adhesion_strength = node_mech.as_double(); }

		node_mech = node.get( "cell_cell_repulsion_strength" );
		if( node_mech )
		{ pM->cell_cell_repulsion_strength = node_mech.as_double(); }

		node_mech = node.get( "cell_BM_repulsion_strength" );
		if( node_mech )
		{ pM->cell_BM_repulsion_strength = node_mech.as_double(); }

		node_mech = node.get( "relative_maximum_adhesion_distance" );
		if( node_mech )
		{ pM->relative_maximum_adhesion_distance = node_mech.as_double(); }

		// cell adhesion affinities 
		node_mech = node.get( "cell_adhesion_affinities" );
		if( node_mech )
		{
			for (const auto node_mech : node_mech.items())
			{
				std::string target = node_mech.get("name").as_string();
				double value = node_mech.get("value").as_double() ;

				// find the target
				// if found, assign taht affinity 
				int ind = find_cell_definition_index( target ); 
				if( ind > -1 )
				{ pM->cell_adhesion_affinities[ind] = value; }
				else
				{ std::cout << "what?!?" << std::endl; }

			}
		}	

		node_mech = node.get( "options" );
		if( node_mech )
		{
			Config_Node node_mech1 = node_mech.get( "set_relative_equilibrium_distance" );
			if( node_mech1 )
			{
				if( node_mech1.get("enabled").as_bool() )
				{
					double temp = node_mech1.get("value").as_double();
					pM->set_relative_equilibrium_distance( temp ); 
				}
			}

			node_mech1 = node_mech.get( "set_absolute_equilibrium_distance" );
			if( node_mech1 )
			{
				if( node_mech1.get("enabled").as_bool() )
				{
					double temp = node_mech1.get("value").as_double();
					pM->set_absolute_equilibrium_distance( pCD->phenotype , temp ); 
				}
			}
		}

        node_mech = node.get( "attachment_elastic_constant" );
		if( node_mech )
		{ pM->attachment_elastic_constant = node_mech.as_double(); }
		std::cout << "  --------- attachment_elastic_constant = " << pM->attachment_elastic_constant << std::endl;

        node_mech = node.get( "attachment_rate" );
		if( node_mech )
		{ pM->attachment_rate = node_mech.as_double(); }

        node_mech = node.get( "detachment_rate" );
		if( node_mech )
		{ pM->detachment_rate = node_mech.as_double(); }

		node_mech = node.get( "maximum_number_of_attachments" );
		if ( node_mech )
		{ pM->maximum_number_of_attachments = node_mech.as_int(); }
	}
	
	// motility 
	node = cd_node.get( "phenotype" );
	node = node.get( "motility" );
	if( node )
	{
		Motility* pMot = &(pCD->phenotype.motility);
		
		Config_Node node_mot = node.get( "speed" );
		if( node_mot )
		{ pMot->migration_speed = node_mot.as_double(); }

		node_mot = node.get( "migration_bias" );
		if( node_mot )
		{ pMot->migration_bias = node_mot.as_double(); }

		node_mot = node.get( "persistence_time" );
		if( node_mot )
		{ pMot->persistence_time = node_mot.as_double(); }

		node_mot = node.get( "options" );
		if( node_mot )
		{
			// enable motility? 
			Config_Node node_mot1 = node_mot.get( "enabled" );
			if( node_mot1 )
			{
				pMot->is_motile = node_mot1.as_bool();
			}
			
			// restrict to 2D? 
			node_mot1 = node_mot.get( "use_2D" );
			if( node_mot1 )
			{
				pMot->restrict_to_2D = node_mot1.as_bool();
			}
			
			if( default_microenvironment_options.simulate_2D && pMot->restrict_to_2D == false )
			{
				std::cout << "Note: Overriding to set cell motility for " << pCD->name << " to 2D based on " 
						  << "microenvironment domain settings ... " << std::endl; 				
				pMot->restrict_to_2D = true; 
			}
			
			// automated chemotaxis setup 
			node_mot1 = node_mot.get( "chemotaxis" );
			if( node_mot1 )
			{
				// enabled? if so, set the standard chemotaxis function
				if( node_mot1.get("enabled").as_bool() )
				{
					pCD->behavior.motility_bias = gpu_motility_bias::single;
				}	
				
				// search for the right chemo index 
				
				std::string substrate_name = node_mot1.get("substrate").as_string();
				pMot->chemotaxis_index = microenvironment.find_density_index( substrate_name ); 
				if( pMot->chemotaxis_index < 0)
				{
					std::cout << __FUNCTION__ << ": Error: parsing phenotype:motility:options:chemotaxis:  invalid substrate" << std::endl; 
					std::cout << substrate_name << " was not found in the microenvironment. Please check for typos!" << std::endl << std::endl; 
					exit(-1); 
				}
				
				std::string actual_name = microenvironment.density_names[ pMot->chemotaxis_index ]; 
				
				// error check 
				if( std::strcmp( substrate_name.c_str() , actual_name.c_str() ) != 0 )
				{
					std::cout << "Error: attempted to set chemotaxis to \"" 
						<< substrate_name << "\", which was not found in the microenvironment." << std::endl 
					<< "       Please double-check your substrate name in the config file." << std::endl << std::endl; 
					exit(-1); 
				}
				
				// set the direction 
				
				pMot->chemotaxis_direction = node_mot1.get("direction").as_int();
				
				// std::cout << pMot->chemotaxis_direction << " * grad( " << actual_name << " )" << std::endl; 

			}

			// automated advanced chemotaxis setup 
			node_mot1 = node_mot.get( "advanced_chemotaxis" );
			if( node_mot1 )
			{
				// enabled? if so, set the standard chemotaxis function
				if( node_mot1.get("enabled").as_bool() )
				{
					if( pCD->behavior.motility_bias == gpu_motility_bias::single )
					{
						std::cout << "Warning: when processing motility for " << pCD->name << " cells: " << std::endl 
								 << "\tBoth chemotaxis and advanced_chemotaxis are enabled." << std::endl
						          << "\tThe settings for advanced_chemotaxis override those of chemotaxis." << std::endl; 
					}
					pCD->behavior.motility_bias = gpu_motility_bias::weighted;
					if( node_mot1.get("normalize_each_gradient").as_bool() )
					{ pCD->behavior.motility_bias = gpu_motility_bias::normalized_weighted; }
				}	

				// now process the chemotactic sensitivities 

				Config_Node node_cs = node_mot1.get( "chemotactic_sensitivities");
				if( node_cs  )
				{
					for (const auto node_cs : node_cs.items())
					{
						std::string substrate_name = node_cs.get( "substrate").as_string();
						int index = microenvironment.find_density_index( substrate_name ); 
						std::string actual_name = ""; 
						if( index > -1 )
						{ actual_name = microenvironment.density_names[ index ]; }
			
						// error check 
						if( std::strcmp( substrate_name.c_str() , actual_name.c_str() ) != 0 )						
						{
							std::cout << "Warning: when processing advanced chemotaxis for " << pCD->name << " cells: " << std::endl 
									  << "\tInvalid substrate " << substrate_name << " specified." << std::endl
						          	  << "\tIgnoring this invalid substrate in the chemotaxis function .. " << std::endl; 
						}
						else
						{ pCD->phenotype.motility.chemotactic_sensitivities[index] = node_cs.get("value").as_double(); }
					}

				}
				else
				{
					std::cout << "Warning: when processing motility for " << pCD->name << " cells: " << std::endl 
								<< "\tAdvanced chemotaxis requries chemotactic_sensitivities." << std::endl
								<< "\tBut you have none. Your migration bias will be the zero vector." << std::endl; 
				}

			}



		}

		// display summary for diagnostic help 
		if( pCD->behavior.motility_bias == gpu_motility_bias::single && pMot->is_motile == true )
		{
			std::cout << "Cells of type " << pCD->name << " use standard chemotaxis: " << std::endl 
			<< "\t d_bias (before normalization) = " << pMot->chemotaxis_direction << " * grad(" 
			<< microenvironment.density_names[pMot->chemotaxis_index] << ")" << std::endl; 
		}

		if( pCD->behavior.motility_bias == gpu_motility_bias::weighted && pMot->is_motile == true )
		{
			int number_of_substrates = microenvironment.density_names.size(); 

			std::cout << "Cells of type " << pCD->name << " use advanced chemotaxis: " << std::endl 
			<< "\t d_bias (before normalization) = " 
			<< pMot->chemotactic_sensitivities[0] << " * grad(" << microenvironment.density_names[0] << ")"; 

			for( int n=1; n < number_of_substrates; n++ )
			{ std::cout << " + " << pMot->chemotactic_sensitivities[n] << " * grad(" << microenvironment.density_names[n] << ")"; }
			std::cout << std::endl; 
		}		

		if( pCD->behavior.motility_bias == gpu_motility_bias::normalized_weighted && pMot->is_motile == true )
		{
			int number_of_substrates = microenvironment.density_names.size(); 

			std::cout << "Cells of type " << pCD->name << " use normalized advanced chemotaxis: " << std::endl 
			<< "\t d_bias (before normalization) = " 
			<< pMot->chemotactic_sensitivities[0] << " * grad(" << microenvironment.density_names[0] << ")" 
			<< " / ||grad(" << microenvironment.density_names[0] << ")||"; 

			for( int n=1; n < number_of_substrates; n++ )
			{
				std::cout << " + " << pMot->chemotactic_sensitivities[n] << " * grad(" << microenvironment.density_names[n] << ")"
				<< " / ||grad(" << microenvironment.density_names[n] << ")||"; 
			}
			std::cout << std::endl; 
		}		
	}

	// secretion
	
	node = cd_node.get( "phenotype" );
	node = node.get( "secretion" );
	if( node )
	{
		Secretion* pS = &(pCD->phenotype.secretion);
		
		// find the first substrate 
		for (const auto node_sec : node.items())
		{
			// which substrate? 
			
			std::string substrate_name = node_sec.get( "name").as_string();
			int index = microenvironment.find_density_index( substrate_name ); 
			std::string actual_name = microenvironment.density_names[ index ]; 
			
			// error check 
			if( std::strcmp( substrate_name.c_str() , actual_name.c_str() ) != 0 )
			{
				std::cout << "Error: attempted to set secretion/uptake/export for \"" 
					<< substrate_name << "\", which was not found in the microenvironment." << std::endl 
				<< "       Please double-check your substrate name in the config file." << std::endl << std::endl; 
				exit(-1); 
			}			
	
			// secretion rate
			Config_Node node_sec1 = node_sec.get( "secretion_rate" );
			if( node_sec1 )
			{ pS->secretion_rates[index] = node_sec1.as_double(); }
			
			// secretion target 
			node_sec1 = node_sec.get( "secretion_target" );
			if( node_sec1 )
			{ pS->saturation_densities[index] = node_sec1.as_double(); }
	
			// uptake rate 
			node_sec1 = node_sec.get( "uptake_rate" );
			if( node_sec1 )
			{ pS->uptake_rates[index] = node_sec1.as_double(); }
			
			// net export rate 
			node_sec1 = node_sec.get( "net_export_rate" );
			if( node_sec1 )
			{ pS->net_export_rates[index] = node_sec1.as_double(); }
			
		}
	}	

	// cell interactions 

	node = cd_node.get( "phenotype" );
	node = node.get( "cell_interactions" );
	if( node )
	{
		Cell_Interactions* pCI = &(pCD->phenotype.cell_interactions);

		// dead_phagocytosis_rate
		Config_Node node_dpr = node.get("dead_phagocytosis_rate");
		double dead_phagocytosis_rate = 0.0; 
		if( node_dpr )
		{
			// pCI->dead_phagocytosis_rate = node_dpr.as_double();
			dead_phagocytosis_rate = node_dpr.as_double();
		}
/*
		pCI->apoptotic_phagocytosis_rate = pCI->dead_phagocytosis_rate; 
		pCI->necrotic_phagocytosis_rate = pCI->dead_phagocytosis_rate; 
		pCI->other_dead_phagocytosis_rate = pCI->dead_phagocytosis_rate; 
*/
		pCI->apoptotic_phagocytosis_rate = dead_phagocytosis_rate; 
		pCI->necrotic_phagocytosis_rate = dead_phagocytosis_rate; 
		pCI->other_dead_phagocytosis_rate = dead_phagocytosis_rate; 

		// if specific apoptotic rate is specified, overwrite 
		Config_Node node_apr = node.get("apoptotic_phagocytosis_rate");
		if( node_apr )
		{ pCI->apoptotic_phagocytosis_rate = node_apr.as_double();  }

		// if specific necrotic rate is specified, overwrite 
		Config_Node node_npr = node.get("necrotic_phagocytosis_rate");
		if( node_npr )
		{ pCI->necrotic_phagocytosis_rate = node_npr.as_double();  }

		// if specific necrotic rate is specified, overwrite 
		Config_Node node_odpr = node.get("other_dead_phagocytosis_rate");
		if( node_odpr )
		{ pCI->other_dead_phagocytosis_rate = node_odpr.as_double();  }

		// live phagocytosis rates 
		for (const auto node_lpcr : node.get("live_phagocytosis_rates").items())
		{
			// get the name of the target cell type
			std::string target_name = node_lpcr.get( "name").as_string();
			// now find its index 
			auto search = cell_definition_indices_by_name.find( target_name );
			// safety first! 
			if( search != cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate 
				int target_index = search->second; 
				std::string target_name_check = search->first; 
				pCI->live_phagocytosis_rates[target_index] = node_lpcr.get("value").as_double();
			}
			else
			{
				std::cout << "Warning: When processing the " << pCD->name << " cell definition: " << std::endl 
				<< "\tCould not find cell type " << target_name << " for phagocytosis." << std::endl
				<< "\tIgnoring this live phagocytosis rate!" << std::endl << std::endl; 
			}
		}

		// effector attack rates 
		for (const auto node_ar : node.get("attack_rates").items())
		{
			// get the name of the target cell type
			std::string target_name = node_ar.get( "name").as_string();
			// now find its index 
			auto search = cell_definition_indices_by_name.find( target_name );
			// safety first! 
			if( search != cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate 
				int target_index = search->second; 
				std::string target_name_check = search->first; 
				pCI->attack_rates[target_index] = node_ar.get("value").as_double();
			}
			else
			{
				std::cout << "Warning: When processing the " << pCD->name << " cell definition: " << std::endl 
				<< "\tCould not find cell type " << target_name << " for cell attack." << std::endl
				<< "\tIgnoring this cell attack rate!" << std::endl << std::endl; 
			}
		}

		// damage_rate
		Config_Node node_dr = node.get("attack_damage_rate");
		pCI->attack_damage_rate = node_dr.as_double();

		// attack_duration
		Config_Node node_ad = node.get("attack_duration");
		pCI->attack_duration = node_ad.as_double();

		// fusion_rates 
		for (const auto node_fr : node.get("fusion_rates").items())
		{
			// get the name of the target cell type
			std::string target_name = node_fr.get( "name").as_string();
			// now find its index 
			auto search = cell_definition_indices_by_name.find( target_name );
			// safety first! 
			if( search != cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate 
				int target_index = search->second; 
				std::string target_name_check = search->first; 
				pCI->fusion_rates[target_index] = node_fr.get("value").as_double();
			}
			else
			{
				std::cout << "Warning: When processing the " << pCD->name << " cell definition: " << std::endl 
				<< "\tCould not find cell type " << target_name << " for cell fusion." << std::endl
				<< "\tIgnoring this cell fusion rate!" << std::endl << std::endl; 
			}
		}
	}	

	// cell_transformations>
    //            <transformation_rate

	node = cd_node.get( "phenotype" );
	node = node.get( "cell_transformations" );
	if( node )
	{
		Cell_Transformations * pCT = &(pCD->phenotype.cell_transformations);

		// transformation rates 
		for (const auto node_tr : node.get("transformation_rates").items())
		{
			// get the name of the target cell type
			std::string target_name = node_tr.get( "name").as_string();
			// now find its index 
			auto search = cell_definition_indices_by_name.find( target_name );
			// safety first! 
			if( search != cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate 
				int target_index = search->second; 
				std::string target_name_check = search->first; 

				double transformation_rate = node_tr.get("value").as_double();
				if( target_name == pCD->name && transformation_rate > 1e-16 )
				{
					std::cout << "Warning: When processing the " << pCD->name << " cell definition: " << std::endl 
					<< "\tTransformation from " << pCD->name << " to " << target_name << " is not allowed." << std::endl
					<< "\tIgnoring this cell transformation rate!" << std::endl << std::endl; 
				}
				else
				{ pCT->transformation_rates[target_index] = transformation_rate; }
			}
			else
			{
				std::cout << "Warning: When processing the " << pCD->name << " cell definition: " << std::endl 
				<< "\tCould not find cell type " << target_name << " for cell transformation." << std::endl
				<< "\tIgnoring this cell transformation rate!" << std::endl << std::endl; 
			}
		}

	}

	// cell integrity 
	node = cd_node.get( "phenotype" );
	node = node.get( "cell_integrity" );
	if( node )
	{
		Cell_Integrity *pCI = &(pCD->phenotype.cell_integrity);

		Config_Node node_dr = node.get("damage_rate");
		if( node_dr )
		{ pCI->damage_rate = node_dr.as_double(); }

		Config_Node node_drr = node.get("damage_repair_rate");
		if( node_drr )
		{ pCI->damage_repair_rate = node_drr.as_double(); }
	}

	if (cd_node.get("phenotype").get("intracellular"))
	{
		throw std::runtime_error("Intracellular models are unsupported");
	}

	// set up custom data 
	node = cd_node.get( "custom_data" );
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

void configure_cell_definitions(Config_Node root)
{
	const auto options = root.get("options");
	cell_defaults.behavior.virtual_wall = options.get("virtual_wall_at_domain_edge").as_bool();
	const bool legacy_defaults = options.get("legacy_cell_defaults_copy").as_bool();
	const auto definitions = root.get("cell_definitions").items();
	if (definitions.empty())
		throw std::invalid_argument("Model configuration requires at least one cell definition");
	prebuild_cell_definition_index_maps(definitions);
	for (const auto definition : definitions)
	{
		std::cout << "Processing " << definition.get("name").as_string() << " ... " << std::endl;
		initialize_cell_definition(definition, legacy_defaults);
		build_cell_definitions_maps();
	}
}

int find_cell_definition_index( std::string search_string )
{
	auto search = cell_definition_indices_by_name.find( search_string );
	// safety first! 
	if( search != cell_definition_indices_by_name.end() )
	{
		// if the target is found, set the appropriate rate 
		return search->second; 
	}
	return -1; 
}


int find_cell_definition_index( int search_type )
{	
	auto search = cell_definition_indices_by_type.find( search_type );
	// safety first! 
	if( search != cell_definition_indices_by_type.end() )
	{
		// if the target is found, set the appropriate rate 
		return search->second; 
	}
	return -1; 
}  



};
