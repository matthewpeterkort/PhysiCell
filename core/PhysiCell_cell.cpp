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

void prebuild_cell_definition_index_maps( void )
{
	// look in config file 
	extern pugi::xml_node physicell_config_root; 
	// find the start of cell definitions 
	pugi::xml_node node = physicell_config_root.child( "cell_definitions" ); 
	
	// find the first cell definition 
	node = node.child( "cell_definition" ); 
	
	// We won't declare and build the cell definitions just yet. 
	// All we want to do is know in advance the IDs and names 
	// of all cell definitions, so we can appropriately size 
	// Cell_Interactions and Cell_Transformations in the phenotype 
	// when we set up the cell definitions. 
	
	int n = 0; 
	while( node )
	{
		int ID = node.attribute( "ID" ).as_int();  
		std::string type_name = node.attribute( "name" ).value();   

		std::cout << "Pre-processing type " << ID << " named " << type_name << std::endl; 
		
//		cell_definitions_by_name[ type_name ] = pCD; 
//		cell_definitions_by_type[ pCD->type ] = pCD; 
		
		cell_definition_indices_by_name[ type_name ] = n; 
		cell_definition_indices_by_type[ ID ] = n; 
		
		node = node.next_sibling( "cell_definition" ); 
		n++; 
	}	
	
	return; 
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

Cell_Definition* initialize_cell_definition_from_pugixml( pugi::xml_node cd_node )
{
	Cell_Definition* pCD; 
	
	// if this is not "default" then create a new one 
	if( std::strcmp( cd_node.attribute( "name" ).value() , "default" ) != 0 
	    && std::strcmp( cd_node.attribute( "ID" ).value() , "0" ) != 0 )
	{ pCD = new Cell_Definition; }
	else
	{ pCD = &cell_defaults; }
	
	// set the name 
	pCD->name = cd_node.attribute("name").value();
	
	// set the ID 
	if( cd_node.attribute("ID" ) )
	{ pCD->type = cd_node.attribute("ID").as_int(); }
	else
	{ pCD->type = -1; } 

	// get the parent definition (if any) 
	Cell_Definition* pParent = NULL;
	if( cd_node.attribute( "parent_type" ) )
	{ pParent = find_cell_definition( cd_node.attribute( "parent_type" ).value() ); }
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
		pCD->name = cd_node.attribute("name").value();
		pCD->type = cd_node.attribute("ID").as_int(); 
	} 

	/* bugfix on April 24, 2022 */ 
	// If we copied from cell_defaults and also wrote 
	// more properties to cell defaults, we have messed up 
	// some of the rates that are assumed to start at zero. 
	// So, let's overwrite with zeros. 
	if( use_default_as_parent_without_specifying )
	{

		pugi::xml_node node_options = xml_find_node( physicell_config_root , "options" ); 
		bool disable_bugfix = false; 
		if( node_options )
		{ disable_bugfix = xml_get_bool_value( node_options, "legacy_cell_defaults_copy" ); }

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
	pugi::xml_node node = cd_node.child( "phenotype" ); 

	// set up the cell cycle 
	// make sure the standard cycle models are defined 
	create_standard_cycle_and_death_models();

	node = node.child( "cycle" ); 
	if( node )
	{
		int model; // = node.attribute("code").as_int() ; 
		if( strlen( node.attribute("code").as_string() ) > 0 )
		{ model = node.attribute("code").as_int(); }
		else
		{ model = find_cycle_model_code( node.attribute("name").as_string() ); } 
		if( model < 0 )
		{ 
			std::cout << "Error. Unable to identify cycle model " 
				<< node.attribute("name").value() 
				<< " (" << node.attribute("code").value() << ")" << std::endl;
			exit(-1);
		}		
		
		// Set the model, but only if it was specified. 
		if( strlen( node.attribute("code").value() ) > 0 )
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
		if( node.child( "phase_transition_rates" ) )
		{ node = node.child( "phase_transition_rates" ); }
		if( node.child( "transition_rates" ) )
		{
			node = node.child( "transition_rates" ); 
			std::cout << "Warning: " << node.name() << " is deprecated. Use cycle.phase_transition_rates." 
				<< std::endl; 
		}
		if( node )
		{
			node = node.child( "rate");
			while( node )
			{
				// which rate 
				int start = node.attribute("start_index").as_int(); 
				int end = node.attribute("end_index").as_int(); 
				// fixed duration? 
				bool fixed = false; 
				if( node.attribute( "fixed_duration" ) )
				{ fixed = node.attribute("fixed_duration").as_bool(); }
				// actual value of transition rate 
				double value = xml_get_my_double_value( node ); 
				
				// set the transition rate 
				pCD->phenotype.cycle.data.transition_rate(start,end) = value; 
				// set it to fixed / non-fixed 
				pCD->phenotype.cycle.model().phase_link(start,end).fixed_duration = fixed; 
				
				node = node.next_sibling( "rate" ); 
			}
		}
		
		node = cd_node.child( "phenotype" );
		node = node.child( "cycle" ); 
		// Check for phase durations (as an alternative to transition rates)
		if( node.child( "phase_durations" ) )
		{ node = node.child( "phase_durations" ); }
		if( node )
		{
			node = node.child( "duration");
			while( node )
			{
				// which duration? 
				int start = node.attribute("index").as_int(); 
				// fixed duration? 
				bool fixed = false; 
				if( node.attribute( "fixed_duration" ) )
				{ fixed = node.attribute("fixed_duration").as_bool(); }
				// actual value of the duration 
				double value = xml_get_my_double_value( node ); 
				
				// set the transition rate 
				pCD->phenotype.cycle.data.exit_rate(start) = 1.0 / (value+1e-16); 
				// set it to fixed / non-fixed 
				pCD->phenotype.cycle.model().phase_links[start][0].fixed_duration = fixed; 
				
				node = node.next_sibling( "duration" ); 
			}
		}

		node = cd_node.child( "phenotype" );
		node = node.child( "cycle" );
		node = node.child( "standard_asymmetric_division" );
		if( node && node.attribute("enabled").as_bool() )
		{
			Asymmetric_Division *pAD = &(pCD->phenotype.cycle.asymmetric_division);

			// asymmetric division rates
			pugi::xml_node node_adp = node.child( "asymmetric_division_probability");
			while (node_adp)
			{
				// get the name of the target cell type
				std::string target_name = node_adp.attribute("name").value();
				// now find its index
				auto search = cell_definition_indices_by_name.find(target_name);
				// safety first!
				if( search != cell_definition_indices_by_name.end() )
				{
					// if the target is found, set the appropriate rate
					int target_index = search->second;

					double asymmetric_division_probability = xml_get_my_double_value(node_adp);
					pAD->asymmetric_division_probabilities[target_index] = asymmetric_division_probability;
				}
				else
				{
					std::cout << "Error: When processing the " << pCD->name << " cell definition: " << std::endl
						<< "\tCould not find cell type " << target_name << " for asymmetric division." << std::endl
						<< "\tRemove this cell type from the asymmetric division probabilities!" << std::endl << std::endl;
					exit(-1);
				}
				node_adp = node_adp.next_sibling("asymmetric_division_probability");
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
	node = cd_node.child( "phenotype" );
	node = node.child( "death" ); 
	if( node )
	{
		pugi::xml_node model_node = node.child( "model" );
		while( model_node )
		{
			node = model_node;

			int model; // = node.attribute("code").as_int() ; 
			if( strlen( node.attribute("code").as_string() ) > 0 )
			{ model = node.attribute("code").as_int(); }
			else
			{ model = find_cycle_model_code( node.attribute("name").as_string() ); } 
			if( model < 0 )
			{ 
				std::cout << "Error. Unable to identify death model " 
					<< node.attribute("name").value() 
					<< " (" << node.attribute("code").value() << ")" << std::endl;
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

			if( node.child( "death_rate" ) )
			{
				node = node.child( "death_rate" ); 
			}
			if( node.child( "rate" ) )
			{
				node = node.child( "rate" ); 
				std::cout << "Warning: " << node.name() << " is deprecated. Use death.model.death_rate." 
					<< std::endl; 
			}
			double rate = xml_get_my_double_value(node);
			node = node.parent();
			
			// get death model parameters 
			
			Death_Parameters death_params; 
			// if there is a parent and we already found this model, 
			// start with the inherited parameters 
			if( death_model_already_exists && pParent != NULL )
			{
				death_params = pParent->phenotype.death.parameters(death_index);
			}

			if( node.child("parameters" ) )
			{
				node = node.child( "parameters" );
			
				// only read these parameters if they are specified. 
				
				pugi::xml_node node_temp = node.child( "unlysed_fluid_change_rate" );
				if( node_temp )
				{ death_params.unlysed_fluid_change_rate = xml_get_my_double_value( node_temp ); }

				node_temp = node.child( "lysed_fluid_change_rate" );
				if( node_temp )
				{ death_params.lysed_fluid_change_rate = xml_get_my_double_value( node_temp ); }
			
				node_temp = node.child( "cytoplasmic_biomass_change_rate" );
				if( node_temp )
				{ death_params.cytoplasmic_biomass_change_rate = xml_get_my_double_value( node_temp ); }

				node_temp = node.child( "nuclear_biomass_change_rate" );
				if( node_temp )
				{ death_params.nuclear_biomass_change_rate = xml_get_my_double_value( node_temp ); }

				node_temp = node.child( "calcification_rate" );
				if( node_temp )
				{ death_params.calcification_rate = xml_get_my_double_value( node_temp ); }

				node_temp = node.child( "relative_rupture_volume" );
				if( node_temp )
				{ death_params.relative_rupture_volume = xml_get_my_double_value( node_temp ); }

				node_temp = node.child( "lysed_fluid_change_rate" );
				if( node_temp )
				{ death_params.lysed_fluid_change_rate = xml_get_my_double_value( node_temp ); }

	//			death_params.time_units = 
	//				get_string_attribute_value( node, "unlysed_fluid_change_rate", "units" ); 
				
				node = node.parent(); 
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
			// node = node.child( "transition_rates" );
			
			
			pugi::xml_node node_death_transitions = node.child( "phase_transition_rates" ); 
			if( node.child( "transition_rates" ) )
			{
				node_death_transitions = node.child("transition_rates");
				std::cout << "Warning: " << node_death_transitions.name() 
					<< " is deprecated. Use death.model.phase_transition_rates." 
					<< std::endl; 				
			}
			
			
			if( node_death_transitions )
			{
				pugi::xml_node node1 = node_death_transitions.child( "rate");
				while( node1 )
				{
					// which rate 
					int start = node1.attribute("start_index").as_int(); 
					int end = node1.attribute("end_index").as_int(); 
					// fixed duration? 
					bool fixed = false; 
					if( node1.attribute( "fixed_duration" ) )
					{ fixed = node1.attribute("fixed_duration").as_bool(); }
					// actual value of transition rate 
					double value = xml_get_my_double_value( node1 ); 
					
					// set the transition rate 
					pD->model(death_index).transition_rate(start,end) = value;
					// set it to fixed / non-fixed 
					pD->model(death_index).phase_link(start,end).fixed_duration = fixed;
					
					node1 = node1.next_sibling( "rate" ); 
				}
			}	

			if( node.child( "phase_durations" ) )
			{
				node = node.child("phase_durations"); // phase durations
				node = node.child( "duration" ); // duration
				while( node )
				{
					// which duration? 
					int start = node.attribute("index").as_int(); 
					// fixed duration? 
					bool fixed = false; 
					if( node.attribute( "fixed_duration" ) )
					{ fixed = node.attribute("fixed_duration").as_bool(); }
					// actual value of the duration 
					double value = xml_get_my_double_value( node ); 
					
					// set the transition rate 
					pD->model(death_index).data.exit_rate(start)
						= 1.0 / (value+1e-16); 
					// set it to fixed / non-fixed 
					pD->model(death_index).phase_links[start][0].fixed_duration
						= fixed; 
					
					node = node.next_sibling( "duration" ); 
				}
				
				node = node.parent(); // phase_durations 
				node = node.parent(); // model 
			}				
			
			model_node = model_node.next_sibling( "model" ); 
		}
		
	}
	
	// volume 
	node = cd_node.child( "phenotype" );
	node = node.child( "volume" ); 
	if( node )
	{
		Volume* pV = &(pCD->phenotype.volume);
		
		pugi::xml_node node_vol = node.child( "total" );
		if( node_vol )
		{ pV->total = xml_get_my_double_value( node_vol ); }

		node_vol = node.child( "fluid_fraction" );
		if( node_vol )
		{ pV->fluid_fraction = xml_get_my_double_value( node_vol ); }
		
		node_vol = node.child( "nuclear" );
		if( node_vol )
		{ pV->nuclear = xml_get_my_double_value( node_vol ); }

		auto rates = pV->rates();
		bool has_rate_override = false;
		const auto read_rate = [&](const char* name, double& rate) {
			const auto field = node.child(name);
			if (field)
			{
				rate = xml_get_my_double_value(field);
				has_rate_override = true;
			}
		};
		read_rate("fluid_change_rate", rates.fluid_change_rate);
		read_rate("cytoplasmic_biomass_change_rate", rates.cytoplasmic_biomass_change_rate);
		read_rate("nuclear_biomass_change_rate", rates.nuclear_biomass_change_rate);
		read_rate("calcification_rate", rates.calcification_rate);
		if (has_rate_override)
			pV->set_rates(std::make_shared<Volume_Rates>(rates));

		node_vol = node.child("calcified_fraction");
		if (node_vol)
			pV->calcified_fraction = xml_get_my_double_value(node_vol);

		node_vol = node.child("relative_rupture_volume");
		if (node_vol)
			pCD->relative_rupture_volume = xml_get_my_double_value(node_vol);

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
	node = cd_node.child( "phenotype" );
	node = node.child( "mechanics" ); 
	if( node )
	{
		Mechanics* pM = &(pCD->phenotype.mechanics);
		
		pugi::xml_node node_mech = node.child( "cell_cell_adhesion_strength" );
		if( node_mech )
		{ pM->cell_cell_adhesion_strength = xml_get_my_double_value( node_mech ); }	

		node_mech = node.child( "cell_BM_adhesion_strength" );
		if( node_mech )
		{ pM->cell_BM_adhesion_strength = xml_get_my_double_value( node_mech ); }	

		node_mech = node.child( "cell_cell_repulsion_strength" );
		if( node_mech )
		{ pM->cell_cell_repulsion_strength = xml_get_my_double_value( node_mech ); }	

		node_mech = node.child( "cell_BM_repulsion_strength" );
		if( node_mech )
		{ pM->cell_BM_repulsion_strength = xml_get_my_double_value( node_mech ); }	

		node_mech = node.child( "relative_maximum_adhesion_distance" );
		if( node_mech )
		{ pM->relative_maximum_adhesion_distance = xml_get_my_double_value( node_mech ); }	

		// cell adhesion affinities 
		node_mech = node.child( "cell_adhesion_affinities" );
		if( node_mech )
		{
			node_mech = node_mech.child("cell_adhesion_affinity"); 
			while( node_mech )
			{
				std::string target = node_mech.attribute("name").value(); 
				double value = xml_get_my_double_value( node_mech ) ; 

				// find the target
				// if found, assign taht affinity 
				int ind = find_cell_definition_index( target ); 
				if( ind > -1 )
				{ pM->cell_adhesion_affinities[ind] = value; }
				else
				{ std::cout << "what?!?" << std::endl; }

				node_mech = node_mech.next_sibling( "cell_adhesion_affinity"); 
			}
		}	

		node_mech = node.child( "options" );
		if( node_mech )
		{
			pugi::xml_node node_mech1 = node_mech.child( "set_relative_equilibrium_distance" ); 
			if( node_mech1 )
			{
				if( node_mech1.attribute("enabled").as_bool() )
				{
					double temp = xml_get_my_double_value( node_mech1 ); 
					pM->set_relative_equilibrium_distance( temp ); 
				}
			}

			node_mech1 = node_mech.child( "set_absolute_equilibrium_distance" ); 
			if( node_mech1 )
			{
				if( node_mech1.attribute("enabled").as_bool() )
				{
					double temp = xml_get_my_double_value( node_mech1 ); 
					pM->set_absolute_equilibrium_distance( pCD->phenotype , temp ); 
				}
			}
		}

        node_mech = node.child( "attachment_elastic_constant" );
		if( node_mech )
		{ pM->attachment_elastic_constant = xml_get_my_double_value( node_mech ); }
		std::cout << "  --------- attachment_elastic_constant = " << pM->attachment_elastic_constant << std::endl;

        node_mech = node.child( "attachment_rate" );
		if( node_mech )
		{ pM->attachment_rate = xml_get_my_double_value( node_mech ); }	

        node_mech = node.child( "detachment_rate" );
		if( node_mech )
		{ pM->detachment_rate = xml_get_my_double_value( node_mech ); }	

		node_mech = node.child( "maximum_number_of_attachments" );
		if ( node_mech )
		{ pM->maximum_number_of_attachments = xml_get_my_int_value( node_mech ); }
	}
	
	// motility 
	node = cd_node.child( "phenotype" );
	node = node.child( "motility" ); 
	if( node )
	{
		Motility* pMot = &(pCD->phenotype.motility);
		
		pugi::xml_node node_mot = node.child( "speed" );
		if( node_mot )
		{ pMot->migration_speed = xml_get_my_double_value( node_mot ); }	

		node_mot = node.child( "migration_bias" );
		if( node_mot )
		{ pMot->migration_bias = xml_get_my_double_value( node_mot ); }	

		node_mot = node.child( "persistence_time" );
		if( node_mot )
		{ pMot->persistence_time = xml_get_my_double_value( node_mot ); }	

		node_mot = node.child( "options" );
		if( node_mot )
		{
			// enable motility? 
			pugi::xml_node node_mot1 = node_mot.child( "enabled" ); 
			if( node_mot1 )
			{
				pMot->is_motile = xml_get_my_bool_value( node_mot1 ); 
			}
			
			// restrict to 2D? 
			node_mot1 = node_mot.child( "use_2D" ); 
			if( node_mot1 )
			{
				pMot->restrict_to_2D = xml_get_my_bool_value( node_mot1 ); 
			}
			
			if( default_microenvironment_options.simulate_2D && pMot->restrict_to_2D == false )
			{
				std::cout << "Note: Overriding to set cell motility for " << pCD->name << " to 2D based on " 
						  << "microenvironment domain settings ... " << std::endl; 				
				pMot->restrict_to_2D = true; 
			}
			
			// automated chemotaxis setup 
			node_mot1 = node_mot.child( "chemotaxis" ); 
			if( node_mot1 )
			{
				// enabled? if so, set the standard chemotaxis function
				if( xml_get_bool_value( node_mot1, "enabled" ) )
				{
					pCD->behavior.motility_bias = gpu_motility_bias::single;
				}	
				
				// search for the right chemo index 
				
				std::string substrate_name = xml_get_string_value( node_mot1 , "substrate" ); 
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
				
				pMot->chemotaxis_direction = xml_get_int_value( node_mot1 , "direction" ); 
				
				// std::cout << pMot->chemotaxis_direction << " * grad( " << actual_name << " )" << std::endl; 

			}

			// automated advanced chemotaxis setup 
			node_mot1 = node_mot.child( "advanced_chemotaxis" ); 
			if( node_mot1 )
			{
				// enabled? if so, set the standard chemotaxis function
				if( xml_get_bool_value( node_mot1, "enabled" ) )
				{
					if( pCD->behavior.motility_bias == gpu_motility_bias::single )
					{
						std::cout << "Warning: when processing motility for " << pCD->name << " cells: " << std::endl 
								 << "\tBoth chemotaxis and advanced_chemotaxis are enabled." << std::endl
						          << "\tThe settings for advanced_chemotaxis override those of chemotaxis." << std::endl; 
					}
					pCD->behavior.motility_bias = gpu_motility_bias::weighted;
					if( xml_get_bool_value( node_mot1, "normalize_each_gradient" ) )
					{ pCD->behavior.motility_bias = gpu_motility_bias::normalized_weighted; }
				}	

				// now process the chemotactic sensitivities 

				pugi::xml_node node_cs = node_mot1.child( "chemotactic_sensitivities"); 
				if( node_cs  )
				{
					node_cs = node_cs.child("chemotactic_sensitivity"); 

					while( node_cs )
					{
						std::string substrate_name = node_cs.attribute( "substrate").value(); 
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
						{ pCD->phenotype.motility.chemotactic_sensitivities[index] = xml_get_my_double_value(node_cs); }
						node_cs = node_cs.next_sibling( "chemotactic_sensitivity" ); 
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
	
	node = cd_node.child( "phenotype" );
	node = node.child( "secretion" ); 
	if( node )
	{
		Secretion* pS = &(pCD->phenotype.secretion);
		
		// find the first substrate 
		pugi::xml_node node_sec = node.child( "substrate" );
		while( node_sec )
		{
			// which substrate? 
			
			std::string substrate_name = node_sec.attribute( "name").value(); 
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
			pugi::xml_node node_sec1 = node_sec.child( "secretion_rate" ); 
			if( node_sec1 )
			{ pS->secretion_rates[index] = xml_get_my_double_value( node_sec1 ); }
			
			// secretion target 
			node_sec1 = node_sec.child( "secretion_target" ); 
			if( node_sec1 )
			{ pS->saturation_densities[index] = xml_get_my_double_value( node_sec1 ); }
	
			// uptake rate 
			node_sec1 = node_sec.child( "uptake_rate" ); 
			if( node_sec1 )
			{ pS->uptake_rates[index] = xml_get_my_double_value( node_sec1 ); }
			
			// net export rate 
			node_sec1 = node_sec.child( "net_export_rate" ); 
			if( node_sec1 )
			{ pS->net_export_rates[index] = xml_get_my_double_value( node_sec1 ); }
			
			node_sec = node_sec.next_sibling( "substrate" ); 
		}
	}	

	// cell interactions 

	node = cd_node.child( "phenotype" );
	node = node.child( "cell_interactions" ); 
	if( node )
	{
		Cell_Interactions* pCI = &(pCD->phenotype.cell_interactions);

		// dead_phagocytosis_rate
		pugi::xml_node node_dpr = node.child("dead_phagocytosis_rate");
		double dead_phagocytosis_rate = 0.0; 
		if( node_dpr )
		{
			// pCI->dead_phagocytosis_rate = xml_get_my_double_value(node_dpr); 
			dead_phagocytosis_rate = xml_get_my_double_value(node_dpr); 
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
		pugi::xml_node node_apr = node.child("apoptotic_phagocytosis_rate"); 
		if( node_apr )
		{ pCI->apoptotic_phagocytosis_rate = xml_get_my_double_value(node_apr);  }

		// if specific necrotic rate is specified, overwrite 
		pugi::xml_node node_npr = node.child("necrotic_phagocytosis_rate"); 
		if( node_npr )
		{ pCI->necrotic_phagocytosis_rate = xml_get_my_double_value(node_npr);  }

		// if specific necrotic rate is specified, overwrite 
		pugi::xml_node node_odpr = node.child("other_dead_phagocytosis_rate"); 
		if( node_odpr )
		{ pCI->other_dead_phagocytosis_rate = xml_get_my_double_value(node_odpr);  }

		// live phagocytosis rates 
		pugi::xml_node node_lpcr = node.child( "live_phagocytosis_rates");
		if( node_lpcr )
		{ node_lpcr = node_lpcr.child( "phagocytosis_rate"); }
		while( node_lpcr )
		{
			// get the name of the target cell type
			std::string target_name = node_lpcr.attribute( "name").value(); 
			// now find its index 
			auto search = cell_definition_indices_by_name.find( target_name );
			// safety first! 
			if( search != cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate 
				int target_index = search->second; 
				std::string target_name_check = search->first; 
				pCI->live_phagocytosis_rates[target_index] = xml_get_my_double_value(node_lpcr); 
			}
			else
			{
				std::cout << "Warning: When processing the " << pCD->name << " cell definition: " << std::endl 
				<< "\tCould not find cell type " << target_name << " for phagocytosis." << std::endl
				<< "\tIgnoring this live phagocytosis rate!" << std::endl << std::endl; 
			}
			node_lpcr = node_lpcr.next_sibling( "phagocytosis_rate" ); 
		}

		// effector attack rates 
		pugi::xml_node node_ar = node.child( "attack_rates");
		if( node_ar )
		{ node_ar = node_ar.child( "attack_rate"); }
		while( node_ar )
		{
			// get the name of the target cell type
			std::string target_name = node_ar.attribute( "name").value(); 
			// now find its index 
			auto search = cell_definition_indices_by_name.find( target_name );
			// safety first! 
			if( search != cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate 
				int target_index = search->second; 
				std::string target_name_check = search->first; 
				pCI->attack_rates[target_index] = xml_get_my_double_value(node_ar); 
			}
			else
			{
				std::cout << "Warning: When processing the " << pCD->name << " cell definition: " << std::endl 
				<< "\tCould not find cell type " << target_name << " for cell attack." << std::endl
				<< "\tIgnoring this cell attack rate!" << std::endl << std::endl; 
			}
			node_ar = node_ar.next_sibling( "attack_rate" ); 
		}

		// damage_rate
		pugi::xml_node node_dr = node.child("attack_damage_rate");
		pCI->attack_damage_rate = xml_get_my_double_value(node_dr); 

		// attack_duration
		pugi::xml_node node_ad = node.child("attack_duration");
		pCI->attack_duration = xml_get_my_double_value(node_ad);

		// fusion_rates 
		pugi::xml_node node_fr = node.child( "fusion_rates");
		if( node_fr )
		{ node_fr = node_fr.child( "fusion_rate"); }
		while( node_fr )
		{
			// get the name of the target cell type
			std::string target_name = node_fr.attribute( "name").value(); 
			// now find its index 
			auto search = cell_definition_indices_by_name.find( target_name );
			// safety first! 
			if( search != cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate 
				int target_index = search->second; 
				std::string target_name_check = search->first; 
				pCI->fusion_rates[target_index] = xml_get_my_double_value(node_fr); 
			}
			else
			{
				std::cout << "Warning: When processing the " << pCD->name << " cell definition: " << std::endl 
				<< "\tCould not find cell type " << target_name << " for cell fusion." << std::endl
				<< "\tIgnoring this cell fusion rate!" << std::endl << std::endl; 
			}
			node_fr = node_fr.next_sibling( "fusion_rate" ); 
		}
	}	

	// cell_transformations>
    //            <transformation_rate

	node = cd_node.child( "phenotype" );
	node = node.child( "cell_transformations" ); 
	if( node )
	{
		Cell_Transformations * pCT = &(pCD->phenotype.cell_transformations);

		// transformation rates 
		pugi::xml_node node_tr = node.child( "transformation_rates");
		if( node_tr )
		{ node_tr = node_tr.child( "transformation_rate"); }
		while( node_tr )
		{
			// get the name of the target cell type
			std::string target_name = node_tr.attribute( "name").value(); 
			// now find its index 
			auto search = cell_definition_indices_by_name.find( target_name );
			// safety first! 
			if( search != cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate 
				int target_index = search->second; 
				std::string target_name_check = search->first; 

				double transformation_rate = xml_get_my_double_value(node_tr);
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
			node_tr = node_tr.next_sibling( "transformation_rate" ); 
		}

	}

	// cell integrity 
	node = cd_node.child( "phenotype" );
	node = node.child( "cell_integrity" ); 
	if( node )
	{
		Cell_Integrity *pCI = &(pCD->phenotype.cell_integrity);

		pugi::xml_node node_dr = node.child("damage_rate");
		if( node_dr )
		{ pCI->damage_rate = xml_get_my_double_value( node_dr ); }

		pugi::xml_node node_drr = node.child("damage_repair_rate");
		if( node_drr )
		{ pCI->damage_repair_rate = xml_get_my_double_value( node_drr ); }
	}

	if (cd_node.child("phenotype").child("intracellular"))
	{
		throw std::runtime_error("Intracellular models are unsupported");
	}

	// set up custom data 
	node = cd_node.child( "custom_data" );
	pugi::xml_node node1 = node.first_child(); 
	while( node1 )
	{
		// name of teh custom data 
		std::string name = xml_get_my_name( node1 ); 
		
		// units 
		std::string units = node1.attribute( "units").value(); 		
		std::vector<double> values; // ( length, 0.0 ); 

		// conserved quantity 
		bool conserved = node1.attribute( "conserved").as_bool(); 

		// get value(s)
		std::string str_values = xml_get_my_string_value( node1 ); 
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
		node1 = node1.next_sibling(); 
	}
	
	return pCD;
}

void initialize_cell_definitions_from_pugixml( pugi::xml_node root )
{
	pugi::xml_node node_options; 
	
	node_options = xml_find_node( root , "options" ); 
	if( node_options )
	{
		bool settings = 
			xml_get_bool_value( node_options, "virtual_wall_at_domain_edge" ); 
		if( settings )
		{
			std::cout << "virtual_wall_at_domain_edge: enabled" << std::endl; 
			cell_defaults.behavior.virtual_wall = true;
		}

	}
	
	// first, let's pre-build the map. 
	prebuild_cell_definition_index_maps(); 
	
	pugi::xml_node node = root.child( "cell_definitions" ); 
	
	node = node.child( "cell_definition" ); 
	
	while( node )
	{
		std::cout << "Processing " << node.attribute( "name" ).value() << " ... " << std::endl; 
		
		initialize_cell_definition_from_pugixml( node );	
		build_cell_definitions_maps(); 
		
		node = node.next_sibling( "cell_definition" ); 
	}
	
/*	
	// now, make sure cell_defaults gets synced correctly. 
	// It was declared long before we built this map, so it's not synced. 
	cell_defaults.phenotype.cell_interactions.sync_to_cell_definitions(); 
	cell_defaults.phenotype.cell_transformations.sync_to_cell_definitions(); 
*/	
	
//	build_cell_definitions_maps(); 
//	display_cell_definitions( std::cout ); 
	
	return; 
}	

void initialize_cell_definitions_from_pugixml( void )
{
	initialize_cell_definitions_from_pugixml( physicell_config_root );
	return; 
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
