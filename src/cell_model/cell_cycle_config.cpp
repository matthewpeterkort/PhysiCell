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

#include "cell_config.h"
#include "utilities.h"
#include "constants.h"
#include "microenvironment/vector.h"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

using namespace BioFVM;

namespace PhysiCell {

void configure_cycle_and_death(Cell_Definition& cell, Cell_Definition* pParent,
                               Config_Node cd_node, const Cell_Definitions& definitions)
{
    Config_Node node = cd_node.get("phenotype");
	// set up the cell cycle
	// make sure the standard cycle models are defined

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
			std::ostringstream message;
			message << "Error. Unable to identify cycle model "
				<< node.get("name").as_string()
				<< " (" << node.get("code").as_string() << ")";
			throw std::invalid_argument(message.str());
		}

		// Set the model, but only if it was specified.
		if( strlen( node.get("code").as_string() ) > 0 )
		{
			// set the model
			//switch( model )   // do not use a switch stmt to avoid compile errors related to "static const int" on various compilers
			if (model == PhysiCell_constants::advanced_Ki67_cycle_model)
            {
                cell.cycle_model = standard_models().Ki67_advanced;
            }
			else if (model == PhysiCell_constants::basic_Ki67_cycle_model)
            {
                cell.cycle_model = standard_models().Ki67_basic;
            }
            else if (model == PhysiCell_constants::flow_cytometry_cycle_model)
            {
                cell.cycle_model = standard_models().flow_cytometry_cycle_model;
            }
            else if (model == PhysiCell_constants::live_apoptotic_cycle_model) // ?
            {
                cell.cycle_model = standard_models().live;  // ?
                std::cout << "Warning: live_apoptotic_cycle_model not directly supported." << std::endl
                            << "         Substituting standard_models().live cells model. Set death rates=0." << std::endl;
            }
            else if (model == PhysiCell_constants::total_cells_cycle_model)
            {
                cell.cycle_model = standard_models().live;
                std::cout << "Warning: total_cells_cycle_model not directly supported." << std::endl
                            << "         Substituting standard_models().live cells model. Set death rates=0." << std::endl;
            }
            else if (model == PhysiCell_constants::live_cells_cycle_model)
            {
                cell.cycle_model = standard_models().live;
            }
            else if (model == PhysiCell_constants::flow_cytometry_separated_cycle_model)
            {
                cell.cycle_model = standard_models().flow_cytometry_separated_cycle_model;
            }
            else if (model == PhysiCell_constants::cycling_quiescent_model)
            {
                cell.cycle_model = standard_models().cycling_quiescent;
            }
            else
            {
                std::ostringstream message;
                message << "Warning: Unknown cycle model ";
                throw std::invalid_argument(message.str());
            }
			cell.phenotype.cycle.sync_to_cycle_model( cell.cycle_model );
		}

		// now, if we inherited from another cell, AND
		// if that parent type has the same cylce model,
		// then overwrite with their transition rates

		if( pParent != NULL )
		{
			if( cell.phenotype.cycle.model().code == pParent->phenotype.cycle.model().code )
			{
				std::cout << "copying data ... " << std::endl;
				std::cout<< pParent->name << " to " << cell.name << std::endl;
				cell.phenotype.cycle.data = pParent->phenotype.cycle.data;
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
				cell.phenotype.cycle.data.transition_rate(start,end) = value;
				// set it to fixed / non-fixed
				cell.phenotype.cycle.model().phase_link(start,end).fixed_duration = fixed;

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
				cell.phenotype.cycle.data.exit_rate(start) = 1.0 / (value+1e-16);
				// set it to fixed / non-fixed
				cell.phenotype.cycle.model().phase_links[start][0].fixed_duration = fixed;

			}
		}

		node = cd_node.get( "phenotype" );
		node = node.get( "cycle" );
		node = node.get( "standard_asymmetric_division" );
		if( node && node.get("enabled").as_bool() )
		{
			Asymmetric_Division *pAD = &(cell.phenotype.cycle.asymmetric_division);

			// asymmetric division rates
			for (const auto node_adp : node.get("probabilities").items())
			{
				// get the name of the target cell type
				std::string target_name = node_adp.get("name").as_string();
				// now find its index
				auto search = definitions.cell_definition_indices_by_name.find(target_name);
				// safety first!
				if( search != definitions.cell_definition_indices_by_name.end() )
				{
					// if the target is found, set the appropriate rate
					int target_index = search->second;

					double asymmetric_division_probability = node_adp.get("value").as_double();
					pAD->asymmetric_division_probabilities[target_index] = asymmetric_division_probability;
				}
				else
				{
					std::ostringstream message;
					message << "Error: When processing the " << cell.name << " cell definition: " << std::endl
						<< "\tCould not find cell type " << target_name << " for asymmetric division." << std::endl
						<< "\tRemove this cell type from the asymmetric division probabilities!" << std::endl;
					throw std::invalid_argument(message.str());
				}
			}
			std::cout << "Asymmetric division probabilities for " << cell.name << ": ";
			for (int i = 0; i < pAD->asymmetric_division_probabilities.size(); i++)
			{
				std::cout << pAD->asymmetric_division_probabilities[i] << " ";
			}
			std::cout << std::endl;
			cell.behavior.asymmetric_division = true;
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
				std::ostringstream message;
				message << "Error. Unable to identify death model "
					<< node.get("name").as_string()
					<< " (" << node.get("code").as_string() << ")";
				throw std::invalid_argument(message.str());
			}


			// check: is that death model already there?

			Death* pD = &( cell.phenotype.death );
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
//					cell.phenotype.death.add_death_model( rate , &apoptosis , apoptosis_parameters );
                if( death_model_already_exists == false )
                {
                    cell.phenotype.death.add_death_model( rate , &standard_models().apoptosis , death_params );
                    death_index = pD->find_death_model_index( model );
                }
                else
                {
                    pD->set_parameters(death_index, death_params);
                    cell.phenotype.death.rates[death_index] = rate;
                }
            }
            else if (model == PhysiCell_constants::necrosis_death_model)
            {
                // set necrosis parameters
//					cell.phenotype.death.add_death_model( rate , &necrosis , necrosis_parameters );
                if( death_model_already_exists == false )
                {
                    cell.phenotype.death.add_death_model( rate , &standard_models().necrosis , death_params );
                    death_index = pD->find_death_model_index( model );
                }
                else
                {
                    pD->set_parameters(death_index, death_params);
                    cell.phenotype.death.rates[death_index] = rate;
                }
            }
            else if (model == PhysiCell_constants::autophagy_death_model)
            {
                std::cout << "Warning: autophagy_death_model not yet supported." << std::endl
                            << "         Skipping this model." << std::endl;
            }
            else
            {
                std::ostringstream message;
                message << "Warning: Unknown death model ";
                throw std::invalid_argument(message.str());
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
					pD->edit_model(death_index).transition_rate(start,end) = value;
					// set it to fixed / non-fixed
					pD->edit_model(death_index).phase_link(start,end).fixed_duration = fixed;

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
					pD->edit_model(death_index).data.exit_rate(start)
						= 1.0 / (value+1e-16);
					// set it to fixed / non-fixed
					pD->edit_model(death_index).phase_links[start][0].fixed_duration
						= fixed;

				}

			}

		}

	}

}



} // namespace PhysiCell
