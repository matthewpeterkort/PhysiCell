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

void configure_secretion_and_interactions(Cell_Definition& cell, Config_Node cd_node,
                                          Microenvironment& microenvironment, const Cell_Definitions& definitions)
{
    Config_Node node;
	// secretion

	node = cd_node.get( "phenotype" );
	node = node.get( "secretion" );
	if( node )
	{
		Secretion* pS = &(cell.phenotype.secretion);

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
				std::ostringstream message;
				message << "Error: attempted to set secretion/uptake/export for \""
					<< substrate_name << "\", which was not found in the microenvironment." << std::endl
				<< "       Please double-check your substrate name in the config file." << std::endl;
				throw std::invalid_argument(message.str());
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
		Cell_Interactions* pCI = &(cell.phenotype.cell_interactions);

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
			auto search = definitions.cell_definition_indices_by_name.find( target_name );
			// safety first!
			if( search != definitions.cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate
				int target_index = search->second;
				std::string target_name_check = search->first;
				pCI->live_phagocytosis_rates[target_index] = node_lpcr.get("value").as_double();
			}
			else
			{
				std::cout << "Warning: When processing the " << cell.name << " cell definition: " << std::endl
				<< "\tCould not find cell type " << target_name << " for phagocytosis." << std::endl
				<< "\tIgnoring this standard_models().live phagocytosis rate!" << std::endl << std::endl;
			}
		}

		// effector attack rates
		for (const auto node_ar : node.get("attack_rates").items())
		{
			// get the name of the target cell type
			std::string target_name = node_ar.get( "name").as_string();
			// now find its index
			auto search = definitions.cell_definition_indices_by_name.find( target_name );
			// safety first!
			if( search != definitions.cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate
				int target_index = search->second;
				std::string target_name_check = search->first;
				pCI->attack_rates[target_index] = node_ar.get("value").as_double();
			}
			else
			{
				std::cout << "Warning: When processing the " << cell.name << " cell definition: " << std::endl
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
			auto search = definitions.cell_definition_indices_by_name.find( target_name );
			// safety first!
			if( search != definitions.cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate
				int target_index = search->second;
				std::string target_name_check = search->first;
				pCI->fusion_rates[target_index] = node_fr.get("value").as_double();
			}
			else
			{
				std::cout << "Warning: When processing the " << cell.name << " cell definition: " << std::endl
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
		Cell_Transformations * pCT = &(cell.phenotype.cell_transformations);

		// transformation rates
		for (const auto node_tr : node.get("transformation_rates").items())
		{
			// get the name of the target cell type
			std::string target_name = node_tr.get( "name").as_string();
			// now find its index
			auto search = definitions.cell_definition_indices_by_name.find( target_name );
			// safety first!
			if( search != definitions.cell_definition_indices_by_name.end() )
			{
				// if the target is found, set the appropriate rate
				int target_index = search->second;
				std::string target_name_check = search->first;

				double transformation_rate = node_tr.get("value").as_double();
				if( target_name == cell.name && transformation_rate > 1e-16 )
				{
					std::cout << "Warning: When processing the " << cell.name << " cell definition: " << std::endl
					<< "\tTransformation from " << cell.name << " to " << target_name << " is not allowed." << std::endl
					<< "\tIgnoring this cell transformation rate!" << std::endl << std::endl;
				}
				else
				{ pCT->transformation_rates[target_index] = transformation_rate; }
			}
			else
			{
				std::cout << "Warning: When processing the " << cell.name << " cell definition: " << std::endl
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
		Cell_Integrity *pCI = &(cell.phenotype.cell_integrity);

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

}


} // namespace PhysiCell
