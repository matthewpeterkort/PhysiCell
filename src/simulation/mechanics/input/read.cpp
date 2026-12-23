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

#include "simulation/field/host/microenvironment.h"
#include "simulation/cell/input/cell_config.h"
#include "simulation/cell/model/constants.h"
#include "simulation/numerics/vector_math.h"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

using namespace BioFVM;

namespace PhysiCell {

void configure_volume_mechanics_motility(Cell_Definition& cell, Config_Node cd_node,
                                         Microenvironment& microenvironment, const Cell_Definitions& definitions)
{
    Config_Node node;
	// volume
	node = cd_node.get( "phenotype" );
	node = node.get( "volume" );
	if( node )
	{
		Volume* pV = &(cell.phenotype.volume);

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
			cell.relative_rupture_volume = node_vol.as_double();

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
		pV->rupture_volume = cell.relative_rupture_volume * pV->total;


        // update the geometry (radius, etc.) for consistency

        cell.phenotype.geometry.update(cell.phenotype.volume);
	}

	// mechanics
	node = cd_node.get( "phenotype" );
	node = node.get( "mechanics" );
	if( node )
	{
		Mechanics* pM = &(cell.phenotype.mechanics);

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
				int ind = definitions.declared_index(target);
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
					pM->set_absolute_equilibrium_distance( cell.phenotype , temp );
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
		Motility* pMot = &(cell.phenotype.motility);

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

			if( microenvironment.options.simulate_2D && pMot->restrict_to_2D == false )
			{
				std::cout << "Note: Overriding to set cell motility for " << cell.name << " to 2D based on "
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
					cell.behavior.motility_bias = Motility_Bias::single;
				}

				// search for the right chemo index

				std::string substrate_name = node_mot1.get("substrate").as_string();
				pMot->chemotaxis_index = microenvironment.find_density_index( substrate_name );
				if( pMot->chemotaxis_index < 0)
				{
					std::ostringstream message;
					message << __FUNCTION__ << ": Error: parsing phenotype:motility:options:chemotaxis:  invalid substrate" << std::endl;
					message << substrate_name << " was not found in the microenvironment. Please check for typos!" << std::endl;
					throw std::invalid_argument(message.str());
				}

				std::string actual_name = microenvironment.density_names[ pMot->chemotaxis_index ];

				// error check
				if( std::strcmp( substrate_name.c_str() , actual_name.c_str() ) != 0 )
				{
					std::ostringstream message;
					message << "Error: attempted to set chemotaxis to \""
						<< substrate_name << "\", which was not found in the microenvironment." << std::endl
					<< "       Please double-check your substrate name in the config file." << std::endl;
					throw std::invalid_argument(message.str());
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
					if( cell.behavior.motility_bias == Motility_Bias::single )
					{
						std::cout << "Warning: when processing motility for " << cell.name << " cells: " << std::endl
								 << "\tBoth chemotaxis and advanced_chemotaxis are enabled." << std::endl
						          << "\tThe settings for advanced_chemotaxis override those of chemotaxis." << std::endl;
					}
					cell.behavior.motility_bias = Motility_Bias::weighted;
					if( node_mot1.get("normalize_each_gradient").as_bool() )
					{ cell.behavior.motility_bias = Motility_Bias::normalized_weighted; }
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
							std::cout << "Warning: when processing advanced chemotaxis for " << cell.name << " cells: " << std::endl
									  << "\tInvalid substrate " << substrate_name << " specified." << std::endl
							  << "\tIgnoring this invalid substrate in the chemotaxis function .. " << std::endl;
						}
						else
						{ cell.phenotype.motility.chemotactic_sensitivities[index] = node_cs.get("value").as_double(); }
					}

				}
				else
				{
					std::cout << "Warning: when processing motility for " << cell.name << " cells: " << std::endl
								<< "\tAdvanced chemotaxis requries chemotactic_sensitivities." << std::endl
								<< "\tBut you have none. Your migration bias will be the zero vector." << std::endl;
				}

			}



		}

		// display summary for diagnostic help
		if( cell.behavior.motility_bias == Motility_Bias::single && pMot->is_motile == true )
		{
			std::cout << "Cells of type " << cell.name << " use standard chemotaxis: " << std::endl
			<< "\t d_bias (before normalization) = " << pMot->chemotaxis_direction << " * grad("
			<< microenvironment.density_names[pMot->chemotaxis_index] << ")" << std::endl;
		}

		if( cell.behavior.motility_bias == Motility_Bias::weighted && pMot->is_motile == true )
		{
			int number_of_substrates = microenvironment.density_names.size();

			std::cout << "Cells of type " << cell.name << " use advanced chemotaxis: " << std::endl
			<< "\t d_bias (before normalization) = "
			<< pMot->chemotactic_sensitivities[0] << " * grad(" << microenvironment.density_names[0] << ")";

			for( int n=1; n < number_of_substrates; n++ )
			{ std::cout << " + " << pMot->chemotactic_sensitivities[n] << " * grad(" << microenvironment.density_names[n] << ")"; }
			std::cout << std::endl;
		}

		if( cell.behavior.motility_bias == Motility_Bias::normalized_weighted && pMot->is_motile == true )
		{
			int number_of_substrates = microenvironment.density_names.size();

			std::cout << "Cells of type " << cell.name << " use normalized advanced chemotaxis: " << std::endl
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

}



} // namespace PhysiCell
