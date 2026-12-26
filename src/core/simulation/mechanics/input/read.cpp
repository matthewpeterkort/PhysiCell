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

#include "io/input/model_fields.h"
#include "physicell_api/cell_generated.h"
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

void configure_volume_mechanics_motility(Cell_Definition& cell, const physicell_api::PhenotypeT& phenotype,
                                         Microenvironment& microenvironment, const Cell_Definitions& definitions)
{
	// volume
	if (const auto& node = phenotype.volume)
	{
		Volume* pV = &(cell.phenotype.volume);

		if (node->total) pV->total = *node->total;

		if (node->fluid_fraction) pV->fluid_fraction = *node->fluid_fraction;

		if (node->nuclear) pV->nuclear = *node->nuclear;

		auto rates = pV->rates();
		if (node->fluid_change_rate || node->cytoplasmic_biomass_change_rate ||
		    node->nuclear_biomass_change_rate || node->calcification_rate)
		{
			if (node->fluid_change_rate) rates.fluid_change_rate = *node->fluid_change_rate;
			if (node->cytoplasmic_biomass_change_rate) rates.cytoplasmic_biomass_change_rate = *node->cytoplasmic_biomass_change_rate;
			if (node->nuclear_biomass_change_rate) rates.nuclear_biomass_change_rate = *node->nuclear_biomass_change_rate;
			if (node->calcification_rate) rates.calcification_rate = *node->calcification_rate;
			pV->set_rates(std::make_shared<Volume_Rates>(rates));
		}

		if (node->calcified_fraction) pV->calcified_fraction = *node->calcified_fraction;
		if (node->relative_rupture_volume) cell.relative_rupture_volume = *node->relative_rupture_volume;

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
	if (const auto& node = phenotype.mechanics)
	{
		Mechanics* pM = &(cell.phenotype.mechanics);

		if (node->cell_cell_adhesion_strength) pM->cell_cell_adhesion_strength = *node->cell_cell_adhesion_strength;

		if (node->cell_BM_adhesion_strength) pM->cell_BM_adhesion_strength = *node->cell_BM_adhesion_strength;

		if (node->cell_cell_repulsion_strength) pM->cell_cell_repulsion_strength = *node->cell_cell_repulsion_strength;

		if (node->cell_BM_repulsion_strength) pM->cell_BM_repulsion_strength = *node->cell_BM_repulsion_strength;

		if (node->relative_maximum_adhesion_distance) pM->relative_maximum_adhesion_distance = *node->relative_maximum_adhesion_distance;

		for (const auto& affinity : node->cell_adhesion_affinities)
		{
			const int index = definitions.declared_index(affinity->name);
			if (index >= 0)
				pM->cell_adhesion_affinities[index] = affinity->value.value_or(0);
			else
				std::cout << "Unknown adhesion target " << affinity->name << std::endl;
		}

		if (const auto& options = node->options)
		{
			const auto& relative = options->set_relative_equilibrium_distance;
			if (relative && relative->enabled.value_or(false))
				pM->set_relative_equilibrium_distance(relative->value.value_or(0));
			const auto& absolute = options->set_absolute_equilibrium_distance;
			if (absolute && absolute->enabled.value_or(false))
				pM->set_absolute_equilibrium_distance(cell.phenotype, absolute->value.value_or(0));
		}

        if (node->attachment_elastic_constant) pM->attachment_elastic_constant = *node->attachment_elastic_constant;
		std::cout << "  --------- attachment_elastic_constant = " << pM->attachment_elastic_constant << std::endl;

        if (node->attachment_rate) pM->attachment_rate = *node->attachment_rate;

        if (node->detachment_rate) pM->detachment_rate = *node->detachment_rate;

		if (node->maximum_number_of_attachments)
			pM->maximum_number_of_attachments = checked_integer(*node->maximum_number_of_attachments);
	}

	// motility
	if (const auto& node = phenotype.motility)
	{
		Motility* pMot = &(cell.phenotype.motility);

		if (node->speed) pMot->migration_speed = *node->speed;

		if (node->migration_bias) pMot->migration_bias = *node->migration_bias;

		if (node->persistence_time) pMot->persistence_time = *node->persistence_time;

		if (const auto& options = node->options)
		{
			if (options->enabled) pMot->is_motile = *options->enabled;
			if (options->use_2D) pMot->restrict_to_2D = *options->use_2D;

			if( microenvironment.options.simulate_2D && pMot->restrict_to_2D == false )
			{
				std::cout << "Note: Overriding to set cell motility for " << cell.name << " to 2D based on "
						  << "microenvironment domain settings ... " << std::endl;
				pMot->restrict_to_2D = true;
			}

			// automated chemotaxis setup
			if (const auto& node_mot1 = options->chemotaxis)
			{
				// enabled? if so, set the standard chemotaxis function
				if( node_mot1->enabled.value_or(false) )
				{
					cell.behavior.motility_bias = Motility_Bias::single;
				}

				// search for the right chemo index

				std::string substrate_name = node_mot1->substrate;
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

				pMot->chemotaxis_direction = checked_integer(node_mot1->direction.value_or(0));

				// std::cout << pMot->chemotaxis_direction << " * grad( " << actual_name << " )" << std::endl;

			}

			// automated advanced chemotaxis setup
			if (const auto& node_mot1 = options->advanced_chemotaxis)
			{
				// enabled? if so, set the standard chemotaxis function
				if( node_mot1->enabled.value_or(false) )
				{
					if( cell.behavior.motility_bias == Motility_Bias::single )
					{
						std::cout << "Warning: when processing motility for " << cell.name << " cells: " << std::endl
								 << "\tBoth chemotaxis and advanced_chemotaxis are enabled." << std::endl
						          << "\tThe settings for advanced_chemotaxis override those of chemotaxis." << std::endl;
					}
					cell.behavior.motility_bias = Motility_Bias::weighted;
					if( node_mot1->normalize_each_gradient.value_or(false) )
					{ cell.behavior.motility_bias = Motility_Bias::normalized_weighted; }
				}

				// now process the chemotactic sensitivities

				if (!node_mot1->chemotactic_sensitivities.empty())
				{
					for (const auto& node_cs : node_mot1->chemotactic_sensitivities)
					{
						std::string substrate_name = node_cs->substrate;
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
						{ cell.phenotype.motility.chemotactic_sensitivities[index] = node_cs->value.value_or(0); }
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
