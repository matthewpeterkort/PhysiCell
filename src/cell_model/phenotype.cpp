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

#include "phenotype.h"
#include "cell.h"

#include "microenvironment/field.h"
#include "constants.h"
#include "utilities.h"

using namespace BioFVM; 

namespace PhysiCell{
const Volume_Rates& Volume::rates() const
{
	static constexpr Volume_Rates defaults{0.27 / 60.0, 0.33 / 60.0, 3.0 / 60.0, 0.0};
	return configured_rates ? *configured_rates : defaults;
}

void Volume::set_rates(std::shared_ptr<const Volume_Rates> rates)
{
	configured_rates = std::move(rates);
}
	
Volume::Volume()
{
	// reference parameter values for MCF-7, in cubic microns 
	fluid_fraction = 0.75;  

	total = 2494; 
	fluid = fluid_fraction * total; 
	
	nuclear = 540.0;

	
	nuclear_fluid = fluid_fraction * nuclear; 
	nuclear_solid = nuclear - nuclear_fluid;

	cytoplasmic = total - nuclear;
	cytoplasmic_fluid = fluid_fraction*cytoplasmic; 
	cytoplasmic_solid = cytoplasmic - cytoplasmic_fluid; 
	
	calcified_fraction = 0.0;
	
	
	target_solid_cytoplasmic = cytoplasmic_solid;
	target_solid_nuclear = nuclear_solid;
	target_fluid_fraction = fluid_fraction;
	
	target_cytoplasmic_to_nuclear_ratio = cytoplasmic / ( 1e-16 + nuclear);
	
	// the cell bursts at these volumes 
		// as fraction of volume at entry to the current phase
	rupture_volume = default_relative_rupture_volume * total; // in volume units
	
	return; 
};


void Volume::multiply_by_ratio( double ratio )
{
	total *= ratio;
	fluid *= ratio;
	
	nuclear *= ratio;
	nuclear_fluid *= ratio;
	nuclear_solid *= ratio;
	
	cytoplasmic *= ratio;
	cytoplasmic_fluid *= ratio;
	cytoplasmic_solid *= ratio;
	
	rupture_volume *= ratio; 
	
	target_solid_nuclear *= ratio;
	target_solid_cytoplasmic *= ratio; 	
	
	return; 
}

Geometry::Geometry()
{
	// reference values for MCF-7, based on 
	// volume = 2494 cubic microns
	// nuclear volume = 540 cubic microns 
	radius = 8.412710547954228; 
	nuclear_radius = 5.051670902881889; 
	surface_area = 889.3685284131693; 
	
	polarity = 0.0; 
	return; 
}

	
void Geometry::update(const Volume& volume)
{
	constexpr double four_thirds_pi = 4.188790204786391;
	radius = std::pow(volume.total / four_thirds_pi, 1.0 / 3.0);
	nuclear_radius = std::pow(volume.nuclear / four_thirds_pi, 1.0 / 3.0);
	surface_area = volume.total / radius * 3.0;
}

Mechanics::Mechanics()
{
	cell_cell_adhesion_strength = 0.4; 
	cell_BM_adhesion_strength = 4.0;
	
	cell_cell_repulsion_strength = 10.0; 
	cell_BM_repulsion_strength = 100.0; 

	cell_adhesion_affinities = {1}; 
	
	// this is a multiple of the cell (equivalent) radius
	relative_maximum_adhesion_distance = 1.25; 
	// maximum_adhesion_distance = 0.0; 

	/* for spring attachments */
	maximum_number_of_attachments = 12;
	attachment_elastic_constant = 0.01; 

	attachment_rate = 0; // 10.0 prior ot March 2023
	detachment_rate = 0; 

	return; 
}

void Mechanics::sync_to_cell_definitions(const Cell_Definitions& definitions)
{

	int number_of_cell_defs = definitions.cell_definition_indices_by_name.size();
	
	if( cell_adhesion_affinities.size() != number_of_cell_defs )
	{ cell_adhesion_affinities.resize( number_of_cell_defs, 1.0); }
	return; 
}

// new on July 29, 2018
// change the ratio without changing the repulsion strength or equilibrium spacing 

		
// new on July 29, 2018
// set the cell-cell equilibrium spacing, accomplished by changing the 
// cell-cell adhesion strength, while leaving the cell-cell repulsion 
// strength and the maximum adhesion distance unchanged 
void Mechanics::set_relative_equilibrium_distance( double new_value )
{
	if( new_value > 2.0 )
	{
		std::cout << "**** Warning in function " << __FUNCTION__ << " in " << __FILE__ << " : " << std::endl 
			<< "\tAttempted to set equilibrium distance exceeding two cell radii." << std::endl
			<< "\tWe will cap the equilibrium distance at 2.0 cell radii." << std::endl 
			<< "****" << std::endl << std::endl; 
			
			new_value = 2.0; 
	}
 
	// adjust the adhesive coefficient to achieve the new (relative) equilibrium distance

	double temp1 = new_value; 
	temp1 /= 2.0; 
	
	double temp2 = 1.0;
	temp2 -= temp1; // 1 - s_relative/2.0 
	
	temp1 /= relative_maximum_adhesion_distance; // s_relative/(2*relative_maximum_adhesion_distance); 
	temp1 *= -1.0; // -s_relative/(2*relative_maximum_adhesion_distance); 
	temp1 += 1.0; // 1.0 -s_relative/(2*relative_maximum_adhesion_distance); 
	
	temp2 /= temp1; 
	temp2 *= temp2; 
	
	cell_cell_adhesion_strength = cell_cell_repulsion_strength;
	cell_cell_adhesion_strength *= temp2; 

	return; 
}

void Mechanics::set_absolute_equilibrium_distance( Phenotype& phenotype, double new_value )
{
	return set_relative_equilibrium_distance( new_value / phenotype.geometry.radius ); 
}

// void Mechanics::set_absolute_maximum_adhesion_distance( double new_value );
// void 
	
	
Motility::Motility()
{
	is_motile = false; 
	
	persistence_time = 1.0;
	migration_speed = 1.0;
	
	migration_bias = 0.0; 
		
	restrict_to_2D = false; 
	
	// update_migration_bias_direction = NULL; 
	
	
	chemotaxis_index = 0; 
	chemotaxis_direction = 1; 
	
	return;
}

void Motility::sync_to_microenvironment( Microenvironment* pNew_Microenvironment )
{
	chemotactic_sensitivities.resize( pNew_Microenvironment->number_of_densities() , 0.0 ); 
	return; 
}

void Secretion::sync_to_microenvironment(Microenvironment* field)
{
    const auto count = field->number_of_densities();
    secretion_rates.resize(count, 0.0);
    uptake_rates.resize(count, 0.0);
    saturation_densities.resize(count, 0.0);
    net_export_rates.resize(count, 0.0);
}

void Molecular::sync_to_microenvironment(Microenvironment* field)
{
    const auto count = field->number_of_densities();
    internalized_total_substrates.resize(count, 0.0);
    fraction_released_at_death.resize(count, 0.0);
    fraction_transferred_when_ingested.resize(count, 1.0);
}

Phenotype::Phenotype()
{

	
	return; 
}

void Phenotype::sync_to_microenvironment( Microenvironment* pMicroenvironment )
{
	secretion.sync_to_microenvironment( pMicroenvironment ); 
	molecular.sync_to_microenvironment( pMicroenvironment ); 

	return; 
}

Cell_Interactions::Cell_Interactions()
{
	// dead_phagocytosis_rate = 0.0; 

	apoptotic_phagocytosis_rate = 0.0; 
	necrotic_phagocytosis_rate = 0.0; 
	other_dead_phagocytosis_rate = 0.0; 

	live_phagocytosis_rates = {0.0}; 

	attack_damage_rate = 1.0; 
	attack_rates = {0.0}; 
	immunogenicities = {1}; 

	total_damage_delivered = 0.0; 

	attack_duration = 30.0; // a typical attack duration for a T cell using perforin/granzyme is ~30 minutes

	fusion_rates = {0.0}; 
	
	return; 
}

void Cell_Interactions::sync_to_cell_definitions(const Cell_Definitions& definitions)
{

	int number_of_cell_defs = definitions.cell_definition_indices_by_name.size();
	
	if( live_phagocytosis_rates.size() != number_of_cell_defs )
	{
		live_phagocytosis_rates.resize( number_of_cell_defs, 0.0); 
		attack_rates.resize( number_of_cell_defs, 0.0); 
		fusion_rates.resize( number_of_cell_defs, 0.0); 
		immunogenicities.resize( number_of_cell_defs , 1.0 ); 
	}
	
	return; 
}

// ease of access 
Cell_Transformations::Cell_Transformations()
{
	transformation_rates = {0.0}; 
	
	return; 
}

void Cell_Transformations::sync_to_cell_definitions(const Cell_Definitions& definitions)
{

	int number_of_cell_defs = definitions.cell_definition_indices_by_name.size();
	
	if( transformation_rates.size() != number_of_cell_defs )
	{ transformation_rates.resize( number_of_cell_defs, 0.0); }
	
	return; 
}

// ease of access 
Asymmetric_Division::Asymmetric_Division()
{
	asymmetric_division_probabilities = {0.0};
}

void Asymmetric_Division::sync_to_cell_definitions(const Cell_Definitions& definitions)
{

	int number_of_cell_defs = definitions.cell_definition_indices_by_name.size();
	
	if( asymmetric_division_probabilities.size() != number_of_cell_defs )
	{ asymmetric_division_probabilities.resize( number_of_cell_defs, 0.0); }
	
	return; 
}

double Asymmetric_Division::probabilities_total( void )
{
	double total = 0.0; 
	for( int i=0; i < asymmetric_division_probabilities.size(); i++ )
	{ total += asymmetric_division_probabilities[i]; }
	return total; 
}

// ease of access
// beta functionality in 1.10.3 
Cell_Integrity::Cell_Integrity()
{
 	damage = 0;  
	damage_rate = 0.0; 
	damage_repair_rate = 0.0; 

/*
	lipid_damage = 0.0; 
	lipid_damage_rate = 0.0; 
	lipid_damage_repair_rate = 0.0; 

	// DNA damage 
	DNA_damage = 0.0; 
	DNA_damage_rate = 0.0; 
	DNA_damage_repair_rate = 0.0; 
*/

	return; 
}

};
