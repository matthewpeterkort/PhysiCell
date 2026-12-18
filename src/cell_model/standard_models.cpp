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

#include "standard_models.h"
#include "cell_definitions.h"
#include <algorithm>

namespace PhysiCell{
	

static void create_ki67_models(Standard_Models& models)
{
	// Ki67_basic: 
	
	models.Ki67_basic.code = PhysiCell_constants::basic_Ki67_cycle_model;
	models.Ki67_basic.name = "Ki67 (basic)";
	
	
	models.Ki67_basic.add_phase( PhysiCell_constants::Ki67_negative , "Ki67-" );
	models.Ki67_basic.add_phase( PhysiCell_constants::Ki67_positive , "Ki67+" );

	models.Ki67_basic.phases[1].division_at_phase_exit = true;
	models.Ki67_basic.phases[1].entry = Phase_Entry_Action::double_volume_targets;
	
	models.Ki67_basic.add_phase_link( 0 , 1 ); // - to +
	models.Ki67_basic.add_phase_link( 1 , 0 ); // + to -
	
	models.Ki67_basic.transition_rate(0,1) = 1.0/(4.59*60.0); // MCF10A cells are ~4.59 hours in Ki67- state
	models.Ki67_basic.transition_rate(1,0) = 1.0/(15.5*60.0); // length of Ki67+ states in advanced model
	models.Ki67_basic.phase_link(1,0).fixed_duration = true;
	
	
	// Ki67_advanced:
	
	models.Ki67_advanced.code = PhysiCell_constants::advanced_Ki67_cycle_model;
	models.Ki67_advanced.name = "Ki67 (advanced)";

	
	models.Ki67_advanced.add_phase( PhysiCell_constants::Ki67_negative , "Ki67-" );
	models.Ki67_advanced.add_phase( PhysiCell_constants::Ki67_positive_premitotic , "Ki67+ (premitotic)" );
	models.Ki67_advanced.add_phase( PhysiCell_constants::Ki67_positive_postmitotic , "Ki67+ (postmitotic)" );

	models.Ki67_advanced.phases[1].division_at_phase_exit = true;
	models.Ki67_advanced.phases[1].entry = Phase_Entry_Action::double_volume_targets;

	models.Ki67_advanced.add_phase_link( 0 , 1 ); // - to +
	models.Ki67_advanced.add_phase_link( 1 , 2 ); // + (pre-mitotic) to + (post-mitotic)
	models.Ki67_advanced.add_phase_link( 2 , 0 ); // + to -
	
	models.Ki67_advanced.phase_link(1,2).fixed_duration = true;
	models.Ki67_advanced.phase_link(2,0).fixed_duration = true;

	models.Ki67_advanced.transition_rate(0,1) = 1.0/(3.62*60.0); // MCF10A cells ~3.62 hours in Ki67- in this fitted model
	models.Ki67_advanced.transition_rate(1,2) = 1.0/(13.0*60.0);
	models.Ki67_advanced.transition_rate(2,0) = 1.0/(2.5*60.0);

	
	return; 
}

static void create_live_model(Standard_Models& models)
{
	models.live.code = PhysiCell_constants::live_cells_cycle_model;
	models.live.name = "Live";
	
	
	models.live.add_phase( PhysiCell_constants::live , "Live" );
	
	models.live.phases[0].division_at_phase_exit = true;
	
	models.live.add_phase_link( 0 , 0 );
	
	models.live.transition_rate(0,0) = 0.0432 / 60.0; // MCF10A have ~0.04 1/hr net birth rate
	
	models.live.phases[0].entry = Phase_Entry_Action::double_volume_targets;
		
	return; 
}

static void create_cytometry_cycle_models(Standard_Models& models)
{
	// basic one first 
	models.flow_cytometry_cycle_model.code = PhysiCell_constants::flow_cytometry_cycle_model;
	models.flow_cytometry_cycle_model.name = "Flow cytometry model (basic)";
	
	
	models.flow_cytometry_cycle_model.add_phase( PhysiCell_constants::G0G1_phase , "G0/G1" );
	models.flow_cytometry_cycle_model.add_phase( PhysiCell_constants::S_phase , "S" );
	models.flow_cytometry_cycle_model.add_phase( PhysiCell_constants::G2M_phase , "G2/M" );

	models.flow_cytometry_cycle_model.phases[2].division_at_phase_exit = true;
	models.flow_cytometry_cycle_model.phases[1].entry = Phase_Entry_Action::double_volume_targets;
	
	models.flow_cytometry_cycle_model.add_phase_link( 0 , 1 ); // G0/G1 to S
	models.flow_cytometry_cycle_model.add_phase_link( 1 , 2 ); // S to G2/M
	models.flow_cytometry_cycle_model.add_phase_link( 2 , 0 ); // G2/M to G0/G1

	// need reference values! 
	// https://www.ncbi.nlm.nih.gov/books/NBK9876/
	models.flow_cytometry_cycle_model.transition_rate(0,1) = 0.00324; // 5.15 hours in G0/G1 by fitting
	models.flow_cytometry_cycle_model.transition_rate(1,2) = 0.00208; // 8 hours in S
	models.flow_cytometry_cycle_model.transition_rate(2,0) = 0.00333; // 5 hours in G2/M
	
	

	// // expanded flow cytometry model 
	
	models.flow_cytometry_separated_cycle_model.code = PhysiCell_constants::flow_cytometry_separated_cycle_model;
	models.flow_cytometry_separated_cycle_model.name = "Flow cytometry model (separated)";
	
	
	models.flow_cytometry_separated_cycle_model.add_phase( PhysiCell_constants::G0G1_phase , "G0/G1" );
	models.flow_cytometry_separated_cycle_model.add_phase( PhysiCell_constants::S_phase , "S" );
	models.flow_cytometry_separated_cycle_model.add_phase( PhysiCell_constants::G2_phase , "G2" );
	models.flow_cytometry_separated_cycle_model.add_phase( PhysiCell_constants::M_phase , "M" );
	
	
	models.flow_cytometry_separated_cycle_model.phases[3].division_at_phase_exit = true;
	models.flow_cytometry_separated_cycle_model.phases[1].entry = Phase_Entry_Action::double_volume_targets;
	
	models.flow_cytometry_separated_cycle_model.add_phase_link( 0 , 1 ); // G0/G1 to S
	models.flow_cytometry_separated_cycle_model.add_phase_link( 1 , 2 ); // S to G2
	models.flow_cytometry_separated_cycle_model.add_phase_link( 2 , 3 ); // G2 to M
	models.flow_cytometry_separated_cycle_model.add_phase_link( 3 , 0 ); // M to G0/G1

	// need reference values! 
	models.flow_cytometry_separated_cycle_model.transition_rate(0,1) = 0.00335; // 4.98 hours in G0/G1
	models.flow_cytometry_separated_cycle_model.transition_rate(1,2) = 0.00208; // 8 hours in S
	models.flow_cytometry_separated_cycle_model.transition_rate(2,3) = 0.00417; // 4 hours in G2
	models.flow_cytometry_separated_cycle_model.transition_rate(3,0) = 0.0167; // 1 hour in M
	
	
	return;
}

static void create_cycling_quiescent_model(Standard_Models& models)
{
	// Ki67_basic:

	models.cycling_quiescent.code = PhysiCell_constants::cycling_quiescent_model;
	models.cycling_quiescent.name = "Cycling-Quiescent model";


	models.cycling_quiescent.add_phase( PhysiCell_constants::quiescent , "Quiescent" );
	models.cycling_quiescent.add_phase( PhysiCell_constants::cycling , "Cycling" );

	models.cycling_quiescent.phases[1].division_at_phase_exit = true;
	models.cycling_quiescent.phases[1].entry = Phase_Entry_Action::double_volume_targets;
	
	models.cycling_quiescent.add_phase_link( 0 , 1 ); // Q to C
	models.cycling_quiescent.add_phase_link( 1 , 0 ); // C to Q
	
	models.cycling_quiescent.transition_rate(0,1) = 1.0/(4.59*60.0); // MCF10A cells are ~4.59 hours in Ki67- state
	models.cycling_quiescent.transition_rate(1,0) = 1.0/(15.5*60.0); // length of Ki67+ states in advanced model
	models.cycling_quiescent.phase_link(1,0).fixed_duration = true;
	

	return;
}

static void create_standard_apoptosis_model(Standard_Models& models)
{
	// set default parameters for apoptosis
	
	models.apoptosis_parameters.cytoplasmic_biomass_change_rate = 1.0 / 60.0;
	models.apoptosis_parameters.nuclear_biomass_change_rate = 0.35 / 60.0;
		
	models.apoptosis_parameters.unlysed_fluid_change_rate = 3.0 / 60.0;
	models.apoptosis_parameters.lysed_fluid_change_rate = 0.0;
	
	models.apoptosis_parameters.calcification_rate = 0.0;

	models.apoptosis_parameters.relative_rupture_volume = 2.0;
 
	// set up the apoptosis model 
	models.apoptosis.name = "Apoptosis";
	models.apoptosis.code = PhysiCell_constants::apoptosis_death_model;

		// add the main phase for this model, make sure it 
		// triggers the appropriate entry function, and note that 
		// it should trigger cell removal at its end 
	models.apoptosis.add_phase( PhysiCell_constants::apoptotic , "Apoptotic" );
	models.apoptosis.phases[0].entry = Phase_Entry_Action::apoptosis;
	models.apoptosis.phases[0].removal_at_phase_exit = true;

		// add an empty junk debris phase for this model 
	models.apoptosis.add_phase( PhysiCell_constants::debris , "Debris" );

		// Add a link between these phases. Set the cell to be removed 
		// upon this transition. (So the "debris" phase should never be entered). 
	models.apoptosis.add_phase_link( 0, 1);
	models.apoptosis.transition_rate( 0, 1) = 1.0 / (8.6 * 60.0);

		// Use the deterministic model, where this phase has fixed duration
	models.apoptosis.phase_link(0,1).fixed_duration = true;
	
	return; 
}

static void create_standard_necrosis_model(Standard_Models& models)
{
	// set default parameters for necrosis
	
	models.necrosis_parameters.cytoplasmic_biomass_change_rate = 0.0032 / 60.0;
	models.necrosis_parameters.nuclear_biomass_change_rate = 0.013 / 60.0;
		
	models.necrosis_parameters.unlysed_fluid_change_rate = 0.67 / 60.0;
	models.necrosis_parameters.lysed_fluid_change_rate = 0.050 / 60.0;
	
	models.necrosis_parameters.calcification_rate = 0.0042 / 60.0;

	models.necrosis_parameters.relative_rupture_volume = 2.0;
 
	// set up the necrosis model 
	models.necrosis.name = "Necrosis";
	models.necrosis.code = PhysiCell_constants::necrosis_death_model;

	models.necrosis.add_phase( PhysiCell_constants::necrotic_swelling , "Necrotic (swelling)" );
	models.necrosis.phases[0].entry = Phase_Entry_Action::necrosis;

	models.necrosis.add_phase( PhysiCell_constants::necrotic_lysed , "Necrotic (lysed)" );
	models.necrosis.phases[1].entry = Phase_Entry_Action::lysis;
	models.necrosis.phases[1].removal_at_phase_exit = true;
	
		// add an empty junk debris phase for this model 
	models.necrosis.add_phase( PhysiCell_constants::debris , "Debris" );


	models.necrosis.add_phase_link( 0, 1, true );
	models.necrosis.add_phase_link( 1, 2);

	models.necrosis.transition_rate( 0, 1 ) = 9e9; // set high so it's always evaluating against the "arrest"
	models.necrosis.transition_rate( 1, 2 ) = 1.0 / (60.0 * 24.0 * 60.0 ); // 60 days max

	// Deterministically remove the necrotic cell if it has been 60 days
	models.necrosis.phase_link(1,2).fixed_duration = true;

	return; 
}	


Standard_Models::Standard_Models()
{
    create_ki67_models(*this);
    create_live_model(*this);
    create_cytometry_cycle_models(*this);
    create_cycling_quiescent_model(*this);
    create_standard_apoptosis_model(*this);
    create_standard_necrosis_model(*this);
}

const Standard_Models& standard_models()
{
    static const Standard_Models models;
    return models;
}

void initialize_default_cell_definition(BioFVM::Microenvironment& field, Cell_Definitions& definitions)
{
	const auto& models = standard_models();
	auto& definition = *definitions.ordered.front();
	
	
	// make sure phenotype.secretions are correctly sized 
	
	definition.phenotype.secretion.sync_to_microenvironment(&field);
	
	// set up the default parameters 
		
	definition.type = 0;
	definition.name = "breast epithelium";

	
	// set up the default custom data 
		// the default Custom_Cell_Data constructor should take care of this
		
	// set up the default functions 
	definition.cycle_model = models.Ki67_advanced;
	
	
	
	
	
	
	// add the standard death models to the default phenotype. 
	definition.phenotype.death.add_death_model( 0.00319/60.0 , &models.apoptosis , models.apoptosis_parameters );
		// MCF10A, to get a 2% apoptotic index 
	definition.phenotype.death.add_death_model( 0.0 , &models.necrosis , models.necrosis_parameters );
	
	// set up the default phenotype (to be consistent with the default functions)
	definition.phenotype.cycle.sync_to_cycle_model( definition.cycle_model );
	
	// set molecular defaults 
	
	// new March 2022 : make sure Cell_Interactions and Cell_Transformations 
	// 					are appropriately sized. Same on motiltiy. 
	//                  The Cell_Definitions constructor doesn't catch 
	//					these for the definition
	definition.phenotype.cell_interactions.sync_to_cell_definitions(definitions);
	definition.phenotype.cell_transformations.sync_to_cell_definitions(definitions);
	definition.phenotype.cycle.asymmetric_division.sync_to_cell_definitions(definitions);
	definition.phenotype.motility.sync_to_microenvironment(&field);
	definition.phenotype.mechanics.sync_to_cell_definitions(definitions);
	
	return; 	
}

}
