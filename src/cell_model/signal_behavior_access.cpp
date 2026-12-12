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

#include "signal_behavior.h"
#include "cell.h"

using namespace BioFVM;

namespace PhysiCell{

double Signal_Behavior::signal_scale(int index) const
{
    return signal_scales.at(index);
}

int Signal_Behavior::find_signal_index(std::string_view name) const
{
    const auto found = signal_to_int.find(name);
    if (found != signal_to_int.end())
        return found->second;
    std::cout << "having trouble finding " << name << '\n';
    return -1;
}

int Signal_Behavior::find_behavior_index(std::string_view name) const
{
    const auto found = behavior_to_int.find(name);
    return found == behavior_to_int.end() ? -1 : found->second;
}

void Signal_Behavior::set_initial_behavior(Phenotype& phenotype, Custom_Cell_Data& custom,
                                          bool& movable, int index, double parameter) const
{
	const int m = field.number_of_densities();
	const int n = definitions.cell_definition_indices_by_name.size();

	if( index < 0 )
	{
		std::cout << "Warning! Tried to set behavior of unknown index " << index << "!" << std::endl
				  << "         I'll ignore it, but you should fix it!" << std::endl;
		return;
	}

	// substrate-related behaviors

	// first m entries are secretion
	const int first_secretion_index = find_behavior_index( field.density_names[0] + " secretion" ); // 0;
	if( index >= first_secretion_index && index < first_secretion_index + m )
	{ phenotype.secretion.secretion_rates[index-first_secretion_index] = parameter; return; }

	// next m entries are secretion targets
	const int first_secretion_target_index = find_behavior_index( field.density_names[0] + " secretion target" ); // m;
	if( index >= first_secretion_target_index && index < first_secretion_target_index + m )
	{ phenotype.secretion.saturation_densities[index-first_secretion_target_index] = parameter; return; }

	// next m entries are uptake rates
	const int first_uptake_index = find_behavior_index( field.density_names[0] + " uptake" );  // 2*m;
	if( index >= first_uptake_index && index < first_uptake_index + m )
	{ phenotype.secretion.uptake_rates[index-first_uptake_index] = parameter; return; }

	// next m entries are net export rates
	const int first_export_index = find_behavior_index( field.density_names[0] + " export" ); //  3*m;
	if( index >= first_export_index && index < first_export_index + m )
	{ phenotype.secretion.net_export_rates[index-first_export_index] = parameter; return; }

	// cycle entry (exit from phase 0) and exit from up to 5 more phases
	const int first_cycle_index = find_behavior_index("exit from cycle phase 0" ); //  4*m;
	if( index >= first_cycle_index && index < first_cycle_index+6 && !phenotype.death.dead )
	{
		int max_cycle_index = phenotype.cycle.model().phases.size();
		if( index < first_cycle_index + max_cycle_index )
		{ phenotype.cycle.data.exit_rate(index-first_cycle_index) = parameter; return; }
		std::cout << "Warning: Attempted to set a cycle exit rate outside the bounds of the cell's cycle model" << std::endl
			<<        "         Ignoring it, but you should fix this." << std::endl;
		return;
	}

	// death rates

	// apoptosis
	const int apoptosis_model_index = phenotype.death.find_death_model_index( PhysiCell_constants::apoptosis_death_model );
	const int apoptosis_parameter_index = find_behavior_index( "apoptosis");
	if( index == apoptosis_parameter_index )
	{ phenotype.death.rates[apoptosis_model_index] = parameter; return; }

	// necrosis
	const int necrosis_model_index = phenotype.death.find_death_model_index( PhysiCell_constants::necrosis_death_model );
	const int necrosis_parameter_index = find_behavior_index( "necrosis");
	if( index == necrosis_parameter_index )
	{ phenotype.death.rates[necrosis_model_index] = parameter; return; }

	// migration speed
	const int migration_speed_index = find_behavior_index( "migration speed");
	if( index == migration_speed_index )
	{ phenotype.motility.migration_speed = parameter; return; }

	// migration bias
	const int migration_bias_index = find_behavior_index( "migration bias");
	if( index == migration_bias_index )
	{ phenotype.motility.migration_bias = parameter; return; }

	// migration persistence time
	const int persistence_time_index = find_behavior_index( "migration persistence time");
	if( index == persistence_time_index )
	{ phenotype.motility.persistence_time = parameter; return; }

	// chemotactic sensitivities
	const int first_chemotaxis_index = find_behavior_index( "chemotactic response to " + field.density_names[0] );
	if( index >= first_chemotaxis_index && index < first_chemotaxis_index + m )
	{ phenotype.motility.chemotactic_sensitivities[index-first_chemotaxis_index] = parameter; return; }

	// cell-cell adhesion
	const int cca_index = find_behavior_index( "cell-cell adhesion");
	if( index == cca_index )
	{ phenotype.mechanics.cell_cell_adhesion_strength = parameter; return; }

	// cell-cell "springs"
	const int elastic_index = find_behavior_index( "cell-cell adhesion elastic constant");
	if( index == elastic_index )
	{ phenotype.mechanics.attachment_elastic_constant = parameter; return; }

    // cell adhesion affinities
	const int first_affinity_index = find_behavior_index( "adhesive affinity to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_affinity_index && index < first_affinity_index + n )
	{ phenotype.mechanics.cell_adhesion_affinities[index-first_affinity_index] = parameter; return; }

	// max relative maximum adhesion distance
	const int max_adh_distance_index = find_behavior_index( "relative maximum adhesion distance" );
	if( index == max_adh_distance_index )
	{ phenotype.mechanics.relative_maximum_adhesion_distance = parameter; return; }

	// cell-cell repulsion
	const int ccr_index = find_behavior_index( "cell-cell repulsion" );
	if( index == ccr_index )
	{ phenotype.mechanics.cell_cell_repulsion_strength = parameter; return; }

	// cell-BM adhesion
	const int cba_index = find_behavior_index( "cell-BM adhesion" );
	if( index == cba_index )
	{ phenotype.mechanics.cell_BM_adhesion_strength = parameter; return; }

	// cell-BM repulsion
	const int cbr_index = find_behavior_index( "cell-BM repulsion" );
	if( index == cbr_index )
	{ phenotype.mechanics.cell_BM_repulsion_strength = parameter; return; }

	// apoptotic cell phagocytosis
	const int apop_phago_index = find_behavior_index( "phagocytose apoptotic cell" );
	if( index == apop_phago_index )
	{ phenotype.cell_interactions.apoptotic_phagocytosis_rate = parameter; return; }

	// necrotic cell phagocytosis
	const int necro_phago_index = find_behavior_index( "phagocytose necrotic cell" );
	if( index == necro_phago_index )
	{ phenotype.cell_interactions.necrotic_phagocytosis_rate = parameter; return; }

	// other dead cell phagocytosis
	const int other_dead_phago_index = find_behavior_index( "phagocytose other dead cell" );
	if( index == other_dead_phago_index )
	{ phenotype.cell_interactions.other_dead_phagocytosis_rate = parameter; return; }

    // phagocytosis of each live cell type
	const int first_phagocytosis_index = find_behavior_index( "phagocytose " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_phagocytosis_index && index < first_phagocytosis_index + n )
	{ phenotype.cell_interactions.live_phagocytosis_rates[index-first_phagocytosis_index] = parameter ; return; }

	// attack of each live cell type
	const int first_attack_index = find_behavior_index( "attack " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_attack_index && index < first_attack_index + n )
	{ phenotype.cell_interactions.attack_rates[index-first_attack_index] = parameter; return; }

	// fusion
	const int first_fusion_index = find_behavior_index( "fuse to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_fusion_index && index < first_fusion_index + n )
	{ phenotype.cell_interactions.fusion_rates[index-first_fusion_index] = parameter; return; }

	// transformation
	const int first_transformation_index = find_behavior_index( "transform to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_transformation_index && index < first_transformation_index + n )
	{ phenotype.cell_transformations.transformation_rates[index-first_transformation_index] = parameter; return; }

	// asymmetric division
	const int first_asymmetric_division_index = find_behavior_index( "asymmetric division to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_asymmetric_division_index && index < first_asymmetric_division_index + n )
	{ phenotype.cycle.asymmetric_division.asymmetric_division_probabilities[index-first_asymmetric_division_index] = parameter; return; }

	// custom behavior
	const int first_custom_ind = find_behavior_index( "custom 0");
	const int max_custom_ind = first_custom_ind + custom.scalar_count();
	if( first_custom_ind >= 0 && index >= first_custom_ind && index < max_custom_ind )
	{ custom[index-first_custom_ind] = parameter; }

	// set cell to movable / not movable
	const int movable_ind = find_behavior_index( "is_movable");
	if( index == movable_ind )
	{
		if( parameter > 0.5 )
		{ movable = true; }
		else
		{ movable = false; }
	}

    // immunogenicity to each cell type
	const int first_immunogenicity_index = find_behavior_index( "immunogenicity to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_immunogenicity_index && index < first_immunogenicity_index + n )
	{ phenotype.cell_interactions.immunogenicities[index-first_immunogenicity_index] = parameter ; return; }


	// set cell attachment rate
	const int attachment_rate_ind = find_behavior_index( "cell attachment rate");
	if( index == attachment_rate_ind )
	{ phenotype.mechanics.attachment_rate = parameter; }

	// set cell detachment rate
	const int detachment_rate_ind = find_behavior_index( "cell detachment rate");
	if( index == detachment_rate_ind )
	{ phenotype.mechanics.detachment_rate = parameter; }

	// maximum number of cell attachments
	const int max_attachments_ind = find_behavior_index( "maximum number of cell attachments");
	if( index == max_attachments_ind )
	{ phenotype.mechanics.maximum_number_of_attachments = (int) parameter; }

	// cell damage rate (for effector attack)
	const int attack_damage_rate_ind = find_behavior_index( "attack damage rate");
	if( index == attack_damage_rate_ind )
	{ phenotype.cell_interactions.attack_damage_rate = parameter; }

    // attack duration (for effector attack)
    const int attack_duration_ind = find_behavior_index( "attack duration");
	if( index == attack_duration_ind )
    { phenotype.cell_interactions.attack_duration = parameter; }

    // damage rate (non-effector)
    const int damage_rate_ind = find_behavior_index( "damage rate");
	if( index == damage_rate_ind )
    { phenotype.cell_integrity.damage_rate = parameter; }

    // damage repair rate (non-effector)
    const int damage_repair_rate_ind = find_behavior_index( "damage repair rate");
	if( index == damage_repair_rate_ind )
    { phenotype.cell_integrity.damage_repair_rate = parameter; }

	return;
}

double Signal_Behavior::get_single_base_behavior(Cell_Definition& definition, int index) const
{
	auto* pCD = &definition;
	const int m = field.number_of_densities();
	const int n = definitions.cell_definition_indices_by_name.size();

	// Cell_Definition* pCD = find_cell_definition( pCell->type_name() );

	if( index < 0 )
	{
		std::cout << "Warning: attempted to get behavior with unknown index " << index << std::endl
				  << "         I'm ignoring it, but you should fix it!" << std::endl;
		return 0.0;
	}

	// substrate-related behaviors

	// first m entries are secretion
	const int first_secretion_index = find_behavior_index( field.density_names[0] + " secretion" ); // 0;
	if( index >= first_secretion_index && index < first_secretion_index + m )
	{ return pCD->phenotype.secretion.secretion_rates[index-first_secretion_index]; }

	// next m entries are secretion targets
	const int first_secretion_target_index = find_behavior_index( field.density_names[0] + " secretion target" ); // m;
	if( index >= first_secretion_target_index && index < first_secretion_target_index + m )
	{ return pCD->phenotype.secretion.saturation_densities[index-first_secretion_target_index]; }

	// next m entries are uptake rates
	const int first_uptake_index = find_behavior_index( field.density_names[0] + " uptake" );  // 2*m;
	if( index >= first_uptake_index && index < first_uptake_index + m )
	{ return pCD->phenotype.secretion.uptake_rates[index-first_uptake_index]; }

	// next m entries are net export rates
	const int first_export_index = find_behavior_index( field.density_names[0] + " export" ); //  3*m;
	if( index >= first_export_index && index < first_export_index + m )
	{ return pCD->phenotype.secretion.net_export_rates[index-first_export_index]; }

	// cycle entry (exit from phase 0) and exit from up to 5 more phases
	const int first_cycle_index = find_behavior_index("exit from cycle phase 0" ); //  4*m;
	int max_cycle_index = pCD->phenotype.cycle.model().phases.size();
	if( max_cycle_index > 6 )
	{
		max_cycle_index = 6;
		std::cout << "Warning: Standardized behaviors only support exit rate from the first 6 phases of a cell cycle!" << std::endl
		          << "         Ignoring any later phase exit rates." << std::endl;
	}
	if( index >= first_cycle_index && index < first_cycle_index + 6 )
	{
		int ind = index - first_cycle_index;
		if( ind < max_cycle_index )
		{ return pCD->phenotype.cycle.data.exit_rate( ind ); }
		return 0.0;
	}

	const int apoptosis_index = pCD->phenotype.death.find_death_model_index( PhysiCell_constants::apoptosis_death_model );
	const int necrosis_index = pCD->phenotype.death.find_death_model_index( PhysiCell_constants::necrosis_death_model );

	const int apop_param_index = find_behavior_index( "apoptosis");
	const int necr_param_index = find_behavior_index( "necrosis");

	// apoptosis
	if( index == apop_param_index )
	{ return pCD->phenotype.death.rates[apoptosis_index]; }

	// necrosis
	if( index == necr_param_index )
	{ return pCD->phenotype.death.rates[necrosis_index]; }

	// migration speed
	const int migr_spd_index = find_behavior_index( "migration speed");
	if( index == migr_spd_index )
	{ return pCD->phenotype.motility.migration_speed; }

	// migration bias
	const int migr_bias_index = find_behavior_index( "migration bias");
	if( index == migr_bias_index )
	{ return pCD->phenotype.motility.migration_bias; }

	// migration persistence time
	const int migr_pt_index = find_behavior_index( "migration persistence time");
	if( index == migr_pt_index )
	{ return pCD->phenotype.motility.persistence_time; }

	// chemotactic sensitivities
	const int first_chemotaxis_index = find_behavior_index( "chemotactic response to " + field.density_names[0] );
	if( index >= first_chemotaxis_index && index < first_chemotaxis_index + m )
	{ return pCD->phenotype.motility.chemotactic_sensitivities[index-first_chemotaxis_index]; }

	// cell-cell adhesion
	const int cca_index = find_behavior_index( "cell-cell adhesion" );
	if( index == cca_index )
	{ return pCD->phenotype.mechanics.cell_cell_adhesion_strength; }

	// cell-cell "springs"
	const int cca_spring_index = find_behavior_index( "cell-cell adhesion elastic constant" );
	if( index == cca_spring_index )
	{ return pCD->phenotype.mechanics.attachment_elastic_constant; }

    // cell adhesion affinities
	const int first_affinity_index = find_behavior_index("adhesive affinity to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_affinity_index && index < first_affinity_index + n )
	{ return pCD->phenotype.mechanics.cell_adhesion_affinities[index-first_affinity_index]; }

	// max relative maximum adhesion distance
	const int max_adh_index = find_behavior_index("relative maximum adhesion distance" );
	if( index == max_adh_index )
	{ return pCD->phenotype.mechanics.relative_maximum_adhesion_distance; }

	// cell-cell repulsion
	const int ccr_index = find_behavior_index("cell-cell repulsion" );
	if( index == ccr_index )
	{ return pCD->phenotype.mechanics.cell_cell_repulsion_strength; }

	// cell-BM adhesion
	const int cba_index = find_behavior_index("cell-BM adhesion" );
	if( index == cba_index )
	{ return pCD->phenotype.mechanics.cell_BM_adhesion_strength; }

	// cell-BM repulsion
	const int cbr_index = find_behavior_index("cell-BM repulsion" );
	if( index == cbr_index )
	{ return pCD->phenotype.mechanics.cell_BM_repulsion_strength; }

	// apoptotic cell phagocytosis
	const int apop_phag_index = find_behavior_index("phagocytose apoptotic cell" );
	if( index == apop_phag_index )
	{ return pCD->phenotype.cell_interactions.apoptotic_phagocytosis_rate; }

	// necrotic cell phagocytosis
	const int necro_phag_index = find_behavior_index("phagocytose necrotic cell" );
	if( index == necro_phag_index )
	{ return pCD->phenotype.cell_interactions.necrotic_phagocytosis_rate; }

	// other dead cell phagocytosis
	const int other_dead_phag_index = find_behavior_index("phagocytose other dead cell" );
	if( index == other_dead_phag_index )
	{ return pCD->phenotype.cell_interactions.other_dead_phagocytosis_rate; }

    // phagocytosis of each live cell type
	const int first_phagocytosis_index = find_behavior_index( "phagocytose " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_phagocytosis_index && index < first_phagocytosis_index + n )
	{ return pCD->phenotype.cell_interactions.live_phagocytosis_rates[index-first_phagocytosis_index]; }

	// attack of each live cell type
	const int first_attack_index = find_behavior_index( "attack " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_attack_index && index < first_attack_index + n )
	{ return pCD->phenotype.cell_interactions.attack_rates[index-first_attack_index]; }

	// fusion
	const int first_fusion_index = find_behavior_index( "fuse to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_fusion_index && index < first_fusion_index + n )
	{ return pCD->phenotype.cell_interactions.fusion_rates[index-first_fusion_index]; }

	// transformation
	const int first_transformation_index = find_behavior_index( "transform to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_transformation_index && index < first_transformation_index + n )
	{ return pCD->phenotype.cell_transformations.transformation_rates[index-first_transformation_index]; }

	// asymmetric division
	const int first_asymmetric_division_index = find_behavior_index( "asymmetric division to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	if( index >= first_asymmetric_division_index && index < first_asymmetric_division_index + n )
	{ return pCD->phenotype.cycle.asymmetric_division.asymmetric_division_probabilities[index-first_asymmetric_division_index]; }

	// custom behavior
	const int first_custom_ind = find_behavior_index( "custom 0");
	const int max_custom_ind = first_custom_ind + pCD->custom_data.scalar_count();
	if( first_custom_ind >= 0 && index >= first_custom_ind && index < max_custom_ind )
	{ return pCD->custom_data[index-first_custom_ind]; }

	// is the cell movable / not movable
	const int movable_ind = find_behavior_index( "is_movable");
	if( index == movable_ind )
	{
		if( pCD->is_movable == true )
		{ return 1.0; }
		else
		{ return 0.0; }
	}

	// vector of immunogenicity behaviors
	const int start_immunogenicity_ind = find_behavior_index( "immunogenicity to " + definitions.ordered.at(definitions.parsed_by_type.at(0))->name );
	const int max_immunogenicity_ind = start_immunogenicity_ind + n;
	if( start_immunogenicity_ind > -1 && index >= start_immunogenicity_ind && index < max_immunogenicity_ind )
	{ return pCD->phenotype.cell_interactions.immunogenicities[index-start_immunogenicity_ind]; }

	// set cell attachment rate
	const int attachment_rate_ind = find_behavior_index( "cell attachment rate");
	if( index == attachment_rate_ind )
	{ return pCD->phenotype.mechanics.attachment_rate; }

	// set cell detachment rate
	const int detachment_rate_ind = find_behavior_index( "cell detachment rate");
	if( index == detachment_rate_ind )
	{ return pCD->phenotype.mechanics.detachment_rate; }

	// maximum number of cell attachments
	const int max_attachments_ind = find_behavior_index( "maximum number of cell attachments");
	if( index == max_attachments_ind )
	{ return pCD->phenotype.mechanics.maximum_number_of_attachments; }

	// cell attack damage rate (effector attack)
	const int attack_damage_rate_ind = find_behavior_index( "attack damage rate");
	if( index == attack_damage_rate_ind )
	{ return pCD->phenotype.cell_interactions.attack_damage_rate; }

	// cell attack duration (effector attack)
	const int attack_duration_ind = find_behavior_index( "attack duration");
	if( index == attack_duration_ind )
	{ return pCD->phenotype.cell_interactions.attack_duration; }

	// damage rate (non-effector)
	const int damage_rate_ind = find_behavior_index( "damage rate");
	if( index == damage_rate_ind )
	{ return pCD->phenotype.cell_integrity.damage_rate; }

	// damage repair rate (non-effector)
	const int damage_repair_rate_ind = find_behavior_index( "damage repair rate");
	if( index == damage_repair_rate_ind )
	{ return pCD->phenotype.cell_integrity.damage_repair_rate; }

	return -1;
}

double Signal_Behavior::get_single_base_behavior(Cell_Definition& definition, std::string_view name) const
{
    return get_single_base_behavior(definition, find_behavior_index(name));
}

}
