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
#include "signal_behavior.h"
#include "cell_definitions.h"

#include <array>
#include <utility>

using namespace BioFVM;

namespace PhysiCell{

Signal_Behavior::Signal_Behavior(const Cell_Definitions& definitions, Microenvironment& microenvironment)
    : field(microenvironment)
{
	int m = microenvironment.number_of_densities();
	const int n = static_cast<int>(definitions.ordered.size());


	// construct signals

    const auto describe_signal = [&](int index, Signal_Kind kind, unsigned int target = 0) {
        if (signals.size() <= static_cast<std::size_t>(index))
            signals.resize(static_cast<std::size_t>(index) + 1);
        signals[index] = {kind, target};
    };

	// substrate densities
	for( int i=0; i < m ; i++ )
	{
		std::string name = microenvironment.density_names[i];
		signal_to_int[ name ] = i;
	}

    // internalized substrates
    int map_index = m;
    for( int i=0; i < m ; i++ )
	{
		std::string name = "intracellular " + microenvironment.density_names[i];
		signal_to_int[ name ] = m+i;

		// synonym
		name = "internalized " + microenvironment.density_names[i];
		signal_to_int[ name ] = m+i;
        describe_signal(m + i, Signal_Kind::internalized, i);
	}

    // substrate gradients
    map_index = 2*m;
	for( int i=0; i < m ; i++ )
	{
		std::string name = microenvironment.density_names[i] + " gradient";
		signal_to_int[ name ] = map_index;
        describe_signal(map_index, Signal_Kind::gradient, i);

        // synonym
        name = "grad(" + microenvironment.density_names[i] +")";
		signal_to_int[ name ] = map_index;

        // synonym
        name = "gradient of " + microenvironment.density_names[i];
		signal_to_int[ name ] = map_index;

        map_index++;
	}

	// mechanical pressure
	// int map_index = m;
	signal_to_int[ "pressure"] = map_index;
    describe_signal(map_index, Signal_Kind::pressure);

	// total volume

	map_index++;
	signal_to_int[ "volume"] = map_index;
    describe_signal(map_index, Signal_Kind::volume);

	// contact with each cell type
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = definitions.ordered.at(i).get();
		std::string temp =  "contact with " + pCD->name;
		signal_to_int[temp] = map_index;
        describe_signal(map_index, Signal_Kind::contact_type, i);
		// synonym
		std::string temp1 = "contact with cell type " + std::to_string( pCD->type );
		signal_to_int[temp1] = map_index;
	}

	// contact with (any) live cell
	map_index++;
	signal_to_int["contact with live cell"] = map_index;
    describe_signal(map_index, Signal_Kind::contact_live);
		// synonym
	signal_to_int["contact with live cells"] = map_index;

	// contact with (any) dead cell
	map_index++;
	signal_to_int["contact with dead cell"] = map_index;
    describe_signal(map_index, Signal_Kind::contact_dead);
		// synonym
	signal_to_int["contact with dead cells"] = map_index;

	// contact with apoptotic cell
	map_index++;
	signal_to_int["contact with apoptotic cell"] = map_index;
    describe_signal(map_index, Signal_Kind::contact_apoptotic);
		// synonym
	signal_to_int["contact with apoptotic cells"] = map_index;

	// contact with necrotic cell
	map_index++;
	signal_to_int["contact with necrotic cell"] = map_index;
    describe_signal(map_index, Signal_Kind::contact_necrotic);
		// synonym
	signal_to_int["contact with necrotic cells"] = map_index;

	// contact with other dead cell
	map_index++;
	signal_to_int["contact with other dead cell"] = map_index;
    describe_signal(map_index, Signal_Kind::constant_zero);
		// synonym
	signal_to_int["contact with other dead cells"] = map_index;

	// contact with basement membrane
	map_index++;
	signal_to_int["contact with basement membrane"] = map_index;
    describe_signal(map_index, Signal_Kind::constant_zero);
	// synonym
	signal_to_int["contact with BM"] = map_index;

	// damage state

	map_index++;
	signal_to_int["damage"] = map_index;
    describe_signal(map_index, Signal_Kind::damage);

	map_index++;
	signal_to_int["damage delivered"] = map_index;
    describe_signal(map_index, Signal_Kind::damage_delivered);
	// synonym
	signal_to_int["total damage delivered"] = map_index;

	// attacking yes/no?
	map_index++;
	signal_to_int["attacking"] = map_index;
    describe_signal(map_index, Signal_Kind::attacking);
	// synonym
	signal_to_int["is attacking"] = map_index;

	// live / dead state
	map_index++;
	signal_to_int["dead"] = map_index;
    describe_signal(map_index, Signal_Kind::dead);
	// synonym
	signal_to_int["is dead"] = map_index;

	// total attack time
	map_index++;
	signal_to_int["total attack time"] = map_index;
    describe_signal(map_index, Signal_Kind::total_attack_time);

	// current time
	map_index++;
	signal_to_int["time"] = map_index;
    describe_signal(map_index, Signal_Kind::time);
	// synonyms
	signal_to_int["current time"] = map_index;
	signal_to_int["global time"] = map_index;

	// custom signals
	for( int nc=0 ; nc < definitions.ordered.front()->custom_data.scalar_count() ; nc++ )
	{
		map_index++;
		std::string custom_signal_name = "custom:" ;
		custom_signal_name += definitions.ordered.front()->custom_data.scalar_metadata(nc).name;
		signal_to_int[custom_signal_name] = map_index;
        describe_signal(map_index, Signal_Kind::custom_scalar, nc);

		// synonyms
		custom_signal_name = "custom: " ;
		custom_signal_name += definitions.ordered.front()->custom_data.scalar_metadata(nc).name;
		signal_to_int[custom_signal_name] = map_index;

		custom_signal_name = "custom " ;
		custom_signal_name += std::to_string(nc);
		signal_to_int[custom_signal_name] = map_index;
	}

	map_index++;
	signal_to_int["apoptotic"] = map_index;
    describe_signal(map_index, Signal_Kind::apoptotic);
	// synonyms
	signal_to_int["is_apoptotic"] = map_index;

	map_index++;
	signal_to_int["necrotic"] = map_index;
    describe_signal(map_index, Signal_Kind::necrotic);
	// synonyms
	signal_to_int["is_necrotic"] = map_index;

/*
	// immunogenicity to each cell type
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = definitions.ordered.at(i).get();
		std::string temp =  "immunogenicity to " + pCD->name;
		signal_to_int[temp] = map_index;
				// synonyms
		std::string temp1 = "immunogenicity to cell type " + std::to_string( pCD->type );
		signal_to_int[temp1] = map_index;
	}
*/



    const auto add_signal = [&](std::string name, Signal_Kind kind, unsigned int target = 0) {
        signal_to_int[std::move(name)] = ++map_index;
        describe_signal(map_index, kind, target);
    };
    constexpr std::array substrate_signals{
        std::pair{"metabolic uptake of ", Signal_Kind::metabolic_uptake},
        std::pair{"metabolic release of ", Signal_Kind::metabolic_release},
        std::pair{"metabolic consumption of ", Signal_Kind::metabolic_consumption},
        std::pair{"intracellular concentration of ", Signal_Kind::intracellular_concentration},
    };
    for (int i = 0; i < m; ++i)
        for (const auto& [prefix, kind] : substrate_signals)
            add_signal(prefix + microenvironment.density_names[i], kind, i);

    constexpr std::array cell_signals{
        std::pair{"hypoxia memory", Signal_Kind::hypoxia_memory},
        std::pair{"oxidative ATP production", Signal_Kind::atp_oxidative},
        std::pair{"glycolytic ATP production", Signal_Kind::atp_glycolytic},
        std::pair{"total ATP production", Signal_Kind::atp_total},
        std::pair{"extracellular pH", Signal_Kind::extracellular_ph},
        std::pair{"biomass production", Signal_Kind::biomass_production},
        std::pair{"sheet area", Signal_Kind::sheet_area},
        std::pair{"sheet local area", Signal_Kind::sheet_local_area},
        std::pair{"sheet free edge fraction", Signal_Kind::sheet_free_edge_fraction},
    };
    for (const auto& [name, kind] : cell_signals)
        add_signal(name, kind);

    const auto describe = [&](Behavior_Kind kind, Initial_Override initial = Initial_Override::unsupported,
                              unsigned int target = 0) {
        const auto index = static_cast<std::size_t>(map_index);
        if (behaviors.size() <= index)
            behaviors.resize(index + 1);
        behaviors[index] = {kind, target, initial};
    };

	// construct behaviors
	std::string name;
	std::string map_name;

	for( int i=0; i < m ; i++ )
	{
		map_index = i;
		name = microenvironment.density_names[i];
		map_name = name + " " + "secretion";

		// secretion rate
		behavior_to_int[ map_name ] = map_index;
        describe(Behavior_Kind::secretion, Initial_Override::stored_per_cell, i);

		// secretion target
		map_index = m+i;
		map_name = name + " " + "secretion target";
		behavior_to_int[ map_name ] = map_index;
        describe(Behavior_Kind::secretion_target, Initial_Override::stored_per_cell, i);
			// synonym
			map_name = name + " " + "secretion saturation density";
			behavior_to_int[ map_name ] = map_index;

		// uptake rate
		map_index = 2*m+i;
		map_name = name + " " + "uptake";
		behavior_to_int[ map_name ] = map_index;
        describe(Behavior_Kind::uptake, Initial_Override::stored_per_cell, i);

		// net export rate
		map_index = 3*m+i;
		map_name = name + " " + "export";
		behavior_to_int[ map_name ] = map_index;
        describe(Behavior_Kind::export_rate, Initial_Override::stored_per_cell, i);
	}

	map_index = 4*m;
	map_name = "cycle entry";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::cycle_entry, Initial_Override::unsupported);

		// synonym
		map_name = "exit from cycle phase 0";
		behavior_to_int[ map_name ] = map_index;

	// other cyle phases
	for( int i=1; i < 6; i++ )
	{
		map_index++;
		map_name = "exit from cycle phase " + std::to_string(i);
		behavior_to_int[ map_name ] = map_index;
        describe(Behavior_Kind::cycle_exit, Initial_Override::unsupported, i);
	}

	map_index++;
	map_name = "apoptosis";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::apoptosis, Initial_Override::stored_per_cell);

	map_index++;
	map_name = "necrosis";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::necrosis, Initial_Override::stored_per_cell);

	map_index++;
	map_name = "migration speed";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::migration_speed, Initial_Override::stored_per_cell);

	map_index++;
	map_name = "migration bias";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::migration_bias);

	map_index++;
	map_name = "migration persistence time";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::persistence_time);

	// chemotactic sensitivities
	for( int i=0; i < m ; i++ )
	{
		map_index++;
		std::string name = "chemotactic response to " + microenvironment.density_names[i];
		behavior_to_int[ name ] = map_index;
        describe(Behavior_Kind::chemotaxis, Initial_Override::unsupported, i);
		// synonym
		name = "chemotactic sensitivity to " + microenvironment.density_names[i];
		behavior_to_int[ name ] = map_index;
	}

	// cell-cell adhesion
	map_index++;
	map_name = "cell-cell adhesion";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::adhesion);

	map_index++;
	map_name = "cell-cell adhesion elastic constant";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::spring_elasticity);

    // cell adhesion affinities
	// cell-type specific adhesion
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = definitions.ordered.at(i).get();
		std::string temp =  "adhesive affinity to " + pCD->name;
		behavior_to_int[temp] = map_index;
        describe(Behavior_Kind::adhesion_affinity, Initial_Override::stored_per_cell, i);

		// synonym
		temp = "adhesive affinity to cell type " + std::to_string(pCD->type);
		behavior_to_int[temp] = map_index;
	}

	// max adhesion distance
	map_index++;
	map_name = "relative maximum adhesion distance";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::adhesion_distance);

	// cell-cell repulsion
	map_index++;
	map_name = "cell-cell repulsion";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::repulsion);

	// cell-BM adhesion
	map_index++;
	map_name = "cell-BM adhesion";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::basement_adhesion);
	behavior_to_int["cell-membrane adhesion"] = map_index;

	// cell-BM repulsion
	map_index++;
	map_name = "cell-BM repulsion";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::basement_repulsion);
	behavior_to_int["cell-membrane repulsion"] = map_index;

	map_index++;
	map_name = "phagocytose apoptotic cell";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::apoptotic_phagocytosis);

		// synonym "phagocytosis of apoptotic cell";
		behavior_to_int[ "phagocytosis of apoptotic cell" ] = map_index;
		behavior_to_int[ "phagocytosis of apoptotic cells" ] = map_index;

	map_index++;
	map_name = "phagocytose necrotic cell";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::necrotic_phagocytosis);

		// synonym "phagocytosis of necrotic cell";
		behavior_to_int[ "phagocytosis of necrotic cell" ] = map_index;
		behavior_to_int[ "phagocytosis of necrotic cells" ] = map_index;

	map_index++;
	map_name = "phagocytose other dead cell";
	behavior_to_int[ map_name ] = map_index;
    describe(Behavior_Kind::other_dead_phagocytosis);

		// synonym "phagocytosis of other dead cell";
		behavior_to_int[ "phagocytosis of other dead cell" ] = map_index;
		behavior_to_int[ "phagocytosis of other dead cells" ] = map_index;

	// phagocytosis of each live cell type
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = definitions.ordered.at(i).get();
		std::string temp =  "phagocytose " + pCD->name;
		behavior_to_int[temp] = map_index;
        describe(Behavior_Kind::live_phagocytosis, Initial_Override::unsupported, i);

		// synonym
		temp = "phagocytose cell type " + std::to_string(pCD->type);
		behavior_to_int[temp] = map_index;

		// synonym
		temp = "phagocytosis of " + std::to_string(pCD->type);
		behavior_to_int[temp] = map_index;
	}

	// attack of each live cell type
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = definitions.ordered.at(i).get();
		std::string temp =  "attack " + pCD->name;
		behavior_to_int[temp] = map_index;
        describe(Behavior_Kind::attack, Initial_Override::interaction_rate, i);
		// synonym
		temp = "attack cell type " + std::to_string(pCD->type);
		behavior_to_int[temp] = map_index;
	}

	// fusion
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = definitions.ordered.at(i).get();
		std::string temp =  "fuse to " + pCD->name;
		behavior_to_int[temp] = map_index;
        describe(Behavior_Kind::fusion, Initial_Override::unsupported, i);
		// synonym
		temp = "fuse to cell type " + std::to_string(pCD->type);
		behavior_to_int[temp] = map_index;
	}

	// transformation / transition
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = definitions.ordered.at(i).get();
		// std::string temp =  "transform to " + pCD->name;
		std::string temp =  "transition to " + pCD->name;
		behavior_to_int[temp] = map_index;
        describe(Behavior_Kind::transformation, Initial_Override::unsupported, i);


		// synonym
		temp = "transform to cell type " + std::to_string(pCD->type);
		behavior_to_int[temp] = map_index;

		temp = "transform to " + pCD->name;
		behavior_to_int[temp] = map_index;

		temp = "transition to cell type " + std::to_string(pCD->type);
		behavior_to_int[temp] = map_index;


	}

	// asymmetic division
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = definitions.ordered.at(i).get();
		std::string temp =  "asymmetric division to " + pCD->name;
		behavior_to_int[temp] = map_index;
        describe(Behavior_Kind::asymmetric_division, Initial_Override::unsupported, i);
	}

	// custom behaviors
	for( int nc=0 ; nc < definitions.ordered.front()->custom_data.scalar_count() ; nc++ )
	{
		map_index++;
		std::string custom_behavior_name = "custom:" ;
		custom_behavior_name += definitions.ordered.front()->custom_data.scalar_metadata(nc).name;
		behavior_to_int[custom_behavior_name] = map_index;

		// synonyms
		custom_behavior_name = "custom: " ;
		custom_behavior_name += definitions.ordered.front()->custom_data.scalar_metadata(nc).name;
		behavior_to_int[custom_behavior_name] = map_index;

		custom_behavior_name = "custom " ;
		custom_behavior_name += std::to_string(nc);
		behavior_to_int[custom_behavior_name] = map_index;
        describe(Behavior_Kind::custom_scalar, Initial_Override::custom_scalar, nc);
	}

	map_index++;
	map_name = "is_movable";
	behavior_to_int[map_name ] = map_index;
    describe(Behavior_Kind::movable, Initial_Override::stored_per_cell);
	// synonyms
	behavior_to_int["movable"] = map_index;
	behavior_to_int["is movable"] = map_index;

	// immunogenicity to each cell type
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = definitions.ordered.at(i).get();
		std::string map_name =  "immunogenicity to " + pCD->name;
		behavior_to_int[map_name ] = map_index;
        describe(Behavior_Kind::immunogenicity, Initial_Override::interaction_rate, i);

		// synonyms
		std::string temp1 = "immunogenicity to cell type " + std::to_string( pCD->type );
		behavior_to_int[temp1] = map_index;
	}

	map_index++;
	map_name = "cell attachment rate";
	behavior_to_int[map_name ] = map_index;
    describe(Behavior_Kind::attachment_rate);

	map_index++;
	map_name = "cell detachment rate";
	behavior_to_int[map_name ] = map_index;
    describe(Behavior_Kind::detachment_rate);

	map_index++;
	map_name = "maximum number of cell attachments";
	behavior_to_int[map_name ] = map_index;
    describe(Behavior_Kind::max_attachments, Initial_Override::stored_per_cell);

	map_index++;
	map_name = "attack damage rate";
	behavior_to_int[map_name ] = map_index;
    describe(Behavior_Kind::attack_damage, Initial_Override::interaction_rate);

	map_index++;
	map_name = "attack duration";
	behavior_to_int[map_name ] = map_index;
    describe(Behavior_Kind::attack_duration, Initial_Override::interaction_rate);

	map_index++;
	map_name = "damage rate";
	behavior_to_int[map_name ] = map_index;
    describe(Behavior_Kind::damage_rate, Initial_Override::stored_per_cell);

	map_index++;
	map_name = "damage repair rate";
	behavior_to_int[map_name ] = map_index;
    describe(Behavior_Kind::damage_repair_rate, Initial_Override::stored_per_cell);

    behavior_to_int["contractile strain"] = ++map_index;
    describe(Behavior_Kind::contractile_strain);

    behavior_to_int["migration speed fraction"] = ++map_index;
    describe(Behavior_Kind::migration_speed_fraction);

    behavior_to_int["cortical tension"] = ++map_index;
    describe(Behavior_Kind::cortical_tension);

    behavior_to_int["fiber alignment fraction"] = ++map_index;
    describe(Behavior_Kind::fiber_alignment_fraction);

    behavior_to_int["active area tension"] = ++map_index;
    describe(Behavior_Kind::active_area_tension);

	/* add new behaviors above this line */

}

}
