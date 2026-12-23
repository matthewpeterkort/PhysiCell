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

#include <cmath>
#include "simulation/cell/input/cell_config.h"
#include "simulation/cell/model/constants.h"
#include "simulation/numerics/vector_math.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

using namespace BioFVM;

namespace PhysiCell {

namespace
{
void configure_phase_times(Cycle_Model& model, Cycle_Data& data,
    std::span<const Config_Node> transitions, std::span<const Config_Node> durations)
{
    const auto valid_phase = [&](int index) {
        return index >= 0 && static_cast<std::size_t>(index) < model.phases.size();
    };
    for (const auto transition : transitions)
    {
        if (transition.get("erlang_stages"))
            throw std::invalid_argument("Specify erlang_stages on a phase duration");
        const auto start = transition.get("start_index").as_int();
        const auto end = transition.get("end_index").as_int();
        if (!valid_phase(start) || !valid_phase(end))
            throw std::invalid_argument("Invalid transition phase index in " + model.name);
        auto& links = model.phase_links[start];
        const auto link = std::find_if(links.begin(), links.end(),
            [end](const Phase_Link& candidate) { return candidate.end_phase_index == end; });
        if (link == links.end())
            throw std::invalid_argument("No transition from phase " + std::to_string(start) +
                                        " to phase " + std::to_string(end) + " in " + model.name);
        data.transition_rate(start, end) = transition.get("value").as_double();
        link->fixed_duration = transition.get("fixed_duration").as_bool();
        link->erlang_stages = 0;
    }
    for (const auto duration : durations)
    {
        const auto index = duration.get("index").as_int();
        if (!valid_phase(index) || model.phase_links[index].empty())
            throw std::invalid_argument("Invalid duration phase index in " + model.name);
        auto& link = model.phase_links[index].front();
        const double value = duration.get("value").as_double();
        link.fixed_duration = duration.get("fixed_duration").as_bool();
        link.erlang_stages = 0;
        if (const auto stages = duration.get("erlang_stages"))
        {
            const auto count = stages.as_int();
            if (count < 1 || count > std::numeric_limits<std::uint8_t>::max() || link.fixed_duration)
                throw std::invalid_argument("erlang_stages requires 1 to 255 stages and a stochastic duration");
            if (!(value > 0) || 1.0 / value > largest_real || !std::isnormal(real(1.0 / value)))
                throw std::invalid_argument("Erlang mean duration must give a positive rate in the selected precision");
            link.erlang_stages = static_cast<std::uint8_t>(count);
        }
        data.exit_rate(index) = link.erlang_stages ? 1.0 / value : 1.0 / (value + 1e-16);
    }
}
}

void configure_cycle_and_death(Cell_Definition& cell, Cell_Definition* pParent,
                               Config_Node cd_node, const Cell_Definitions& definitions)
{
    Config_Node node = cd_node.get("phenotype");
	// set up the cell cycle
	// make sure the standard cycle models are defined

	node = node.get( "cycle" );
	if( node )
	{
		const auto code = node.get("code");
		const auto name = node.get("name").as_string();
		const auto model = *code.as_string() ? code.as_int() : find_cycle_model_code(name);
		if (model < 0)
			throw std::invalid_argument("Unable to identify cycle model " + std::string(name));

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
		cell.phenotype.cycle.sync_to_cycle_model(cell.cycle_model);

		auto& cycle = cell.phenotype.cycle;
		if (pParent && cycle.model().code == pParent->phenotype.cycle.model().code)
		{
			// A duration's distribution and rate are inherited together.
			cell.cycle_model.phase_links = pParent->phenotype.cycle.model().phase_links;
			cycle.data = pParent->phenotype.cycle.data;
			cycle.data.pCycle_Model = &cell.cycle_model;
		}

		configure_phase_times(cycle.model(), cycle.data,
		                      node.get("phase_transition_rates").items(), node.get("phase_durations").items());

        if (const auto initial = node.get("initial_phase"))
        {
            const auto phase = initial.as_int();
            if (phase < 0 || static_cast<std::size_t>(phase) >= cycle.model().phases.size())
                throw std::invalid_argument("Initial cycle phase out of range for " + cell.name);
            cycle.data.current_phase_index = phase;
            cycle.data.elapsed_time_in_phase = 0;
        }
        if (const auto elapsed = node.get("initial_elapsed"))
        {
            const auto time = elapsed.as_double();
            if (!std::isfinite(time) || time < 0)
                throw std::invalid_argument("Initial cycle elapsed time must be finite and nonnegative");
            cycle.data.elapsed_time_in_phase = time;
        }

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
				const auto target_index = definitions.declared_index(target_name);
				if (target_index >= 0)
				{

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

			auto transition_node = node.get("phase_transition_rates");
			if (const auto legacy = node.get("transition_rates"))
			{
				transition_node = legacy;
				std::cout << "Warning: transition_rates is deprecated. Use death.model.phase_transition_rates.\n";
			}
			const auto transitions = transition_node.items();
			const auto durations = node.get("phase_durations").items();
			if (!transitions.empty() || !durations.empty())
			{
				auto& model = pD->edit_model(death_index);
				configure_phase_times(model, model.data, transitions, durations);
			}

		}

	}

}



} // namespace PhysiCell
