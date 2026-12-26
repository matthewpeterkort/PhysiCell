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
#include <cmath>
#include "simulation/cell/input/cell_config.h"
#include "simulation/cell/model/constants.h"

#include <algorithm>
#include <cstring>
#include <iostream>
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
    const Model_List<physicell_api::PhaseTransitionT>& transitions, const Model_List<physicell_api::PhaseDurationT>& durations)
{
    const auto valid_phase = [&](int index) {
        return index >= 0 && static_cast<std::size_t>(index) < model.phases.size();
    };
    for (const auto& transition : transitions)
    {
        const auto start = checked_integer(transition->start.value_or(0));
        const auto end = checked_integer(transition->end.value_or(0));
        if (!valid_phase(start) || !valid_phase(end))
            throw std::invalid_argument("Invalid transition phase index in " + model.name);
        auto& links = model.phase_links[start];
        const auto link = std::find_if(links.begin(), links.end(),
            [end](const Phase_Link& candidate) { return candidate.end_phase_index == end; });
        if (link == links.end())
            throw std::invalid_argument("No transition from phase " + std::to_string(start) +
                                        " to phase " + std::to_string(end) + " in " + model.name);
        data.transition_rate(start, end) = transition->rate.value_or(0);
        link->fixed_duration = transition->fixed_duration.value_or(false);
        link->erlang_stages = 0;
    }
    for (const auto& duration : durations)
    {
        const auto index = checked_integer(duration->phase.value_or(0));
        if (!valid_phase(index) || model.phase_links[index].empty())
            throw std::invalid_argument("Invalid duration phase index in " + model.name);
        auto& link = model.phase_links[index].front();
        const double value = duration->duration.value_or(0);
        link.fixed_duration = duration->fixed_duration.value_or(false);
        link.erlang_stages = 0;
        if (const auto stages = duration->erlang_stages)
        {
            const auto count = checked_integer(*stages);
            if (count < 1 || count > std::numeric_limits<std::uint8_t>::max() || link.fixed_duration)
                throw std::invalid_argument("erlang_stages requires 1 to 255 stages and a stochastic duration");
            if (!(value > 0) || 1.0 / value > largest_real || !std::isnormal(real(1.0 / value)))
                throw std::invalid_argument("Erlang mean duration must give a positive rate in the selected precision");
            link.erlang_stages = static_cast<std::uint8_t>(count);
        }
        data.exit_rate(index) = link.erlang_stages ? 1.0 / value : 1.0 / (value + 1e-16);
    }
}

const Cycle_Model& selected_cycle(int model)
{
    const auto& models = standard_models();
    using C = PhysiCell_constants;
    if (model == C::advanced_Ki67_cycle_model) return models.Ki67_advanced;
    if (model == C::basic_Ki67_cycle_model) return models.Ki67_basic;
    if (model == C::flow_cytometry_cycle_model) return models.flow_cytometry_cycle_model;
    if (model == C::flow_cytometry_separated_cycle_model) return models.flow_cytometry_separated_cycle_model;
    if (model == C::cycling_quiescent_model) return models.cycling_quiescent;
    if (model == C::live_cells_cycle_model) return models.live;
    if (model == C::live_apoptotic_cycle_model || model == C::total_cells_cycle_model)
    {
        const auto name = model == C::live_apoptotic_cycle_model ? "live_apoptotic_cycle_model" : "total_cells_cycle_model";
        std::cout << "Warning: " << name << " not directly supported.\n"
                  << "         Substituting standard_models().live cells model. Set death rates=0.\n";
        return models.live;
    }
    throw std::invalid_argument("Warning: Unknown cycle model " + std::to_string(model));
}
}

void configure_cycle_and_death(Cell_Definition& cell, Cell_Definition* pParent,
                               const physicell_api::CellTraitsT& phenotype, const Cell_Definitions& definitions)
{
	if (const auto& node = phenotype.cycle)
	{
        auto& cycle = cell.phenotype.cycle;
        if (!node->model.empty())
        {
            const auto model = find_cycle_model_code(node->model);
            if (model < 0)
                throw std::invalid_argument("Unable to identify cycle model " + node->model);
            const auto& selected = selected_cycle(model);
            if (!pParent || cycle.model().code != selected.code)
            {
                cell.cycle_model = selected;
                cycle.sync_to_cycle_model(cell.cycle_model);
            }
        }
        else if (!pParent && (!node->transitions.empty() || !node->durations.empty() ||
                              node->initial_phase || node->initial_elapsed))
        {
            throw std::invalid_argument("Cycle timing requires a cycle model for " + cell.name);
        }

		configure_phase_times(cycle.model(), cycle.data,
		                      node->transitions, node->durations);

        if (const auto initial = node->initial_phase)
        {
            const auto phase = checked_integer(*initial);
            if (phase < 0 || static_cast<std::size_t>(phase) >= cycle.model().phases.size())
                throw std::invalid_argument("Initial cycle phase out of range for " + cell.name);
            cycle.data.current_phase_index = phase;
            cycle.data.elapsed_time_in_phase = 0;
        }
        if (const auto elapsed = node->initial_elapsed)
        {
            const auto time = *elapsed;
            if (!std::isfinite(time) || time < 0)
                throw std::invalid_argument("Initial cycle elapsed time must be finite and nonnegative");
            cycle.data.elapsed_time_in_phase = time;
        }

        if (const auto& division = node->asymmetric_division)
        {
            auto& probabilities = cycle.asymmetric_division.asymmetric_division_probabilities;
            if (division->enabled)
                cell.behavior.asymmetric_division = *division->enabled;
            if (division->has_probabilities() && division->probabilities.empty())
                std::ranges::fill(probabilities, 0);
            if (cell.behavior.asymmetric_division)
                for (const auto& probability : division->probabilities)
                {
                    const auto target = definitions.declared_index(probability->name);
                    if (target < 0)
                        throw std::invalid_argument("Could not find cell type " + probability->name +
                                                    " for asymmetric division in " + cell.name);
                    probabilities[target] = probability->value.value_or(0);
                }
        }
	}

	{
		for (const auto& node : phenotype.death)
		{
			const int model = find_cycle_model_code(node->model);
			if( model < 0 )
			{
				std::ostringstream message;
				message << "Error. Unable to identify death model "
					<< node->model
					<< " (" << model << ")";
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

			const double rate = node->rate.value_or(death_model_already_exists ? pD->rates[death_index] : 0);

			// get death model parameters

			Death_Parameters death_params;
			if (death_model_already_exists && pParent)
				death_params = pD->parameters(death_index);

			if (const auto& params = node->parameters)
			{
				if (params->unlysed_fluid_change_rate) death_params.unlysed_fluid_change_rate = *params->unlysed_fluid_change_rate;
				if (params->lysed_fluid_change_rate) death_params.lysed_fluid_change_rate = *params->lysed_fluid_change_rate;
				if (params->cytoplasmic_biomass_change_rate) death_params.cytoplasmic_biomass_change_rate = *params->cytoplasmic_biomass_change_rate;
				if (params->nuclear_biomass_change_rate) death_params.nuclear_biomass_change_rate = *params->nuclear_biomass_change_rate;
				if (params->calcification_rate) death_params.calcification_rate = *params->calcification_rate;
				if (params->relative_rupture_volume) death_params.relative_rupture_volume = *params->relative_rupture_volume;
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
                continue;
            }
            else
            {
                std::ostringstream message;
                message << "Warning: Unknown death model ";
                throw std::invalid_argument(message.str());
            }

            const auto& transitions = node->transitions;
			const auto& durations = node->durations;
			if (!transitions.empty() || !durations.empty())
			{
				auto& model = pD->edit_model(death_index);
				configure_phase_times(model, model.data, transitions, durations);
			}

		}

	}

}

} // namespace PhysiCell
