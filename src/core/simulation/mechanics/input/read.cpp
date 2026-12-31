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

#include <algorithm>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

using namespace BioFVM;

namespace PhysiCell {

static void validate_temporal_motility(const Motility& motility, Motility_Bias bias,
                                       const Microenvironment& microenvironment)
{
    if (!motility.temporal_chemotaxis)
        return;
    if (microenvironment.options.time_units != "min" ||
        microenvironment.options.spatial_units != "micron")
        throw std::invalid_argument(
            "temporal_chemotaxis requires overall time_units min and space_units micron");
    if (bias != Motility_Bias::none)
        throw std::invalid_argument(
            "temporal_chemotaxis cannot be combined with enabled chemotaxis or advanced_chemotaxis");
    if (motility.migration_bias != 0.0)
        throw std::invalid_argument(
            "temporal_chemotaxis cannot be combined with a nonzero migration_bias");
    if (!std::isfinite(motility.persistence_time) || !(motility.persistence_time > 0.0))
        throw std::invalid_argument("temporal_chemotaxis requires a finite positive persistence_time");
    if (!std::isfinite(motility.persistence_time_spread) || motility.persistence_time_spread < 0.0)
        throw std::invalid_argument("persistence_time_spread must be finite and nonnegative");
    if (motility.persistence_time_spread_per_cell && !(motility.persistence_time_spread > 0.0))
        throw std::invalid_argument("persistence_time_spread_per_cell requires a positive persistence_time_spread");
    if (!std::isfinite(motility.migration_speed) || motility.migration_speed < 0.0)
        throw std::invalid_argument("temporal_chemotaxis requires a finite nonnegative speed");
    if (motility.temporal_substrate < 0 ||
        static_cast<unsigned int>(motility.temporal_substrate) >= microenvironment.number_of_densities())
        throw std::invalid_argument("temporal_chemotaxis substrate index is out of range");
    if (!std::isfinite(motility.temporal_half_saturation) || !(motility.temporal_half_saturation > 0.0))
        throw std::invalid_argument("temporal_chemotaxis.half_saturation must be finite and positive");
    if (!std::isfinite(motility.temporal_adaptation_time) || !(motility.temporal_adaptation_time > 0.0))
        throw std::invalid_argument("temporal_chemotaxis.adaptation_time must be finite and positive");
    if (!std::isfinite(motility.temporal_tumble_response) || motility.temporal_tumble_response < 0.0)
        throw std::invalid_argument("temporal_chemotaxis.tumble_response must be finite and nonnegative");
    if (!std::isfinite(motility.temporal_turn_concentration) || motility.temporal_turn_concentration < 0.0)
        throw std::invalid_argument("temporal_chemotaxis.turn_concentration must be finite and nonnegative");
    if (!std::isfinite(motility.temporal_twiddle_time) || motility.temporal_twiddle_time < 0.0)
        throw std::invalid_argument("temporal_chemotaxis.twiddle_time must be finite and nonnegative");
    if (!std::isfinite(motility.temporal_level_response) || motility.temporal_level_response < 0.0)
        throw std::invalid_argument("temporal_chemotaxis.level_response must be finite and nonnegative");
    if (!std::isfinite(motility.temporal_inhibition_response) || motility.temporal_inhibition_response < 0.0)
        throw std::invalid_argument("temporal_chemotaxis.inhibition_response must be finite and nonnegative");
    if (motility.temporal_inhibition_response > 0.0 &&
        (!std::isfinite(motility.temporal_inhibition_half_saturation) ||
         !(motility.temporal_inhibition_half_saturation > motility.temporal_half_saturation)))
        throw std::invalid_argument(
            "temporal_chemotaxis.inhibition_half_saturation must be finite and greater than half_saturation "
            "when inhibition_response > 0");
    if (!std::isfinite(motility.temporal_rate_response) || motility.temporal_rate_response < 0.0)
        throw std::invalid_argument("temporal_chemotaxis.rate_response must be finite and nonnegative");
    if (!std::isfinite(motility.temporal_signal_scale) || motility.temporal_signal_scale < 0.0)
        throw std::invalid_argument("temporal_chemotaxis.signal_scale must be finite and nonnegative");
    if (motility.temporal_rate_response > 0.0 && !(motility.temporal_signal_scale > 0.0))
        throw std::invalid_argument("temporal_chemotaxis.signal_scale must be positive when rate_response > 0");
    if (!std::isfinite(motility.temporal_initial_adaptation) || motility.temporal_initial_adaptation < 0.0 ||
        motility.temporal_initial_adaptation > 1.0)
        throw std::invalid_argument("temporal_chemotaxis.initial_adaptation must be in [0,1]");
}

void configure_volume_mechanics_motility(Cell_Definition& cell, const physicell_api::CellTraitsT& phenotype,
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

		if (node->cell_bm_adhesion_strength) pM->cell_BM_adhesion_strength = *node->cell_bm_adhesion_strength;

		if (node->cell_cell_repulsion_strength) pM->cell_cell_repulsion_strength = *node->cell_cell_repulsion_strength;

		if (node->cell_bm_repulsion_strength) pM->cell_BM_repulsion_strength = *node->cell_bm_repulsion_strength;

		if (node->relative_maximum_adhesion_distance) pM->relative_maximum_adhesion_distance = *node->relative_maximum_adhesion_distance;

        if (node->has_affinities() && node->affinities.empty())
            std::ranges::fill(pM->cell_adhesion_affinities, 1);
        for (const auto& affinity : node->affinities)
        {
            const int index = definitions.declared_index(affinity->name);
            if (index < 0)
                throw std::invalid_argument("Unknown adhesion target " + affinity->name);
            pM->cell_adhesion_affinities[index] = required(affinity->value, "affinity");
        }

        const auto& relative = node->relative_equilibrium;
        if (relative && relative->enabled.value_or(relative->value.has_value()))
            pM->set_relative_equilibrium_distance(required(relative->value, "relative_equilibrium.value"));
        const auto& absolute = node->absolute_equilibrium;
        if (absolute && absolute->enabled.value_or(absolute->value.has_value()))
            pM->set_absolute_equilibrium_distance(cell.phenotype, required(absolute->value, "absolute_equilibrium.value"));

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
		if (node->persistence_time_spread) pMot->persistence_time_spread = *node->persistence_time_spread;
		if (node->persistence_time_spread_per_cell) pMot->persistence_time_spread_per_cell = *node->persistence_time_spread_per_cell;

        if (node->enabled) pMot->is_motile = *node->enabled;
        if (node->planar) pMot->restrict_to_2D = *node->planar;
        pMot->restrict_to_2D |= microenvironment.options.simulate_2D;

        auto& bias = cell.behavior.motility_bias;
        if (const auto& simple = node->chemotaxis)
        {
            const bool enabled = simple->enabled.value_or(true);
            if (enabled)
                bias = Motility_Bias::single;
            else if (bias == Motility_Bias::single)
                bias = Motility_Bias::none;
            if (!simple->substrate.empty() || enabled)
            {
                const auto index = microenvironment.find_density_index(simple->substrate);
                if (index < 0)
                    throw std::invalid_argument("Unknown chemotaxis substrate " + simple->substrate);
                pMot->chemotaxis_index = index;
            }
            if (simple->direction)
                pMot->chemotaxis_direction = checked_integer(*simple->direction);
        }
        if (const auto& advanced = node->advanced_chemotaxis)
        {
            if (advanced->enabled.value_or(true))
                bias = advanced->normalize_each_gradient.value_or(false)
                    ? Motility_Bias::normalized_weighted : Motility_Bias::weighted;
            else if (bias == Motility_Bias::weighted || bias == Motility_Bias::normalized_weighted)
                bias = Motility_Bias::none;
            if (advanced->has_sensitivities() && advanced->sensitivities.empty())
                std::ranges::fill(pMot->chemotactic_sensitivities, 0);
            for (const auto& sensitivity : advanced->sensitivities)
            {
                const auto index = microenvironment.find_density_index(sensitivity->substrate);
                if (index < 0)
                    throw std::invalid_argument("Unknown advanced chemotaxis substrate " + sensitivity->substrate);
                pMot->chemotactic_sensitivities[index] = required(sensitivity->value, "sensitivity");
            }
        }
        if (const auto& temporal = node->temporal_chemotaxis)
        {
            const std::string& substrate = required(temporal->substrate, "temporal_chemotaxis.substrate");
            const int substrate_index = microenvironment.find_density_index(substrate);
            if (substrate_index < 0)
                throw std::invalid_argument("Unknown temporal chemotaxis substrate " + substrate);
            pMot->temporal_substrate = substrate_index;
            pMot->temporal_half_saturation =
                required(temporal->half_saturation, "temporal_chemotaxis.half_saturation");
            pMot->temporal_adaptation_time =
                required(temporal->adaptation_time, "temporal_chemotaxis.adaptation_time");
            pMot->temporal_tumble_response =
                required(temporal->tumble_response, "temporal_chemotaxis.tumble_response");
            if (temporal->initial_adaptation)
                pMot->temporal_initial_adaptation = *temporal->initial_adaptation;
            if (temporal->turn_concentration)
                pMot->temporal_turn_concentration = *temporal->turn_concentration;
            if (temporal->twiddle_time)
                pMot->temporal_twiddle_time = *temporal->twiddle_time;
            if (temporal->level_response)
                pMot->temporal_level_response = *temporal->level_response;
            if (temporal->inhibition_response)
                pMot->temporal_inhibition_response = *temporal->inhibition_response;
            if (temporal->inhibition_half_saturation)
                pMot->temporal_inhibition_half_saturation = *temporal->inhibition_half_saturation;
            if (temporal->rate_response)
                pMot->temporal_rate_response = *temporal->rate_response;
            if (temporal->signal_scale)
                pMot->temporal_signal_scale = *temporal->signal_scale;
            if (temporal->rectified_response)
                pMot->temporal_rectified_response = *temporal->rectified_response;
            pMot->temporal_chemotaxis = temporal->enabled.value_or(true);
        }
        validate_temporal_motility(*pMot, bias, microenvironment);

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

    if (!phenotype.motility)
        validate_temporal_motility(cell.phenotype.motility, cell.behavior.motility_bias, microenvironment);

}

} // namespace PhysiCell
