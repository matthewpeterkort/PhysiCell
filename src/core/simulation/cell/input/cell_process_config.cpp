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
#include "io/input/model_fields.h"
#include "physicell_api/cell_generated.h"
#include "simulation/field/host/microenvironment.h"

#include <iostream>
#include <stdexcept>

namespace PhysiCell {

void configure_secretion_and_interactions(Cell_Definition& cell, const physicell_api::PhenotypeT& phenotype,
                                          BioFVM::Microenvironment& field, const Cell_Definitions& definitions)
{
    auto& secretion = cell.phenotype.secretion;
    for (const auto& input : phenotype.secretion)
    {
        const auto index = field.find_density_index(input->name);
        if (index < 0)
            throw std::invalid_argument("Error: attempted to set secretion/uptake/export for \"" + input->name +
                                        "\", which was not found in the microenvironment.");
        if (input->secretion_rate) secretion.secretion_rates[index] = *input->secretion_rate;
        if (input->secretion_target) secretion.saturation_densities[index] = *input->secretion_target;
        if (input->uptake_rate) secretion.uptake_rates[index] = *input->uptake_rate;
        if (input->net_export_rate) secretion.net_export_rates[index] = *input->net_export_rate;
    }

    const auto set_rates = [&](const Model_List<physicell_api::NamedValueT>& rates, std::vector<double>& destination,
                               const char* process, bool exclude_self = false) {
        for (const auto& rate : rates)
        {
            const auto index = definitions.declared_index(rate->name);
            const auto value = rate->value.value_or(0);
            if (index < 0)
                std::cout << "Warning: Could not find cell type " << rate->name << " for " << process
                          << " in " << cell.name << ". Ignoring this rate.\n";
            else if (exclude_self && rate->name == cell.name && value > 1e-16)
                std::cout << "Warning: Transformation from " << cell.name << " to " << rate->name
                          << " is not allowed. Ignoring this rate.\n";
            else
                destination[index] = value;
        }
    };

    if (const auto& input = phenotype.cell_interactions)
    {
        auto& interactions = cell.phenotype.cell_interactions;
        const auto dead_rate = input->dead_phagocytosis_rate.value_or(0);
        interactions.apoptotic_phagocytosis_rate = input->apoptotic_phagocytosis_rate.value_or(dead_rate);
        interactions.necrotic_phagocytosis_rate = input->necrotic_phagocytosis_rate.value_or(dead_rate);
        interactions.other_dead_phagocytosis_rate = input->other_dead_phagocytosis_rate.value_or(dead_rate);
        set_rates(input->live_phagocytosis_rates, interactions.live_phagocytosis_rates, "phagocytosis");
        set_rates(input->attack_rates, interactions.attack_rates, "cell attack");
        interactions.attack_damage_rate = input->attack_damage_rate.value_or(0);
        interactions.attack_duration = input->attack_duration.value_or(0);
        set_rates(input->fusion_rates, interactions.fusion_rates, "cell fusion");
    }
    if (const auto& input = phenotype.cell_transformations)
        set_rates(input->transformation_rates, cell.phenotype.cell_transformations.transformation_rates,
                  "cell transformation", true);
    if (const auto& input = phenotype.cell_integrity)
    {
        auto& integrity = cell.phenotype.cell_integrity;
        if (input->damage_rate) integrity.damage_rate = *input->damage_rate;
        if (input->damage_repair_rate) integrity.damage_repair_rate = *input->damage_repair_rate;
    }
}

} // namespace PhysiCell
