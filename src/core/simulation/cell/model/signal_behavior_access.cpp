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

#include <limits>
#include <stdexcept>

using namespace BioFVM;

namespace PhysiCell{

std::optional<Signal_Descriptor> Signal_Behavior::resolve_signal(std::string_view name) const
{
    const auto found = signal_to_int.find(name);
    if (found == signal_to_int.end())
        return std::nullopt;
    const auto substrate = field.find_density_index(std::string(name));
    if (substrate >= 0)
        return Signal_Descriptor{Signal_Kind::substrate, static_cast<unsigned int>(substrate)};
    return signals[found->second];
}

int Signal_Behavior::find_behavior_index(std::string_view name) const
{
    const auto found = behavior_to_int.find(name);
    return found == behavior_to_int.end() ? -1 : found->second;
}

Behavior_Descriptor Signal_Behavior::describe_behavior(int index) const
{
    if (index < 0 || static_cast<std::size_t>(index) >= behaviors.size())
        return {};
    return behaviors[index];
}

bool Signal_Behavior::has_buffer_model() const
{
    return field.options.buffer.active;
}

int Signal_Behavior::custom_scalar_index(int behavior) const
{
    const auto descriptor = describe_behavior(behavior);
    return descriptor.kind == Behavior_Kind::custom_scalar ? static_cast<int>(descriptor.target) : -1;
}

namespace
{
double* stored_behavior(Phenotype& phenotype, Behavior_Descriptor behavior)
{
    switch (behavior.kind)
    {
    case Behavior_Kind::secretion:
        return &phenotype.secretion.secretion_rates[behavior.target];
    case Behavior_Kind::secretion_target:
        return &phenotype.secretion.saturation_densities[behavior.target];
    case Behavior_Kind::uptake:
        return &phenotype.secretion.uptake_rates[behavior.target];
    case Behavior_Kind::export_rate:
        return &phenotype.secretion.net_export_rates[behavior.target];
    case Behavior_Kind::adhesion_affinity:
        return &phenotype.mechanics.cell_adhesion_affinities[behavior.target];
    case Behavior_Kind::apoptosis:
    case Behavior_Kind::necrosis:
    {
        const auto code = behavior.kind == Behavior_Kind::apoptosis ?
            PhysiCell_constants::apoptosis_death_model : PhysiCell_constants::necrosis_death_model;
        const auto model = phenotype.death.find_death_model_index(code);
        if (model < 0)
            throw std::invalid_argument("Behavior requires the corresponding death model");
        return &phenotype.death.rates[model];
    }
    case Behavior_Kind::migration_speed:
        return &phenotype.motility.migration_speed;
    case Behavior_Kind::damage_rate:
        return &phenotype.cell_integrity.damage_rate;
    case Behavior_Kind::damage_repair_rate:
        return &phenotype.cell_integrity.damage_repair_rate;
    default:
        return nullptr;
    }
}
}

void Signal_Behavior::set_initial_behavior(Phenotype& phenotype, bool& movable, int index, double parameter) const
{
    const auto behavior = describe_behavior(index);
    if (behavior.kind == Behavior_Kind::movable)
        movable = parameter > 0.5;
    else if (behavior.kind == Behavior_Kind::max_attachments)
    {
        if (!(parameter >= 0 && parameter <= std::numeric_limits<int>::max()))
            throw std::invalid_argument("Maximum attachments exceeds the supported range");
        phenotype.mechanics.maximum_number_of_attachments = static_cast<int>(parameter);
    }
    else if (auto* value = stored_behavior(phenotype, behavior))
        *value = parameter;
    else
        throw std::logic_error("Initial behavior was not validated");
}

double Signal_Behavior::get_single_base_behavior(Cell_Definition& definition, int index) const
{
    const auto behavior = describe_behavior(index);
    auto& phenotype = definition.phenotype;
    if (const auto* value = stored_behavior(phenotype, behavior))
        return *value;
    const auto target = behavior.target;
    switch (behavior.kind)
    {
    case Behavior_Kind::movable: return definition.is_movable;
    case Behavior_Kind::attack: return phenotype.cell_interactions.attack_rates[target];
    case Behavior_Kind::transformation: return phenotype.cell_transformations.transformation_rates[target];
    case Behavior_Kind::custom_scalar: return definition.custom_data[target];
    case Behavior_Kind::cycle_entry:
    case Behavior_Kind::cycle_exit:
        return target < phenotype.cycle.model().phases.size() ? phenotype.cycle.data.exit_rate(target) : 0.0;
    case Behavior_Kind::migration_bias: return phenotype.motility.migration_bias;
    case Behavior_Kind::migration_speed_fraction: return 1.0;
    case Behavior_Kind::persistence_time: return phenotype.motility.persistence_time;
    case Behavior_Kind::contractile_strain: return phenotype.plate.spreading.contractile_strain;
    case Behavior_Kind::cortical_tension:
    case Behavior_Kind::active_area_tension:
    case Behavior_Kind::fiber_alignment_fraction: return 0.0;
    case Behavior_Kind::chemotaxis: return phenotype.motility.chemotactic_sensitivities[target];
    case Behavior_Kind::adhesion: return phenotype.mechanics.cell_cell_adhesion_strength;
    case Behavior_Kind::spring_elasticity: return phenotype.mechanics.attachment_elastic_constant;
    case Behavior_Kind::adhesion_distance: return phenotype.mechanics.relative_maximum_adhesion_distance;
    case Behavior_Kind::repulsion: return phenotype.mechanics.cell_cell_repulsion_strength;
    case Behavior_Kind::basement_adhesion: return phenotype.mechanics.cell_BM_adhesion_strength;
    case Behavior_Kind::basement_repulsion: return phenotype.mechanics.cell_BM_repulsion_strength;
    case Behavior_Kind::apoptotic_phagocytosis: return phenotype.cell_interactions.apoptotic_phagocytosis_rate;
    case Behavior_Kind::necrotic_phagocytosis: return phenotype.cell_interactions.necrotic_phagocytosis_rate;
    case Behavior_Kind::other_dead_phagocytosis: return phenotype.cell_interactions.other_dead_phagocytosis_rate;
    case Behavior_Kind::live_phagocytosis: return phenotype.cell_interactions.live_phagocytosis_rates[target];
    case Behavior_Kind::fusion: return phenotype.cell_interactions.fusion_rates[target];
    case Behavior_Kind::asymmetric_division:
        return phenotype.cycle.asymmetric_division.asymmetric_division_probabilities[target];
    case Behavior_Kind::immunogenicity: return phenotype.cell_interactions.immunogenicities[target];
    case Behavior_Kind::attachment_rate: return phenotype.mechanics.attachment_rate;
    case Behavior_Kind::detachment_rate: return phenotype.mechanics.detachment_rate;
    case Behavior_Kind::max_attachments: return phenotype.mechanics.maximum_number_of_attachments;
    case Behavior_Kind::attack_damage: return phenotype.cell_interactions.attack_damage_rate;
    case Behavior_Kind::attack_duration: return phenotype.cell_interactions.attack_duration;
    default: return index < 0 ? 0.0 : -1.0;
    }
}

} // namespace PhysiCell
