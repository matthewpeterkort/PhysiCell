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
 

#ifndef __PhysiCell_signal_response__
#define __PhysiCell_signal_response__

#include "rules.h"

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace BioFVM { class Microenvironment; }

namespace PhysiCell {

class Cell_Definition;
class Cell_Definitions;
struct Phenotype;

enum class Behavior_Kind
{
    other, secretion, cycle_entry, apoptosis, necrosis, migration_speed, attack, transformation,
    custom_scalar, movable, damage_rate, damage_repair_rate, secretion_target, uptake, export_rate,
    cycle_exit, migration_bias, persistence_time, chemotaxis, adhesion, spring_elasticity,
    adhesion_affinity, adhesion_distance, repulsion, basement_adhesion, basement_repulsion,
    apoptotic_phagocytosis, necrotic_phagocytosis, other_dead_phagocytosis, live_phagocytosis,
    fusion, asymmetric_division, immunogenicity, attachment_rate, detachment_rate,
    max_attachments, attack_damage, attack_duration, contractile_strain, migration_speed_fraction, cortical_tension,
    fiber_alignment_fraction, active_area_tension
};

enum class Initial_Override
{
    unsupported, stored_per_cell, custom_scalar, interaction_rate
};

struct Behavior_Descriptor
{
    Behavior_Kind kind = Behavior_Kind::other;
    unsigned int target = 0;
    Initial_Override initial = Initial_Override::unsupported;
};

class Signal_Behavior
{
    BioFVM::Microenvironment& field;
    std::map<std::string, int, std::less<>> signal_to_int;
    std::map<std::string, int, std::less<>> behavior_to_int;
    std::vector<Signal_Descriptor> signals;
    std::vector<Behavior_Descriptor> behaviors;

public:
    Signal_Behavior(const Cell_Definitions& definitions, BioFVM::Microenvironment& field);
    std::optional<Signal_Descriptor> resolve_signal(std::string_view name) const;
    int find_behavior_index(std::string_view name) const;
    Behavior_Descriptor describe_behavior(int index) const;
    int custom_scalar_index(int behavior) const;
    bool has_buffer_model() const;
    void set_initial_behavior(Phenotype& phenotype, bool& movable, int index, double parameter) const;
    double get_single_base_behavior(Cell_Definition& definition, int index) const;
};

}; 

#endif 
