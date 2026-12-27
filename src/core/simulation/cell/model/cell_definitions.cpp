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

#include "cell_definitions.h"

#include <stdexcept>

namespace PhysiCell{

Cell_Definition::Cell_Definition(BioFVM::Microenvironment& field, const Cell_Definitions& definitions)
    : type(0), name("unnamed"), is_movable(true)
{
    phenotype.cell_interactions.sync_to_cell_definitions(definitions);
    phenotype.cell_transformations.sync_to_cell_definitions(definitions);
    phenotype.cycle.asymmetric_division.sync_to_cell_definitions(definitions);
    phenotype.motility.sync_to_microenvironment(&field);
    phenotype.secretion.sync_to_microenvironment(&field);
    phenotype.mechanics.sync_to_cell_definitions(definitions);
}

Cell_Definition& Cell_Definition::operator=( const Cell_Definition& cd )
{

	type = cd.type;
	name = cd.name;

	custom_data = cd.custom_data;
	behavior = cd.behavior;
	cycle_model = cd.cycle_model;
	relative_rupture_volume = cd.relative_rupture_volume;
	phenotype = cd.phenotype;
	if (phenotype.cycle.pCycle_Model == &cd.cycle_model)
		phenotype.cycle.pCycle_Model = &cycle_model;
	if (phenotype.cycle.data.pCycle_Model == &cd.cycle_model)
		phenotype.cycle.data.pCycle_Model = &cycle_model;

	return *this;
}



Cell_Definition& Cell_Definitions::add(BioFVM::Microenvironment& field)
{
    ordered.push_back(std::make_unique<Cell_Definition>(field, *this));
    return *ordered.back();
}

void Cell_Definitions::declare_type(const std::string& name, int type, int index)
{
    if (name.empty() || type < 0)
        throw std::invalid_argument("Cell definitions require a nonnegative ID and a name");
    if (indices_by_name.contains(name) || indices_by_type.contains(type))
        throw std::invalid_argument("Duplicate cell definition name or ID for " + name);
    indices_by_name.emplace(name, index);
    indices_by_type.emplace(type, index);
}

void Cell_Definitions::register_loaded(const Cell_Definition& definition)
{
    if (loaded_count >= ordered.size() || ordered[loaded_count].get() != &definition)
        throw std::logic_error("Cell definitions must be registered in declaration order");
    ++loaded_count;
}

int Cell_Definitions::declared_index(const std::string& name) const
{
    const auto found = indices_by_name.find(name);
    return found == indices_by_name.end() ? -1 : found->second;
}

int Cell_Definitions::declared_index(int type) const
{
    const auto found = indices_by_type.find(type);
    return found == indices_by_type.end() ? -1 : found->second;
}

Cell_Definition* Cell_Definitions::find_loaded(const std::string& name) const
{
    const auto index = declared_index(name);
    return index >= 0 && static_cast<std::size_t>(index) < loaded_count ? ordered[index].get() : nullptr;
}

Cell_Definition* Cell_Definitions::find_loaded(int type) const
{
    const auto index = declared_index(type);
    return index >= 0 && static_cast<std::size_t>(index) < loaded_count ? ordered[index].get() : nullptr;
}
}
