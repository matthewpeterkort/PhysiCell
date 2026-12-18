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

namespace PhysiCell{

Cell_Definition::Cell_Definition(Microenvironment& field, const Cell_Definitions& definitions)
    : type(0), name("unnamed"), is_movable(true), pMicroenvironment(&field)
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
	// set the microenvironment pointer
	pMicroenvironment = cd.pMicroenvironment;

	type = cd.type;
	name = cd.name;

	custom_data = cd.custom_data;
	behavior = cd.behavior;
	cycle_model = cd.cycle_model;
	relative_rupture_volume = cd.relative_rupture_volume;
	phenotype = cd.phenotype;

	return *this;
}



Cell_Definition& Cell_Definitions::add(Microenvironment& field)
{
    ordered.push_back(std::make_unique<Cell_Definition>(field, *this));
    return *ordered.back();
}

Cell_Definition* find_cell_definition(const Cell_Definitions& definitions, const std::string& name)
{
    const auto found = definitions.parsed_by_name.find(name);
    if (found != definitions.parsed_by_name.end())
        return definitions.ordered[found->second].get();
    std::cout << "Warning! Cell_Definition for " << name << " not found!" << std::endl;
    return nullptr;
}

Cell_Definition* find_cell_definition(const Cell_Definitions& definitions, int type)
{
    const auto found = definitions.parsed_by_type.find(type);
    if (found != definitions.parsed_by_type.end())
        return definitions.ordered[found->second].get();
    std::cout << "Warning! Cell_Definition for " << type << " not found!" << std::endl;
    return nullptr;
}

int find_cell_definition_index(const Cell_Definitions& definitions, const std::string& search_string)
{
	auto search = definitions.cell_definition_indices_by_name.find( search_string );
	// safety first!
	if( search != definitions.cell_definition_indices_by_name.end() )
	{
		// if the target is found, set the appropriate rate
		return search->second;
	}
	return -1;
}


int find_cell_definition_index(const Cell_Definitions& definitions, int search_type)
{
	auto search = definitions.cell_definition_indices_by_type.find( search_type );
	// safety first!
	if( search != definitions.cell_definition_indices_by_type.end() )
	{
		// if the target is found, set the appropriate rate
		return search->second;
	}
	return -1;
}



};
