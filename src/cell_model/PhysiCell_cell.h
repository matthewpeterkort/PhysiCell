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

#ifndef __PhysiCell_cell_h__
#define __PhysiCell_cell_h__

#include <array>
#include <cstddef>
#include <memory>

#include "PhysiCell_custom.h"

#include "microenvironment/BioFVM.h"
#include "PhysiCell_phenotype.h"
#include "PhysiCell_constants.h"

#include "config/settings.h"

#include "PhysiCell_standard_models.h"
#include "PhysiCell_rules.h"

using namespace BioFVM; 

namespace PhysiCell{

struct Cell_Behavior
{
	BioFVM::gpu_motility_bias motility_bias = BioFVM::gpu_motility_bias::none;
	bool asymmetric_division = false;
	bool virtual_wall = false;
};

class Cell_Definition
{
 private:
 public: 
	int type; 
	std::string name; 

	bool is_movable; 
 
	Microenvironment* pMicroenvironment; 
	
	Custom_Cell_Data custom_data; 
	Cell_Behavior behavior;
	Cycle_Model cycle_model;
	double relative_rupture_volume = default_relative_rupture_volume;
	Phenotype phenotype;
	Hypothesis_Ruleset ruleset;

	explicit Cell_Definition(BioFVM::Microenvironment& field);
	Cell_Definition& operator=( const Cell_Definition& cd ); // copy assignment 
};

class Cell_Definitions
{
public:
    Cell_Definition& add(BioFVM::Microenvironment& field);
    std::vector<std::unique_ptr<Cell_Definition>> ordered;
    std::unordered_map<std::string, std::size_t> parsed_by_name;
    std::unordered_map<int, std::size_t> parsed_by_type;
    std::unordered_map<std::string, int> cell_definition_indices_by_name;
    std::unordered_map<int, int> cell_definition_indices_by_type;
};

class Scoped_Cell_Definitions
{
public:
    explicit Scoped_Cell_Definitions(Cell_Definitions& definitions);
    ~Scoped_Cell_Definitions();
    Scoped_Cell_Definitions(const Scoped_Cell_Definitions&) = delete;
    Scoped_Cell_Definitions& operator=(const Scoped_Cell_Definitions&) = delete;
};

Cell_Definitions& active_cell_definitions();
Cell_Definition& default_cell_definition();

class Config_Node;
void configure_cell_definitions(Config_Node root, BioFVM::Microenvironment& microenvironment);

Cell_Definition* find_cell_definition( std::string search_string ); // done 
Cell_Definition* find_cell_definition( int search_type );  

int find_cell_definition_index( std::string search_string ); // done 
int find_cell_definition_index( int search_type );  // done 



};

#endif
