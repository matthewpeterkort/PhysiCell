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

#include <vector>
#include <string>
#include <unordered_map>
#include <iostream>
#include <fstream>

#ifndef __PhysiCell_custom__
#define __PhysiCell_custom__

#include <cstddef>
#include <iosfwd>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace PhysiCell
{
	
class Variable_Metadata
{
 public:
	std::string name;
	std::string units;
	bool conserved_quantity;
};

class Custom_Cell_Data
{
 private:
	struct Schema
	{
		std::vector<Variable_Metadata> scalars;
		std::vector<Variable_Metadata> vectors;
		std::unordered_map<std::string, int> scalar_indices;
	};
	using Vector_Values = std::vector<std::vector<double>>;
	std::shared_ptr<const Schema> schema;
	std::vector<double> scalar_values;
	std::unique_ptr<Vector_Values> vector_values;

	friend std::ostream& operator<<(std::ostream& os, const Custom_Cell_Data& data);

 public:
	Custom_Cell_Data() = default;
	Custom_Cell_Data(const Custom_Cell_Data& other);
	Custom_Cell_Data(Custom_Cell_Data&&) noexcept = default;
	Custom_Cell_Data& operator=(const Custom_Cell_Data& other);
	Custom_Cell_Data& operator=(Custom_Cell_Data&&) noexcept = default;

	std::size_t scalar_count() const { return scalar_values.size(); }
	std::size_t vector_count() const { return vector_values ? vector_values->size() : 0; }
	const Variable_Metadata& scalar_metadata(std::size_t index) const { return schema->scalars[index]; }
	const Variable_Metadata& vector_metadata(std::size_t index) const { return schema->vectors[index]; }
	const std::vector<double>& vector_value(std::size_t index) const { return (*vector_values)[index]; }
	std::vector<double>& vector_value(std::size_t index) { return (*vector_values)[index]; }

	int add_variable(const std::string& name, const std::string& units, double value,
	                 bool conserved = false);
	int add_variable(const std::string& name, double value);
	int add_vector_variable(const std::string& name, const std::string& units,
	                        const std::vector<double>& value, bool conserved = false);
	int add_vector_variable(const std::string& name, const std::vector<double>& value);
	void set_scalar_conserved(std::size_t index, bool conserved);
	void set_vector_conserved(std::size_t index, bool conserved);

	int find_variable_index(const std::string& name) const;
	int find_vector_variable_index(const std::string& name) const;
	double& operator[](std::size_t index) { return scalar_values[index]; }
	const double& operator[](std::size_t index) const { return scalar_values[index]; }
	double& operator[](const std::string& name);
};

}; 

#endif 
