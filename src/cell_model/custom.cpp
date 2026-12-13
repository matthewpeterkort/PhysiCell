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

#include "custom.h"

#include <ostream>
#include <stdexcept>
#include <utility>

namespace PhysiCell
{

Custom_Cell_Data::Custom_Cell_Data(const Custom_Cell_Data& other)
	: schema(other.schema), scalar_values(other.scalar_values),
	  vector_values(other.vector_values ? std::make_unique<Vector_Values>(*other.vector_values) : nullptr)
{
}

Custom_Cell_Data& Custom_Cell_Data::operator=(const Custom_Cell_Data& other)
{
	if (this != &other)
		*this = Custom_Cell_Data(other);
	return *this;
}

int Custom_Cell_Data::add_variable(const std::string& name, const std::string& units,
                                   double value, bool conserved)
{
	auto updated = schema ? std::make_shared<Schema>(*schema) : std::make_shared<Schema>();
	const auto index = static_cast<int>(scalar_count());
	updated->scalars.push_back({name, units, conserved});
	updated->scalar_indices[name] = index;
	scalar_values.push_back(value);
	schema = std::move(updated);
	return index;
}

int Custom_Cell_Data::add_variable(const std::string& name, double value)
{
	return add_variable(name, "dimensionless", value);
}

int Custom_Cell_Data::add_vector_variable(const std::string& name, const std::string& units,
                                          const std::vector<double>& value, bool conserved)
{
	auto updated = schema ? std::make_shared<Schema>(*schema) : std::make_shared<Schema>();
	const auto index = static_cast<int>(vector_count());
	updated->vectors.push_back({name, units, conserved});
	if (vector_values)
		vector_values->push_back(value);
	else
		vector_values = std::make_unique<Vector_Values>(1, value);
	schema = std::move(updated);
	return index;
}

int Custom_Cell_Data::add_vector_variable(const std::string& name, const std::vector<double>& value)
{
	return add_vector_variable(name, "dimensionless", value);
}

void Custom_Cell_Data::set_scalar_conserved(std::size_t index, bool conserved)
{
	if (scalar_metadata(index).conserved_quantity != conserved)
	{
		auto updated = std::make_shared<Schema>(*schema);
		updated->scalars[index].conserved_quantity = conserved;
		schema = std::move(updated);
	}
}

void Custom_Cell_Data::set_vector_conserved(std::size_t index, bool conserved)
{
	if (vector_metadata(index).conserved_quantity != conserved)
	{
		auto updated = std::make_shared<Schema>(*schema);
		updated->vectors[index].conserved_quantity = conserved;
		schema = std::move(updated);
	}
}

int Custom_Cell_Data::find_variable_index(const std::string& name) const
{
	if (schema)
	{
		const auto index = schema->scalar_indices.find(name);
		if (index != schema->scalar_indices.end())
			return index->second;
	}
	return -1;
}

int Custom_Cell_Data::find_vector_variable_index(const std::string& name) const
{
	for (std::size_t index = 0; index < vector_count(); ++index)
		if (vector_metadata(index).name == name)
			return static_cast<int>(index);
	return -1;
}

double& Custom_Cell_Data::operator[](const std::string& name)
{
	const int index = find_variable_index(name);
	if (index < 0)
		throw std::out_of_range("Unknown custom scalar: " + name);
	return scalar_values[index];
}

std::ostream& operator<<(std::ostream& os, const Custom_Cell_Data& data)
{
	os << "Custom data (scalar): " << std::endl;
	for (std::size_t index = 0; index < data.scalar_count(); ++index)
	{
		const auto& meta = data.scalar_metadata(index);
		os << index << ": " << meta.name << ": " << data[index] << " " << meta.units << std::endl;
	}
	os << "Custom data (vector): " << std::endl;
	for (std::size_t index = 0; index < data.vector_count(); ++index)
	{
		const auto& meta = data.vector_metadata(index);
		const auto& values = data.vector_value(index);
		os << index << ": " << meta.name << ": ";
		if (values.empty())
			os << "[empty]";
		else
		{
			os << values.front();
			for (std::size_t coordinate = 1; coordinate < values.size(); ++coordinate)
				os << "," << values[coordinate];
			os << " (" << meta.units << ")";
		}
		os << std::endl;
	}
	return os;
}

}
