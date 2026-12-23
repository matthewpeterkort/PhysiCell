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

#include "initial_tissue.h"

#include "io/input/yaml_config.h"
#include "simulation/population/setup/initial_tissue.h"

#include <filesystem>
#include <stdexcept>

namespace PhysiCell
{
Initial_Tissue configure_initial_tissue(Config_Node root, std::size_t cells_per_type)
{
	Initial_Tissue tissue;
	tissue.cells_per_type = cells_per_type;
	const auto positions = root.get("initial_conditions").get("cell_positions");
	if (positions.get("enabled").as_bool())
	{
		const std::string_view type = positions.get("type").as_string("csv");
		if (type != "csv" && type != "CSV")
			throw std::invalid_argument("Cell positions require CSV");
		const std::filesystem::path filename = positions.get("filename").as_string();
		if (const auto csv = positions.get("csv_data"))
		{
			const std::string data = csv.as_string();
			if (data.find_first_not_of(" \r\n\t") == std::string::npos || !filename.empty() || positions.get("folder"))
				throw std::invalid_argument("Provide nonempty cell_positions.csv_data without a filename or folder");
			tissue.positions_csv = data;
		}
		else
		{
			if (filename.empty())
				throw std::invalid_argument("Enabled cell_positions requires a filename or csv_data");
			const std::filesystem::path folder = positions.get("folder").as_string();
			tissue.positions = (folder / filename).string();
		}
	}
	for (const auto type : root.get("cell_definitions").items())
	{
		const auto group = type.get("initial_parameter_distributions");
		if (!group || !group.get("enabled").as_bool(true))
			continue;
		for (const auto distribution : group.get("distributions").items())
		{
			if (!distribution.get("enabled").as_bool(true))
				continue;
			auto& value = tissue.distributions.emplace_back();
			value.cell_type = type.get("name").as_string();
			value.behavior = distribution.get("behavior").as_string();
			const std::string_view kind = distribution.get("type").as_string();
			if (kind == "Uniform") value.kind = Distribution_Kind::uniform;
			else if (kind == "LogUniform") value.kind = Distribution_Kind::log_uniform;
			else if (kind == "Normal") value.kind = Distribution_Kind::normal;
			else if (kind == "LogNormal") value.kind = Distribution_Kind::log_normal;
			else if (kind == "Log10Normal") value.kind = Distribution_Kind::log10_normal;
			else throw std::invalid_argument("Unknown initial parameter distribution " + std::string(kind));
			if (value.behavior.empty())
				throw std::invalid_argument("An initial parameter distribution requires a behavior");
			value.check_base = distribution.get("check_base").as_bool(true);
			value.min = distribution.get("min").as_double();
			value.max = distribution.get("max").as_double();
			value.mu = distribution.get("mu").as_double();
			value.sigma = distribution.get("sigma").as_double();
			if (const auto lower = distribution.get("lower_bound"))
				value.lower = lower.as_double();
			if (const auto upper = distribution.get("upper_bound"))
				value.upper = upper.as_double();
			if (value.kind != Distribution_Kind::uniform && value.kind != Distribution_Kind::log_uniform)
			{
				if (!(value.sigma > 0))
					throw std::invalid_argument("Normal distribution sigma must be positive for " + value.behavior);
				normal_sampling_interval(value);
			}
		}
	}
	return tissue;
}
}
