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
#include "physicell_api/plate.pb.h"

#include "io/input/yaml_config.h"
#include "simulation/population/setup/initial_tissue.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <stdexcept>

namespace PhysiCell
{
namespace
{
namespace config = physicell::config::v1;

bool reserved_label(std::string_view name)
{
    const auto* cell = config::PlateCell::descriptor();
    for (int i = 0; i < cell->field_count(); ++i)
    {
        const auto* field = cell->field(i);
        const auto& kind = field->options().GetExtension(config::plate_kind);
        const auto& label = field->options().GetExtension(config::native_label);
        if (kind == "scalar" && (name == field->name() || name == label)) return true;
        if (kind == "group" && !label.empty() && name.starts_with(label)) return true;
    }
    return false;
}

bool valid_cell_name(std::string_view name)
{
    return name.find_first_not_of(" \t") != std::string_view::npos &&
           name.find_first_of(",\r\n") == std::string_view::npos;
}

} // namespace

std::vector<Initial_Cell_Record> read_named_cells(Config_Node positions, std::string_view path)
{
    const auto defaults = positions.get("defaults");
    for (const auto& [key, value] : defaults.members())
        if (key != "cell_type" || !valid_cell_name(value.as_string()))
            throw std::invalid_argument(std::string(path) + ".defaults accepts only a valid cell_type");
    const auto* default_type = defaults.get("cell_type").as_string();
    std::vector<Initial_Cell_Record> records;
    const auto entries = positions.require("cells").items();
    records.reserve(entries.size());
    for (const auto& row : entries)
    {
        const auto row_path = std::string(path) + ".cells[" + std::to_string(records.size() + 1) + "]";
        const auto number = [](Config_Node node, std::string_view field) {
            try
            {
                const std::string_view token = node.as_string();
                if (token.find_first_not_of("0123456789+-.eE") != std::string_view::npos)
                    throw std::invalid_argument("expected a finite decimal number");
                return node.as_double();
            }
            catch (const std::invalid_argument& error)
            {
                throw std::invalid_argument(std::string(field) + ": " + error.what());
            }
        };
        try
        {
            auto& cell = records.emplace_back();
            for (const auto& [key, value] : row.members())
            {
                if (key == "cell_type" || key == "position_um")
                    continue;
                const auto* field = config::PlateCell::descriptor()->FindFieldByName(key);
                if (!field || !field->options().HasExtension(config::native_label))
                    throw std::invalid_argument("Unknown cell field " + key);
                const auto& label = field->options().GetExtension(config::native_label);
                if (!field->is_map())
                {
                    cell.overrides.emplace_back(label, number(value, key));
                    continue;
                }
                for (const auto& [name, amount] : value.members())
                {
                    if (!valid_cell_name(name))
                        throw std::invalid_argument("Invalid name in " + key);
                    if (label.empty() && reserved_label(name))
                        throw std::invalid_argument("Use the dedicated cell field for " + name);
                    cell.overrides.emplace_back(label + name, number(amount, key + "." + name));
                }
            }
            cell.cell_type = row.get("cell_type").as_string(default_type);
            if (!valid_cell_name(cell.cell_type))
                throw std::invalid_argument("Named cell requires cell_type");
            const auto coordinates = row.require("position_um").items();
            if (coordinates.size() != cell.position.size())
                throw std::invalid_argument(std::string("position_um") + " requires exactly " +
                                            std::to_string(cell.position.size()) + " coordinates");
            for (std::size_t i = 0; i < coordinates.size(); ++i)
                cell.position[i] = number(coordinates[i], "position_um");
        }
        catch (const std::invalid_argument& error)
        {
            throw std::invalid_argument(row_path + " (1-based): " + error.what());
        }
    }
    return records;
}

Initial_Tissue configure_initial_tissue(Config_Node root, std::size_t cells_per_type)
{
	Initial_Tissue tissue;
	tissue.cells_per_type = cells_per_type;
	const auto positions = root.get("initial_conditions").get("cell_positions");
	if (positions.get("enabled").as_bool())
	{
		if (positions.get("cells"))
		{
			constexpr std::array<std::string_view, 3> fields{"enabled", "defaults", "cells"};
			for (const auto& [key, value] : positions.members())
				if (std::find(fields.begin(), fields.end(), key) == fields.end())
					throw std::invalid_argument("Unexpected field " + key + " in named cell_positions");
			tissue.named_cells = read_named_cells(positions, "initial_conditions.cell_positions");
		}
		else
		{
			if (positions.get("defaults") || positions.get("plate"))
				throw std::invalid_argument("Native cell positions require cells alongside plate defaults");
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
