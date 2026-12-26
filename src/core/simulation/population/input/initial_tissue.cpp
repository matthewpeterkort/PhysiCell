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

#include "io/input/config_resolution.h"
#include "io/input/model_fields.h"
#include "physicell_api/model_generated.h"
#include "initial_tissue.h"
#include "physicell_api/plate_labels_generated.h"

#include "simulation/model/initial_tissue.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>

namespace PhysiCell
{
namespace
{
static_assert(plate::coordinate_count == std::tuple_size_v<decltype(Initial_Cell_Record::position)>);

bool valid_cell_name(std::string_view name)
{
    return name.find_first_not_of(" \t") != std::string_view::npos &&
           name.find_first_of(",\r\n") == std::string_view::npos;
}

} // namespace

std::vector<Initial_Cell_Record> read_named_cells(const Model_List<physicell_api::PlateCellT>& entries, const physicell_api::PlateDefaultsT* defaults, std::string_view path)
{
    const auto default_type = defaults ? defaults->cell_type : std::string{};
    if (defaults && defaults->has_cell_type() && !valid_cell_name(default_type))
        throw std::invalid_argument(std::string(path) + ".defaults accepts only a valid cell_type");
    std::vector<Initial_Cell_Record> records;
    records.reserve(entries.size());
    for (const auto& row : entries)
    {
        const auto row_path = std::string(path) + ".cells[" + std::to_string(records.size() + 1) + "]";
        try
        {
            auto& cell = records.emplace_back();
            for (const auto& field : plate::scalars)
                if (const auto value = (*row).*field.member)
                    cell.overrides.emplace_back(field.native_label, *value);
            for (const auto& group : plate::groups)
            {
                for (const auto& entry : (*row).*group.member)
                {
                    const auto& name = entry->key;
                    if (!valid_cell_name(name))
                        throw std::invalid_argument("Invalid name in " + std::string(group.name));
                    cell.overrides.emplace_back(std::string(group.native_label) + name, required(entry->value, "value"));
                }
            }
            for (const auto& entry : row->behaviors)
                cell.overrides.emplace_back(native_selector(required(entry->behavior, "behavior")),
                                            required(entry->value, "value"));
            cell.cell_type = row->has_cell_type() ? row->cell_type : default_type;
            if (!valid_cell_name(cell.cell_type))
                throw std::invalid_argument("Named cell requires cell_type");
            const auto& coordinates = row->position_um;
            if (coordinates.size() != plate::coordinate_count)
                throw std::invalid_argument(std::string(plate::position) + " requires exactly " +
                                            std::to_string(plate::coordinate_count) + " coordinates");
            for (std::size_t i = 0; i < coordinates.size(); ++i)
                cell.position[i] = coordinates[i];
        }
        catch (const std::invalid_argument& error)
        {
            throw std::invalid_argument(row_path + " (1-based): " + error.what());
        }
    }
    return records;
}

Initial_Tissue configure_initial_tissue(const physicell_api::ModelT& root, std::size_t cells_per_type)
{
	Initial_Tissue tissue;
	tissue.cells_per_type = cells_per_type;
    const auto& positions = or_empty(root.initial);
    const auto sources = bool(positions.lattice) + positions.has_cells() +
                         positions.has_filename() + positions.has_csv_data();
    if (sources > 1)
        throw std::invalid_argument("initial requires at most one of cells, lattice, filename, or csv_data");
    if (positions.defaults && !positions.has_cells())
        throw std::invalid_argument("initial.defaults requires named cells");
    if (positions.enabled.value_or(sources != 0))
    {
        if (positions.lattice)
            tissue.named_cells = expand_lattice(*positions.lattice, !or_empty(root.domain).has_z());
        else if (positions.has_cells())
            tissue.named_cells = read_named_cells(positions.cells, positions.defaults.get(), "initial");
        else if (positions.has_csv_data())
        {
            if (positions.csv_data.find_first_not_of(" \r\n\t") == std::string::npos)
                throw std::invalid_argument("initial.csv_data requires nonempty positions CSV");
            tissue.positions_csv = positions.csv_data;
        }
        else if (!positions.filename.empty())
            tissue.positions = positions.filename;
        else
            throw std::invalid_argument("Enabled initial positions require a nonempty source");
    }
	for (const auto& type : root.cells)
	{
		const auto& traits = or_empty(type->traits);
        const auto* profile = cell_profile(root, *type);
        const auto& distributions = traits.has_distributions() || !profile
            ? traits.distributions : profile->distributions;
        for (const auto& distribution : distributions)
		{
			if (!distribution->enabled.value_or(true))
				continue;
			auto& value = tissue.distributions.emplace_back();
			value.cell_type = type->name;
			value.behavior = native_selector(required(distribution->behavior, "distribution.behavior"));
			const std::string_view kind = distribution->type;
			if (kind == "uniform") value.kind = Distribution_Kind::uniform;
			else if (kind == "log_uniform") value.kind = Distribution_Kind::log_uniform;
			else if (kind == "normal") value.kind = Distribution_Kind::normal;
			else if (kind == "log_normal") value.kind = Distribution_Kind::log_normal;
			else if (kind == "log10_normal") value.kind = Distribution_Kind::log10_normal;
			else throw std::invalid_argument("Unknown initial parameter distribution " + std::string(kind));
			if (value.behavior.empty())
				throw std::invalid_argument("An initial parameter distribution requires a behavior");
			value.check_base = distribution->check_base.value_or(true);
			value.min = distribution->min.value_or(0);
			value.max = distribution->max.value_or(0);
			value.mu = distribution->mu.value_or(0);
			value.sigma = distribution->sigma.value_or(0);
			if (const auto lower = distribution->lower_bound)
				value.lower = *lower;
			if (const auto upper = distribution->upper_bound)
				value.upper = *upper;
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
