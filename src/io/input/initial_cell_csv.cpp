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

#include "io/input/initial_cell_csv.h"
#include "simulation/population/setup/initial_tissue.h"
#include "simulation/precision.h"

#include "simulation/cell/model/cell_definitions.h"
#include "simulation/cell/model/signal_behavior.h"
#include "io/input/numeric_list.h"
#include "simulation/numerics/vector_math.h"

#include "simulation/numerics/vector_math.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace PhysiCell
{

static void load_cells_csv_v1(std::istream& file, std::string line, const std::string& filename,
                              const Cell_Definitions& definitions, const Initial_Cell_Loader& loader)
{
    using BioFVM::operator<<;
    std::cout << "Loading cells from simple (v1) CSV file " << filename << " ... " << std::endl;
    do
	{
		std::vector<double> data;
		parse_numeric_list( line.c_str() , data );

		if( data.size() != 4 )
		{
			std::ostringstream message;
			message << "Error! Importing cells from a CSV file expects each row to be x,y,z,typeID.";
			throw std::invalid_argument(message.str());
		}

		std::vector<double> position = { data[0] , data[1] , data[2] };

		int my_type = (int) data[3];
		Cell_Definition* pCD = definitions.find_loaded(my_type);
		if( pCD != NULL )
		{

			loader.append(*pCD, {{data[0], data[1], data[2]}});
		}
		else
		{
			std::cout << "Warning! No cell definition found for index " << my_type << "!" << std::endl
			<< "\tIgnoring cell in " << filename << " at position " << position << std::endl;
		}

	} while (std::getline(file, line));
}

static bool measured_column(std::string_view label)
{
    return label == "plate_area_um2" || label == "plate_gap_um" || label == "plate_attached" ||
           label.starts_with("pool_fmol.") || label == "replication_fraction" || label == "dna_lesions" || label.starts_with("dna_lesions.") ||
           label == "chromosome_units" || label == "unattached_units" || label == "merotelic_units" ||
           label == "dna_nucleotide_fmol" || label == "dna_analog_fmol";
}

struct Cell_Column
{
    std::string label;
    std::optional<int> behavior;
};

static std::vector<Cell_Column> cell_columns(const std::string& header, const Signal_Behavior& signals)
{
    std::vector<Cell_Column> columns;
    std::istringstream stream(header);
    for (std::string label; std::getline(stream, label, ',');)
    {
        auto& column = columns.emplace_back(label, std::nullopt);
        if (columns.size() <= 4)
            continue;
        if (label == "volume")
            column.behavior = initial_volume;
        else if (label == "phase_index")
            column.behavior = initial_phase_index;
        else if (label == "phase_elapsed")
            column.behavior = initial_phase_elapsed;
        else if (measured_column(label))
            column.behavior = initial_chemistry;
        else if (const auto index = signals.find_behavior_index(label); index >= 0)
            column.behavior = index;
    }
    return columns;
}

static double parse_cell_csv_number(std::string_view value, std::string_view column)
{
    // Integer lattice coordinates are common. Preserve the sign of zero and
    // the original strtod conversion for other forms, including exponents.
    int integer;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, integer);
    if (parsed.ec == std::errc{} && parsed.ptr == end && column != "volume")
        return integer == 0 && value.front() == '-' ? -0.0 : static_cast<double>(integer);

    const std::string token(value);
    char* stop = nullptr;
    const auto number = std::strtod(token.c_str(), &stop);
    if (stop == token.c_str() || !std::isfinite(number) ||
        value.find_first_not_of(" \t\r", stop - token.c_str()) != std::string_view::npos)
        throw std::invalid_argument("Invalid initial cell CSV number '" + token + "' in column " + std::string(column));
    if (column == "volume" && (number <= 0 || number > BioFVM::largest_real || !std::isnormal(BioFVM::real(number))))
        throw std::invalid_argument("Cell CSV volume must be positive and representable");
    return number;
}

static void split_cell_row(std::string_view line, std::vector<std::string_view>& tokens)
{
    tokens.clear();
    while (!line.empty())
    {
        const auto comma = line.find(',');
        tokens.push_back(line.substr(0, comma));
        if (comma == std::string_view::npos)
            break;
        line.remove_prefix(comma + 1);
    }
}

static void process_csv_v2_line(std::string_view line, const std::vector<Cell_Column>& columns,
    const Cell_Definitions& definitions, const Initial_Cell_Loader& loader,
    std::vector<std::string_view>& tokens)
{
    split_cell_row(line, tokens);
    if (tokens.size() < 4 || tokens.size() > columns.size())
        throw std::invalid_argument("Invalid number of columns in initial cell CSV");
    std::array<double, 3> position{};
    for (std::size_t axis = 0; axis < position.size(); ++axis)
        position[axis] = parse_cell_csv_number(tokens[axis], columns[axis].label);

    const auto type = tokens[3];
    auto* definition = definitions.ordered.size() == 1 && type == definitions.ordered.front()->name
        ? definitions.ordered.front().get() : definitions.find_loaded(std::string(type));
    if (!definition)
    {
        std::cout << "Warning! CSV file requests creating cell type " << type << '\n'
                  << "\tat " << position[0] << "," << position[1] << "," << position[2]
                  << " but I don't recognize that type. Skipping cell!\n\n";
        return;
    }

    loader.append(*definition, position);
    if (tokens.size() == 4)
        return;
    const auto slot = loader.size() - 1;
    for (std::size_t column = 4; column < tokens.size(); ++column)
    {
        const auto value = tokens[column];
        const auto& [label, behavior] = columns[column];
        if (value.empty() || (behavior != initial_chemistry && (value.front() == 's' || value.front() == 'S')))
        {
            std::cout << "\tNote: Skipping " << label << " for this cell.\n";
            continue;
        }
        if (behavior)
            loader.set(slot, *behavior, parse_cell_csv_number(value, label), label);
        else
            std::cout << "\tWarning: I don't know how to process " << label << " so I skipped it.\n";
    }
}

static void reserve_cell_rows(std::istream& file, const std::string& filename,
                              const std::function<void(std::size_t)>& reserve)
{
	// Reserve both input arrays once. Count in bounded blocks so large CSVs
	// never need a second, file-sized staging allocation.
	constexpr std::size_t count_threshold = 1U << 20;
	if (std::filesystem::is_regular_file(filename) && std::filesystem::file_size(filename) >= count_threshold)
	{
		const auto first_row = file.tellg();
		std::array<char, 65536> block;
		std::size_t rows = 0;
		while (file.read(block.data(), block.size()) || file.gcount())
			rows += std::count(block.data(), block.data() + file.gcount(), '\n');
		if (file.bad())
			throw std::runtime_error("Cannot read initial cell CSV " + filename);
		file.clear();
		file.seekg(first_row);
		if (!file)
			throw std::runtime_error("Cannot rewind initial cell CSV " + filename);
		reserve(rows + 1);
	}
}

static void load_cells_csv_v2(std::istream& file, std::string line, const std::string& filename,
                             const Signal_Behavior& signals, const Cell_Definitions& definitions,
                             const Initial_Cell_Loader& loader)
{
    std::cout << "Loading cells from detailed (v2) CSV file " << filename << " ... " << std::endl;
	if (!line.empty() && line.back() == '\r')
		line.pop_back();

	// tokenize the labels

	const auto columns = cell_columns(line, signals);
	std::vector<std::string_view> tokens;
	tokens.reserve(columns.size());

	reserve_cell_rows(file, filename, loader.reserve);

	while (std::getline(file, line))
	{
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		if (!line.empty())
			process_csv_v2_line(line, columns, definitions, loader, tokens);
	}

	if (file.bad())
		throw std::runtime_error("Cannot read initial cell CSV " + filename);
	std::cout << "Done! " << std::endl << std::endl;

	return;
}

static std::ifstream open_cell_csv(const std::string& filename)
{
    std::ifstream file(filename);
    if (!file)
        throw std::invalid_argument("Error: " + filename + " not found during cell loading. Quitting.");
    return file;
}

void load_initial_cells_csv(const std::string& filename, const Signal_Behavior& signals,
                            const Cell_Definitions& definitions, const Initial_Cell_Loader& loader)
{
    auto file = open_cell_csv(filename);
    load_initial_cells_csv(file, filename, signals, definitions, loader);
}

void load_initial_cells_csv(std::istream& file, const std::string& filename, const Signal_Behavior& signals,
                            const Cell_Definitions& definitions, const Initial_Cell_Loader& loader)
{
    std::string header;
    if (!std::getline(file, header))
        return;
    if (header.starts_with('X') || header.starts_with('x'))
        load_cells_csv_v2(file, std::move(header), filename, signals, definitions, loader);
    else
        load_cells_csv_v1(file, std::move(header), filename, definitions, loader);
}

void load_scheduled_positions_csv(const std::string& filename,
    const std::function<void(std::string_view, const std::array<double, 3>&)>& append,
    const std::function<void(std::string_view, double)>& measure,
    const std::function<void(std::size_t)>& reserve)
{
    auto file = open_cell_csv(filename);
    std::string line;
    if (!std::getline(file, line))
        throw std::invalid_argument("Scheduled cell CSV requires the x,y,z,type header");
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
    const auto header = line;
    std::vector<std::string_view> labels, tokens;
    split_cell_row(header, labels);
    if (labels.size() < 4 || labels[0] != "x" || labels[1] != "y" || labels[2] != "z" || labels[3] != "type")
        throw std::invalid_argument("Scheduled cell CSV requires the x,y,z,type header");
    bool has_volume = false;
    for (std::size_t i = 4; i < labels.size(); ++i)
        if (labels[i] == "volume")
        {
            if (has_volume)
                throw std::invalid_argument("Scheduled cell CSV repeats the volume column");
            has_volume = true;
        }
        else if (!measured_column(labels[i]) && labels[i] != "phase_index" && labels[i] != "phase_elapsed")
            throw std::invalid_argument("Unsupported scheduled cell measurement " + std::string(labels[i]));
    tokens.reserve(labels.size());
    reserve_cell_rows(file, filename, reserve);
    while (std::getline(file, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;
        split_cell_row(line, tokens);
        if (tokens.size() < 4 || tokens.size() > labels.size())
            throw std::invalid_argument("Scheduled cell CSV requires x,y,z,type rows");
        const std::array position{
            parse_cell_csv_number(tokens[0], "x"), parse_cell_csv_number(tokens[1], "y"),
            parse_cell_csv_number(tokens[2], "z")};
        append(tokens[3], position);
        for (std::size_t i = 4; i < tokens.size(); ++i)
            if (!tokens[i].empty())
                measure(labels[i], parse_cell_csv_number(tokens[i], labels[i]));
    }
    if (file.bad())
        throw std::runtime_error("Cannot read initial cell CSV " + filename);
}

} // namespace PhysiCell
