/*
#############################################################################
# If you use BioFVM in your project, please cite BioFVM and the version     #
# number, such as below:                                                    #
#                                                                           #
# We solved the diffusion equations using BioFVM (Version 1.1.7) [1]        #
#                                                                           #
# [1] A. Ghaffarizadeh, S.H. Friedman, and P. Macklin, BioFVM: an efficient #
#    parallelized diffusive transport solver for 3-D biological simulations,#
#    Bioinformatics 32(8): 1256-8, 2016. DOI: 10.1093/bioinformatics/btv730 #
#                                                                           #
#############################################################################
#                                                                           #
# BSD 3-Clause License (see https://opensource.org/licenses/BSD-3-Clause)   #
#                                                                           #
# Copyright (c) 2015-2025, Paul Macklin and the BioFVM Project              #
# All rights reserved.                                                      #
#                                                                           #
# Redistribution and use in source and binary forms, with or without        #
# modification, are permitted provided that the following conditions are    #
# met:                                                                      #
#                                                                           #
# 1. Redistributions of source code must retain the above copyright notice, #
# this list of conditions and the following disclaimer.                     #
#                                                                           #
# 2. Redistributions in binary form must reproduce the above copyright      #
# notice, this list of conditions and the following disclaimer in the       #
# documentation and/or other materials provided with the distribution.      #
#                                                                           #
# 3. Neither the name of the copyright holder nor the names of its          #
# contributors may be used to endorse or promote products derived from this #
# software without specific prior written permission.                       #
#                                                                           #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS       #
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED #
# TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A           #
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER #
# OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,  #
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,       #
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR        #
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF    #
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING      #
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS        #
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.              #
#                                                                           #
#############################################################################
*/

#include "microenvironment.h"
#include "matlab.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace BioFVM
{

int Microenvironment::find_density_index(const std::string& name) const
{
    const auto found = std::find(density_names.begin(), density_names.end(), name);
    return found == density_names.end() ? -1 : static_cast<int>(found - density_names.begin());
}

void Microenvironment::set_density(int index, std::string name, std::string units)
{
    density_names.at(index) = std::move(name);
    density_units.at(index) = std::move(units);
}

void Microenvironment::add_density(std::string name, std::string units)
{
    if (find_density_index(name) != -1)
        throw std::invalid_argument("ERROR: density named " + name + " already exists");
    density_names.push_back(std::move(name));
    density_units.push_back(std::move(units));
    diffusion_coefficients.push_back(0.0);
    decay_rates.push_back(0.0);
}

void Microenvironment::set_uniform_initial_density(const std::vector<double>& values)
{
    if (values.size() != number_of_densities())
        throw std::invalid_argument("Initial field needs one value per substrate");
    for (const auto value : values)
        if (!std::isfinite(value) || std::abs(value) > largest_real)
            throw std::invalid_argument("Initial concentration is outside the selected precision");
    uniform_initial_density.assign(values.begin(), values.end());
    initial_field.clear();
}

void Microenvironment::set_initial_density(unsigned int voxel, unsigned int substrate, double value)
{
    if (!std::isfinite(value) || std::abs(value) > largest_real)
        throw std::invalid_argument("Initial field requires finite concentrations in the selected precision");
    const auto voxels = number_of_voxels();
    if (voxel >= voxels || substrate >= number_of_densities())
        throw std::out_of_range("Initial field voxel or substrate is out of range");
    if (initial_field.empty())
    {
        initial_field.resize(static_cast<std::size_t>(voxels) * number_of_densities());
        for (std::size_t s = 0; s < uniform_initial_density.size(); ++s)
            std::fill_n(initial_field.data() + s * voxels, voxels, uniform_initial_density[s]);
    }
    initial_field[static_cast<std::size_t>(substrate) * voxels + voxel] = value;
}

namespace
{

static unsigned int record_initial_field_voxel(Microenvironment& microenvironment, std::vector<bool>& seen, double x, double y, double z)
{
	if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
		throw std::invalid_argument("Initial field requires finite voxel coordinates");
	if (!microenvironment.mesh.is_position_valid(x, y, z))
		throw std::invalid_argument("Initial field voxel lies outside the configured domain");
	const auto voxel = microenvironment.mesh.nearest_voxel_index(x, y, z);
	if (seen[voxel])
		throw std::invalid_argument("Initial field repeats the same voxel at (" +
		    std::to_string(x) + ", " + std::to_string(y) + ", " + std::to_string(z) + ")");
	seen[voxel] = true;
	return voxel;
}

static void read_initial_csv_row(const std::string& line, std::vector<double>& data)
{
	data.clear();
	const char* cursor = line.c_str();
	for (;;)
	{
		char* after = nullptr;
		const auto value = std::strtod(cursor, &after);
		if (after == cursor)
			throw std::invalid_argument("Expected a number in initial CSV field");
		data.push_back(value);
		while (std::isspace(static_cast<unsigned char>(*after)))
			++after;
		if (*after == '\0')
			return;
		if (*after != ',')
			throw std::invalid_argument("Expected a comma in initial CSV field");
		cursor = after + 1;
	}
}

static void load_initial_conditions_from_matlab(Microenvironment& microenvironment, const std::string& filename)
{
	// One row per voxel, with x, y, z followed by the concentrations in substrate order.
	const auto data = read_matlab(filename);
	const auto voxels = microenvironment.number_of_voxels();
	const auto substrates = microenvironment.number_of_densities();
	if (data.size() != voxels)
		throw std::invalid_argument("Wrong number of voxels in initial MATLAB field " + filename);
	if (!data.empty() && data.front().size() != 3 + substrates)
		throw std::invalid_argument("Wrong number of substrate columns in initial MATLAB field " + filename);

	std::vector<bool> seen(voxels);
	for (const auto& row : data)
	{
		const auto voxel = record_initial_field_voxel(microenvironment, seen, row[0], row[1], row[2]);
		for (unsigned int s = 0; s < substrates; ++s)
			microenvironment.set_initial_density(voxel, s, row[3 + s]);
	}
}

static void load_initial_conditions_from_csv(Microenvironment& microenvironment, const std::string& filename)
{
	std::ifstream file(filename);
	std::string line;
	if (!std::getline(file, line))
		throw std::invalid_argument("Cannot read initial CSV field " + filename);

	std::vector<unsigned int> substrate_indices;
	std::vector<double> data;
	if (!line.empty() && (line.front() == 'X' || line.front() == 'x'))
	{
		std::stringstream header(line);
		std::string column;
		for (const auto axis : {'x', 'y', 'z'})
			if (!std::getline(header, column, ',') || column.size() != 1 ||
			    (column[0] != axis && column[0] != axis - ('a' - 'A')))
				throw std::invalid_argument("Expected x,y,z columns in initial CSV field " + filename);
		while (std::getline(header, column, ','))
		{
			if (!column.empty() && column.back() == '\r')
				column.pop_back();
			const auto substrate = microenvironment.find_density_index(column);
			if (substrate < 0)
				throw std::invalid_argument("Unknown substrate " + column + " in initial CSV field " + filename);
			substrate_indices.push_back(static_cast<unsigned int>(substrate));
		}
	}
	else
	{
		read_initial_csv_row(line, data);
		if (data.size() < 3 || data.size() > 3 + microenvironment.number_of_densities())
			throw std::invalid_argument("Wrong number of substrate columns in initial CSV field " + filename);
		substrate_indices.resize(data.size() - 3);
		std::iota(substrate_indices.begin(), substrate_indices.end(), 0u);
		file.seekg(0);
	}

	const auto voxels = microenvironment.number_of_voxels();
	std::vector<bool> seen(voxels);
	unsigned int rows = 0;
	while (std::getline(file, line))
	{
		read_initial_csv_row(line, data);
		if (data.size() != 3 + substrate_indices.size())
			throw std::invalid_argument("Wrong number of substrate columns in initial CSV field " + filename);
		const auto voxel = record_initial_field_voxel(microenvironment, seen, data[0], data[1], data[2]);
		for (std::size_t s = 0; s < substrate_indices.size(); ++s)
			microenvironment.set_initial_density(voxel, substrate_indices[s], data[3 + s]);
		++rows;
	}
	if (rows != voxels)
		throw std::invalid_argument("Wrong number of voxels in initial CSV field " + filename);
}


}

std::vector<real> Microenvironment::take_initial_concentrations()
{
    // The initial snapshot can take ownership of the exact upload source.
    if (initial_field.empty())
        return std::move(uniform_initial_density);
    std::vector<real>{}.swap(uniform_initial_density);
    return std::move(initial_field);
}

void initialize_microenvironment(Microenvironment& field)
{
    auto& options = field.options;
    field.name = options.name;
    field.spatial_units = options.spatial_units;
    field.time_units = options.time_units;
    field.mesh.units = options.spatial_units;
    if (options.simulate_2D)
        options.Z_range = {-options.dz / 2.0, options.dz / 2.0};
    field.mesh.resize(options.X_range[0], options.X_range[1], options.Y_range[0], options.Y_range[1],
                      options.Z_range[0], options.Z_range[1], options.dx, options.dy, options.dz);

    field.set_uniform_initial_density(options.initial_condition_vector);
    if (options.initial_field_file)
    {
        if (options.initial_field_file->format == Initial_Field_Format::matlab)
            load_initial_conditions_from_matlab(field, options.initial_field_file->path);
        else
            load_initial_conditions_from_csv(field, options.initial_field_file->path);
    }

    if (options.track_internalized_substrates_in_each_agent)
        throw std::invalid_argument("Resident CUDA cells require a field without intracellular tracking");
    field.display_information(std::cout);
}

void Microenvironment::display_information(std::ostream& out)
{
    out << "\nMicroenvironment summary: " << name << '\n';
    mesh.display_information(out);
    out << "Densities: (" << number_of_densities() << " total)\n";
    for (std::size_t i = 0; i < density_names.size(); ++i)
    {
        out << "   " << density_names[i] << ":\n"
            << "     units: " << density_units[i] << '\n'
            << "     diffusion coefficient: " << diffusion_coefficients[i]
            << ' ' << spatial_units << "^2 / " << time_units << '\n'
            << "     decay rate: " << decay_rates[i] << ' ' << time_units << "^-1\n"
            << "     diffusion length scale: " << std::sqrt(diffusion_coefficients[i] / (1e-12 + decay_rates[i]))
            << ' ' << spatial_units << '\n'
            << "     initial condition: " << options.initial_condition_vector[i] << ' ' << density_units[i] << '\n';
    }
}

} // namespace BioFVM
