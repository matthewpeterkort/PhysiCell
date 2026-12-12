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

#include "snapshot_cells.h"
#include "microenvironment/matlab.h"
#include "cell_model/model.h"

#include <cerrno>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sys/stat.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace PhysiCell
{
namespace
{
enum class Snapshot_Graph { neighbors, attached, springs };

static void write_resident_graph(const std::string& path, const resident_snapshot& snapshot,
                                 Snapshot_Graph graph)
{
	std::unordered_map<unsigned int, unsigned int> contacts;
	if (graph == Snapshot_Graph::neighbors && !snapshot.contact_ids.empty())
	{
		for (const auto& cell : snapshot.cells)
			contacts.emplace(cell.id, gpu_no_contact);
		for (unsigned int i = 0; i < snapshot.contact_ids.size(); ++i)
		{
			const auto cell = contacts.find(snapshot.contact_ids[i]);
			if (cell != contacts.end())
				cell->second = i;
		}
	}
	std::ofstream file(path);
	for (std::size_t slot = 0; slot < snapshot.cells.size(); ++slot)
	{
		const auto id = snapshot.cells[slot].id;
		if (slot)
			file << '\n';
		file << id << ": ";
		if (graph == Snapshot_Graph::neighbors && !contacts.empty())
		{
			const auto i = contacts.at(id);
			if (i == gpu_no_contact)
				continue;
			bool first = true;
			for (auto edge = snapshot.contact_offsets[i]; edge < snapshot.contact_offsets[i + 1]; ++edge)
			{
				const auto neighbor = snapshot.contact_ids[snapshot.contacts[edge]];
				if (contacts.find(neighbor) != contacts.end())
				{
					if (!first)
						file << ',';
					file << neighbor;
					first = false;
				}
			}
		}
		if (graph == Snapshot_Graph::springs && !snapshot.spring_offsets.empty())
		{
			const auto first = snapshot.spring_offsets[slot];
			for (auto edge = first; edge < snapshot.spring_offsets[slot + 1]; ++edge)
			{
				if (edge != first)
					file << ',';
				file << snapshot.cells[snapshot.springs[edge]].id;
			}
		}
	}
	file.close();
	if (!file)
		throw std::runtime_error("Cannot write graph snapshot " + path);
}

struct Snapshot_Label
{
    std::string name, units;
    int index, size;
};

static void write_json_string(std::ostream& output, std::string_view value)
{
    static constexpr std::string_view hex = "0123456789abcdef";
    output.put('"');
    for (const unsigned char character : value)
    {
        if (character == '"' || character == '\\')
            output << '\\' << character;
        else if (character < 0x20)
            output << "\\u00" << hex[character >> 4] << hex[character & 0xf];
        else
            output.put(static_cast<char>(character));
    }
    output.put('"');
}

static void write_json_numbers(std::ostream& output, const std::vector<double>& numbers)
{
    output << '[';
    for (std::size_t i = 0; i < numbers.size(); ++i)
    {
        if (i)
            output << ',';
        output << numbers[i];
    }
    output << ']';
}

} // namespace

static bool create_directory(const std::string& path);

static bool create_directories(const std::string &path)
{
    size_t pos = 0;
    std::string currentPath;

	// Check for Unix-like absolute path or Windows absolute path with drive letter
	if (path[0] == '\\' || path[0] == '/')
	{
		pos = 1; // Unix-like or Windows absolute path starting with backslash or forward slash
	}
	else if (path.length() > 2 && isalpha(path[0]) && path[1] == ':' && (path[2] == '\\' || path[2] == '/'))
	{
		pos = 3; // Windows absolute path with drive letter
	}

	while ((pos = path.find_first_of("/\\", pos)) != std::string::npos) {
        currentPath = path.substr(0, pos++);
        if (!create_directory(currentPath)) {
            return false;
        }
    }
    return create_directory(path);
}

static bool create_directory(const std::string &path)
{
#if defined(_WIN32)
	bool success = mkdir(path.c_str()) == 0;
#else
	bool success = mkdir(path.c_str(), 0755) == 0;
#endif
	return success || errno == EEXIST;
}

void create_output_directory(const std::string& path)
{
	if (!create_directories(path))
		throw std::runtime_error("Could not create output directory " + path);
}

void write_run_summary(const std::string& path, const Run_Summary& summary)
{
    std::ofstream output(path);
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10) << std::boolalpha;
    output << "{\n  \"schema_version\": 1,\n  \"simulation_time\": " << summary.simulation_time
           << ",\n  \"time_units\": ";
    write_json_string(output, summary.time_units);
    output << ",\n  \"cell_count\": " << summary.cell_count
           << ",\n  \"simulation_wall_seconds\": " << summary.simulation_wall_seconds
           << ",\n  \"snapshots\": " << summary.snapshots << "\n}\n";
    output.close();
    if (!output)
        throw std::runtime_error("Cannot write run summary " + path);
}

void save_snapshot(const std::string& base, const std::string& mesh_path, Microenvironment& field,
    const Cell_Definitions& definitions, double time, const resident_snapshot& snapshot,
    const std::vector<resident_type>& types, const Initial_Snapshot_Phenotype& initial_phenotype)
{
    const int m = field.number_of_densities();
    const int n = definitions.ordered.size();
    const auto& schema =
        *definitions.ordered[snapshot.cells.empty() ? 0 : snapshot.cells.front().type];
    const int nd = schema.phenotype.death.rates.size();
    int width = 0;
    std::vector<Snapshot_Label> labels;
    const auto add = [&](std::string name, std::string units, int size) {
        labels.push_back({std::move(name), std::move(units), width, size});
        width += size;
    };
    add("ID", "none", 1);
    add("position", "microns", 3);
    add("total_volume", "cubic microns", 1);
    add("cell_type", "none", 1);
    add("cycle_model", "none", 1);
    add("current_phase", "none", 1);
    add("elapsed_time_in_phase", "min", 1);
    add("nuclear_volume", "cubic microns", 1);
    add("cytoplasmic_volume", "cubic microns", 1);
    add("fluid_fraction", "none", 1);
    add("calcified_fraction", "none", 1);
    add("orientation", "none", 3);
    add("polarity", "none", 1);
    add("velocity", "micron/min", 3);
    add("pressure", "none", 1);
    add("number_of_nuclei", "none", 1);
    add("total_attack_time", "min", 1);
    add("contact_with_basement_membrane", "none", 1);
    add("current_cycle_phase_exit_rate", "1/min", 1);
    add("elapsed_time_in_phase", "min", 1);
    add("dead", "none", 1);
    add("current_death_model", "none", 1);
    add("death_rates", "1/min", nd);
    add("cytoplasmic_biomass_change_rate", "1/min", 1);
    add("nuclear_biomass_change_rate", "1/min", 1);
    add("fluid_change_rate", "1/min", 1);
    add("calcification_rate", "1/min", 1);
    add("target_solid_cytoplasmic", "cubic microns", 1);
    add("target_solid_nuclear", "cubic microns", 1);
    add("target_fluid_fraction", "none", 1);
    add("radius", "microns", 1);
    add("nuclear_radius", "microns", 1);
    add("surface_area", "square microns", 1);
    add("cell_cell_adhesion_strength", "micron/min", 1);
    add("cell_BM_adhesion_strength", "micron/min", 1);
    add("cell_cell_repulsion_strength", "micron/min", 1);
    add("cell_BM_repulsion_strength", "micron/min", 1);
    add("cell_adhesion_affinities", "none", n);
    add("relative_maximum_adhesion_distance", "none", 1);
    add("maximum_number_of_attachments", "none", 1);
    add("attachment_elastic_constant", "1/min", 1);
    add("attachment_rate", "1/min", 1);
    add("detachment_rate", "1/min", 1);
    add("is_motile", "none", 1);
    add("persistence_time", "min", 1);
    add("migration_speed", "micron/min", 1);
    add("migration_bias_direction", "none", 3);
    add("migration_bias", "none", 1);
    add("motility_vector", "micron/min", 3);
    add("chemotaxis_index", "none", 1);
    add("chemotaxis_direction", "none", 1);
    add("chemotactic_sensitivities", "none", m);
    add("secretion_rates", "1/min", m);
    add("uptake_rates", "1/min", m);
    add("saturation_densities", "stuff/cubic micron", m);
    add("net_export_rates", "stuff/min", m);
    add("internalized_total_substrates", "stuff", m);
    add("fraction_released_at_death", "none", m);
    add("fraction_transferred_when_ingested", "none", m);
    add("apoptotic_phagocytosis_rate", "1/min", 1);
    add("necrotic_phagocytosis_rate", "1/min", 1);
    add("other_dead_phagocytosis_rate", "1/min", 1);
    add("live_phagocytosis_rates", "1/min", n);
    add("attack_rates", "1/min", n);
    add("immunogenicities", "none", n);
    add("attack_target", "none", 1);
    add("attack_damage_rate", "1/min", 1);
    add("attack_duration", "min", 1);
    add("attack_total_damage_delivered", "none", 1);
    add("fusion_rates", "1/min", n);
    add("transformation_rates", "1/min", n);
    add("asymmetric_division_probabilities", "none", n);
    add("damage", "none", 1);
    add("damage_rate", "1/min", 1);
    add("damage_repair_rate", "1/min", 1);
    const auto& custom = schema.custom_data;
    for (int i = 0; i < custom.scalar_count(); ++i)
    {
        const auto& entry = custom.scalar_metadata(i);
        add(entry.name, entry.units, 1);
    }
    for (int i = 0; i < custom.vector_count(); ++i)
    {
        const auto& entry = custom.vector_metadata(i);
        add(entry.name, entry.units, custom.vector_value(i).size());
    }

    const auto cell_path = base + "_cells.mat";
    const auto field_path = base + "_microenvironment0.mat";
    const auto neighbors = base + "_cell_neighbor_graph.txt";
    const auto attached = base + "_attached_cells_graph.txt";
    const auto springs = base + "_spring_attached_cells_graph.txt";

    if (mesh_path == base + "_mesh0.mat")
        field.mesh.write_to_matlab(mesh_path);
    field.write_to_matlab(field_path);
    {
        std::unique_ptr<FILE, decltype(&std::fclose)> file(
            write_matlab_header(width, snapshot.cells.size(), cell_path, "cells"), std::fclose);
        if (!file)
            throw std::runtime_error("Cannot open cell snapshot " + cell_path);
        for (std::size_t slot = 0; slot < snapshot.cells.size(); ++slot)
            write_cell_snapshot_column(file.get(), m, n, nd, slot, snapshot, types, definitions, initial_phenotype);
        if (std::fflush(file.get()) != 0 || std::ferror(file.get()))
            throw std::runtime_error("Cannot write cell snapshot " + cell_path);
    }
    write_resident_graph(neighbors, snapshot, Snapshot_Graph::neighbors);
    write_resident_graph(attached, snapshot, Snapshot_Graph::attached);
    write_resident_graph(springs, snapshot, Snapshot_Graph::springs);

    const auto manifest_path = base + ".json";
    std::ofstream output(manifest_path);
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10) << std::boolalpha;
    const auto string = [&](std::string_view value) { write_json_string(output, value); };
    const auto filename = [&](const std::string& path) {
        const auto directory = std::filesystem::absolute(manifest_path).parent_path().lexically_normal();
        string(std::filesystem::absolute(path)
                   .lexically_normal()
                   .lexically_relative(directory)
                   .generic_string());
    };
    output << "{\n  \"schema_version\": 1,\n  \"simulation_time\": " << time << ",\n  \"time_units\": ";
    string(field.time_units);
    output << ",\n  \"program\": {\"name\": \"PhysiCell\", \"version\": ";
    string(PhysiCell_Version);
    output << ", \"citation_doi\": \"10.1371/journal.pcbi.1005991\"},";
    output << "\n  \"mesh\": {\"file\": ";
    filename(mesh_path);
    output << ", \"units\": ";
    string(field.mesh.units);
    output << ", \"uniform\": " << field.mesh.uniform_mesh << ", \"regular\": " << field.mesh.regular_mesh
           << ", \"bounding_box\": ";
    write_json_numbers(output, field.mesh.bounding_box);
    output << ", \"x_coordinates\": ";
    write_json_numbers(output, field.mesh.x_coordinates);
    output << ", \"y_coordinates\": ";
    write_json_numbers(output, field.mesh.y_coordinates);
    output << ", \"z_coordinates\": ";
    write_json_numbers(output, field.mesh.z_coordinates);
    output << "},\n  \"fields\": {\"file\": ";
    filename(field_path);
    output << ", \"domain\": ";
    string(field.name);
    output << ", \"substrates\": [";
    for (int i = 0; i < m; ++i)
    {
        output << (i ? ",\n    " : "\n    ") << "{\"name\": ";
        string(field.density_names[i]);
        output << ", \"units\": ";
        string(field.density_units[i]);
        output << ", \"index\": " << i + 4 << ", \"diffusion_coefficient\": "
               << field.diffusion_coefficients[i] << ", \"decay_rate\": " << field.decay_rates[i] << '}';
    }
    output << "\n  ]},\n  \"cells\": {\"file\": ";
    filename(cell_path);
    output << ", \"count\": " << snapshot.cells.size() << ", \"width\": " << width << ", \"types\": [";
    for (int i = 0; i < n; ++i)
    {
        const auto& type = *definitions.ordered[i];
        output << (i ? ", " : "") << "{\"index\": " << i << ", \"id\": " << type.type << ", \"name\": ";
        string(type.name);
        output << '}';
    }
    output << "], \"columns\": [";
    for (std::size_t i = 0; i < labels.size(); ++i)
    {
        const auto& label = labels[i];
        output << (i ? ",\n    " : "\n    ") << "{\"name\": ";
        string(label.name);
        output << ", \"units\": ";
        string(label.units);
        output << ", \"index\": " << label.index << ", \"size\": " << label.size << '}';
    }
    output << "\n  ]},\n  \"graphs\": {\"neighbors\": ";
    filename(neighbors);
    output << ", \"attached\": ";
    filename(attached);
    output << ", \"springs\": ";
    filename(springs);
    output << "}\n}\n";
    output.close();
    if (!output)
        throw std::runtime_error("Cannot write snapshot manifest " + manifest_path);
}

} // namespace PhysiCell
