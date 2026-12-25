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

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace BioFVM { class Microenvironment; }


namespace PhysiCell
{
class Cell_Definition;
class Cell_Definitions;
class Host_Random;
struct Initial_Cell_Loader
{
	std::function<void(Cell_Definition&, const std::array<double, 3>&)> append;
	std::function<std::size_t()> size;
	std::function<int(std::size_t)> type;
	std::function<void(std::size_t, int, double, std::string_view)> set;
	std::function<void(std::size_t)> reserve;
	std::function<void(const Cell_Definition&, int, std::string_view)> validate;
};

constexpr int initial_volume = -1;
constexpr int initial_phase_index = -2;
constexpr int initial_phase_elapsed = -3;
constexpr int initial_chemistry = -4;
constexpr int initial_motility_angle = -5;
enum class Distribution_Kind { uniform, log_uniform, normal, log_normal, log10_normal };

struct Initial_Distribution
{
	std::string cell_type, behavior;
	Distribution_Kind kind{};
	bool check_base = true;
	double min{}, max{}, mu{}, sigma{};
	std::optional<double> lower, upper;
};

class Signal_Behavior;

struct Initial_Cell_Record
{
	std::string cell_type;
	std::array<double, 3> position{};
	std::vector<std::pair<std::string, double>> overrides;
};

bool is_initial_measurement(std::string_view label);
std::optional<int> initial_cell_behavior(std::string_view label, const Signal_Behavior& signals);

struct Initial_Tissue
{
	std::size_t cells_per_type{};
	std::optional<std::string> positions;
	std::optional<std::string> positions_csv;
	std::optional<std::vector<Initial_Cell_Record>> named_cells;
	std::vector<Initial_Distribution> distributions;

	bool has_positions() const { return positions.has_value() || positions_csv.has_value() || named_cells.has_value(); }
};

std::pair<double, double> normal_sampling_interval(const Initial_Distribution& distribution);

void load_initial_tissue(const Initial_Tissue&, const Cell_Definitions& definitions,
                         BioFVM::Microenvironment& field,
                         Host_Random& random, const Signal_Behavior& signals,
                         const Initial_Cell_Loader& loader);
}
