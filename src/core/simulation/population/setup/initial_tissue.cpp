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

#include "simulation/model/initial_tissue.h"

#include "simulation/model/host_random.h"
#include "simulation/cell/model/model.h"
#include "io/input/initial_cell_csv.h"
#include "simulation/field/host/microenvironment.h"

#include <cctype>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace BioFVM;

namespace PhysiCell
{
bool is_initial_measurement(std::string_view label)
{
    return label == "plate_area_um2" || label == "plate_traction_pN" || label == "plate_gap_um" || label == "plate_attached" ||
           label.starts_with("pool_fmol.") || label == "replication_fraction" || label == "dna_lesions" || label.starts_with("dna_lesions.") ||
           label == "chromosome_units" || label == "unattached_units" || label == "merotelic_units" ||
           label == "dna_nucleotide_fmol" || label == "dna_analog_fmol";
}

std::optional<int> initial_cell_behavior(std::string_view label, const Signal_Behavior& signals)
{
    if (label == "volume") return initial_volume;
    if (label == "phase_index") return initial_phase_index;
    if (label == "phase_elapsed") return initial_phase_elapsed;
    if (label == "motility_angle_rad") return initial_motility_angle;
    if (is_initial_measurement(label)) return initial_chemistry;
    if (const auto behavior = signals.find_behavior_index(label); behavior >= 0)
        return behavior;
    return std::nullopt;
}

static void load_named_cells(const std::vector<Initial_Cell_Record>& cells, const Cell_Definitions& definitions,
                             const Signal_Behavior& signals, const Initial_Cell_Loader& loader)
{
    loader.reserve(cells.size());
    for (const auto& cell : cells)
    {
        auto* definition = definitions.find_loaded(cell.cell_type);
        if (!definition)
            throw std::invalid_argument("Unknown initial cell type " + cell.cell_type +
                                        " in row " + std::to_string(loader.size() + 1));
        const auto slot = loader.size();
        loader.append(*definition, cell.position);
        for (const auto& [label, value] : cell.overrides)
        {
            const auto behavior = initial_cell_behavior(label, signals);
            if (!behavior)
                throw std::invalid_argument("Unknown initial cell behavior " + label +
                                            " in row " + std::to_string(slot + 1));
            if (*behavior == initial_volume && (value <= 0 || value > largest_real || !std::isnormal(real(value))))
                throw std::invalid_argument("Cell volume_um3 must be positive and representable in row " +
                                            std::to_string(slot + 1));
            loader.set(slot, *behavior, value, label);
        }
    }
}

std::pair<double, double> normal_sampling_interval(const Initial_Distribution& distribution)
{
    const bool logarithmic = distribution.kind != Distribution_Kind::normal;
    const double lower = distribution.lower.value_or(logarithmic ? 0.0 : -9e99);
    const double upper = distribution.upper.value_or(9e99);
    if (!(lower < upper) || (logarithmic && lower < 0))
        throw std::invalid_argument("Empty or invalid sampling interval for " + distribution.behavior +
                                    " in " + distribution.cell_type);
    return {lower, upper};
}

static bool strcmpi(std::string x, std::string y)
{
	// case-Insensitive compare strings
	for (auto& a : x) {
        a = tolower(a);
    }
	for (auto& a : y) {
        a = tolower(a);
    }
	return x==y;
}

static void print_drawing_expectations(double, double, double, double, std::size_t);

static void set_distributed_parameter(Cell_Definition *pCD, const Initial_Distribution& distribution,
    Host_Random& random, const Signal_Behavior& signals,
                         const Initial_Cell_Loader& loader)
{
	const auto& behavior = distribution.behavior;
	const auto count = loader.size();
	const int behavior_index = strcmpi(behavior, "volume") ? initial_volume : signals.find_behavior_index(behavior);
	if (behavior_index < 0 && !strcmpi(behavior, "volume"))
		throw std::invalid_argument("Unknown initial distribution behavior " + behavior);
	double base_value;
	if (strcmpi(behavior, "volume"))
	{
		base_value = pCD->phenotype.volume.total;
	}
	else
	{
		base_value = signals.get_single_base_behavior(*pCD, behavior_index);
	}
	const bool check_base = distribution.check_base;
	const auto validate_behavior = [&] {
		if (loader.validate)
			loader.validate(*pCD, behavior_index, behavior);
	};
	if (distribution.kind == Distribution_Kind::uniform)
	{
		double min = distribution.min;
		double max = distribution.max;
		if (check_base && (base_value < min || base_value > max))
		{
			std::ostringstream message;
			message << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
					  << "\tThis value is outside the range of the uniform distribution." << std::endl
					  << "\tmin = " << min << ", max = " << max << "." << std::endl
					  << "\tIf you want to allow the base value to be outside the range, set check_base to false.";
			throw std::invalid_argument(message.str());
		}
		double dv = max - min;
		if (dv < 0)
		{
			std::ostringstream message;
			message << "ERROR: The min and max values for " << behavior << " in " << pCD->name << " do not satisfy min <= max." << std::endl
					  << "\tmin = " << min << ", max = " << max;
			throw std::invalid_argument(message.str());
		}
		validate_behavior();
		for (std::size_t i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val = min + dv * random.uniform();
			loader.set(i, behavior_index, val, behavior);
		}
	}
	else if (distribution.kind == Distribution_Kind::log_uniform)
	{
		double min = distribution.min;
		if (min <= 0)
		{
			std::ostringstream message;
			message << "ERROR: The log uniform distirbution must be defined on a positive interval." << std::endl
					  << "\tThe min value for " << behavior << " in " << pCD->name << " is " << min << std::endl
					  << "\tSet the min and max as the bounds on the value you want, not the bounds on the exponent." << std::endl
					  << "\tFor example, if you want a value between 0.1 and 10, set min=0.1 and max=10, not min=-1 and max=1.";
			throw std::invalid_argument(message.str());
		}
		double max = distribution.max;
		if (check_base && (base_value < min || base_value > max))
		{
			std::ostringstream message;
			message << "ERROR: The base value for " << behavior << " in " << pCD->name << " is " << base_value << std::endl
					  << "\tThis value is outside the range of the loguniform distribution." << std::endl
					  << "\tmin = " << min << ", max = " << max << "." << std::endl
					  << "\tIf you want to allow the base value to be outside the range, set check_base to false.";
			throw std::invalid_argument(message.str());
		}
		min = log(min);
		max = log(max);
		double dv = max - min;
		if (dv < 0)
		{
			std::ostringstream message;
			message << "ERROR: The min and max values for " << behavior << " in " << pCD->name << " do not satisfy min <= max." << std::endl
					  << "\tmin = " << min << ", max = " << max;
			throw std::invalid_argument(message.str());
		}
		validate_behavior();
		for (std::size_t i = 0; i < count; i++)
		{
			if (loader.type(i) != pCD->type)
			{
				continue;
			}
			double val = exp(min + dv * random.uniform());
			loader.set(i, behavior_index, val, behavior);
		}
	}
	else
	{
		const auto [lower, upper] = normal_sampling_interval(distribution);
		if (check_base && (base_value < lower || base_value > upper))
			throw std::invalid_argument("The base value for " + behavior + " in " + pCD->name +
			                            " is outside the sampling interval");
		validate_behavior();

		const auto sample_cells = [&](auto from_normal, auto to_normal)
		{
			constexpr unsigned int max_draws = 1u << 20;
			print_drawing_expectations(distribution.mu, distribution.sigma, to_normal(lower), to_normal(upper), count);
			for (std::size_t i = 0; i < count; ++i)
			{
				if (loader.type(i) != pCD->type)
					continue;
				unsigned int attempt = 0;
				for (; attempt < max_draws; ++attempt)
				{
					const auto sample = from_normal(random.normal(distribution.mu, distribution.sigma));
					if (sample > lower && sample < upper)
					{
						loader.set(i, behavior_index, sample, behavior);
						break;
					}
				}
				if (attempt == max_draws)
					throw std::invalid_argument("Could not draw a value inside the sampling interval for " + behavior +
					                            " in " + pCD->name + ". Check the bounds, mean, and sigma.");
			}
		};
		if (distribution.kind == Distribution_Kind::normal)
		{
			const auto identity = [](double value) { return value; };
			sample_cells(identity, identity);
		}
		else if (distribution.kind == Distribution_Kind::log_normal)
			sample_cells([](double value) { return std::exp(value); }, [](double value) { return std::log(value); });
		else
		{
			const double log_ten = std::log(10.0);
			sample_cells([=](double value) { return std::exp(log_ten * value); },
			             [](double value) { return std::log10(value); });
		}
	}
}

void load_initial_tissue(const Initial_Tissue& tissue, const Cell_Definitions& definitions, Microenvironment& microenvironment,
                         Host_Random& random, const Signal_Behavior& signals,
                         const Initial_Cell_Loader& loader)
{
	const auto& bounds = microenvironment.mesh.bounding_box;
	const bool planar = microenvironment.options.simulate_2D;
	const std::array<double, 3> minimum{bounds[0], bounds[1], planar ? 0.0 : bounds[2]};
	const std::array<double, 3> extent{bounds[3] - bounds[0], bounds[4] - bounds[1],
	                                  planar ? 0.0 : bounds[5] - bounds[2]};
	for (const auto& type : definitions.ordered)
	{
		std::cout << "Placing cells of type " << type->name << " ... " << std::endl;
		for (std::size_t n = 0; n < tissue.cells_per_type; ++n)
		{
			std::array<double, 3> position;
			for (std::size_t axis = 0; axis < position.size(); ++axis)
				position[axis] = minimum[axis] + random.uniform() * extent[axis];
			loader.append(*type, position);
		}
	}

	if (tissue.named_cells)
		load_named_cells(*tissue.named_cells, definitions, signals, loader);
	else if (tissue.positions_csv)
	{
		std::istringstream csv(*tissue.positions_csv);
		load_initial_cells_csv(csv, "initial_conditions.cell_positions.csv_data", signals, definitions, loader);
	}
	else if (tissue.positions)
		load_initial_cells_csv(*tissue.positions, signals, definitions, loader);
	for (const auto& distribution : tissue.distributions)
		set_distributed_parameter(definitions.find_loaded(distribution.cell_type), distribution, random, signals, loader);
}

static void print_drawing_expectations(double mu, double sigma, double lb, double ub, std::size_t n)
{
	// calculate the z-scores for lb and ub
    double z_lb = (lb - mu) / sigma;
    double z_ub = (ub - mu) / sigma;

    // calculate the probabilities for lb and ub
    double p_lb = 0.5 * (1 + std::erf(z_lb / std::sqrt(2)));
    double p_ub = 0.5 * (1 + std::erf(z_ub / std::sqrt(2)));

    // the probability of finding a value between lb and ub is the difference between the probabilities for ub and lb
    double success_probability = p_ub - p_lb;
	double num_expected = n / success_probability;

	std::cout << "Drawing up to " << n << " values from a normal distribution with mu=" << mu << " and sigma=" << sigma << std::endl
			  << "\tExpecting values between " << lb << " and " << ub << std::endl
			  << "\tIt will take about " << num_expected << " draws to get " << n << " values in the range." << std::endl
			  << "\tIf one draw takes 1 microsecond, this will take about " << num_expected * 1e-6 / 60 << " minutes." << std::endl;
}
}
