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

#include "io/input/model_fields.h"
#include "physicell_api/run_generated.h"
#include "simulation/cell/input/rules/load.h"

#include "simulation/cell/model/cell_definitions.h"
#include "simulation/cell/model/rules.h"
#include "simulation/cell/model/signal_behavior.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace PhysiCell
{
namespace
{

std::vector<std::string> split_fields(const std::string& line, char delimiter)
{
    std::istringstream stream(line);
    std::vector<std::string> fields;
    for (std::string field; std::getline(stream, field, delimiter);)
        fields.push_back(field);
    return fields;
}

void parse_csv_rule_v3(const Signal_Behavior& signals, Cell_Definitions& definitions, const std::string& line)
{
    auto input = split_fields(line, ',');
    if (input.size() != 8)
        input = split_fields(line, '\t');
    if (input.size() != 8 ||
        std::any_of(input.begin(), input.end(), [](const auto& value) { return value.empty(); }))
        throw std::invalid_argument("Expected eight nonempty columns in a CBHG v3 rule");

    const auto parse_number = [](const std::string& value) {
        const char* start = value.c_str();
        char* end = nullptr;
        const double number = std::strtod(start, &end);
        if (end == start || !std::isfinite(number) ||
            value.find_first_not_of(" \t\r", end - start) != std::string::npos)
            throw std::invalid_argument("Invalid CBHG rule number " + value);
        return number;
    };
    const auto& cell_type = input[0];
    const auto& signal = input[1];
    const auto& response = input[2];
    const auto& behavior = input[3];
    const double max_response = parse_number(input[4]);
    const double half_max = parse_number(input[5]);
    const double hill_power = parse_number(input[6]);
    const bool use_for_dead = parse_number(input[7]) != 0.0;

    auto* definition = definitions.find_loaded(cell_type);
    if (!definition)
        throw std::invalid_argument("Unknown cell type " + cell_type);
    const auto behavior_index = signals.find_behavior_index(behavior);
    if (behavior_index < 0)
        throw std::invalid_argument("Unknown behavior " + behavior);
    const auto source = signals.resolve_signal(signal);
    if (!source)
        throw std::invalid_argument("Unknown signal " + signal);

    if (source->kind == Signal_Kind::unsupported)
        throw std::invalid_argument("Unsupported resident CUDA signal " + signal + " in rule " + behavior);
    const auto& metabolism = definition->phenotype.metabolism;
    if (source->kind == Signal_Kind::metabolic_uptake && !metabolism.uptake.contains(source->target))
        throw std::invalid_argument("No " + signal + " configured for " + cell_type);
    if (source->kind == Signal_Kind::metabolic_release &&
        (!metabolism.oxidation || metabolism.oxidation->product != source->target) &&
        (!metabolism.glycolysis ||
         (metabolism.glycolysis->lactate != source->target &&
          (!metabolism.glycolysis->has_acid || metabolism.glycolysis->acid != source->target))) &&
        std::none_of(metabolism.conversions.begin(), metabolism.conversions.end(),
                     [&](const auto& pathway) { return pathway.product == source->target; }))
        throw std::invalid_argument("No " + signal + " configured for " + cell_type);
    if (source->kind == Signal_Kind::hypoxia_memory && !definition->phenotype.hypoxia.threshold)
        throw std::invalid_argument("No hypoxia response configured for " + cell_type);
    if ((source->kind == Signal_Kind::atp_oxidative || source->kind == Signal_Kind::atp_glycolytic ||
         source->kind == Signal_Kind::atp_total) && !metabolism.atp)
        throw std::invalid_argument("No ATP accounting configured for " + signal + " in " + cell_type);
    if (source->kind == Signal_Kind::extracellular_ph && !signals.has_buffer_model())
        throw std::invalid_argument("No buffer_model configured for " + signal + " in " + cell_type);
    if (source->kind == Signal_Kind::biomass_production && !metabolism.biosynthesis)
        throw std::invalid_argument("No biosynthesis configured for " + signal + " in " + cell_type);
    if ((source->kind == Signal_Kind::metabolic_consumption ||
         source->kind == Signal_Kind::intracellular_concentration) && !metabolism.has_membrane(source->target))
        throw std::invalid_argument("No membrane exchange configured for " + signal + " in " + cell_type);
    const auto target = signals.describe_behavior(behavior_index);
    if (target.kind == Behavior_Kind::uptake && metabolism.uptake.contains(target.target))
        throw std::invalid_argument("Cannot target linear uptake for a metabolic substrate: " + behavior);

    // Retain the first occurrence of each behavior and the input order
    // of its signals so CUDA accumulates the same terms in the same order.
    auto& rules = definition->rules;
    const auto found = std::find_if(rules.begin(), rules.end(), [&](const Hypothesis_Rule& rule) {
        return rule.behavior_index == behavior_index;
    });
    auto& rule = found == rules.end()
        ? rules.emplace_back(Hypothesis_Rule{behavior, behavior_index, signals.get_single_base_behavior(*definition, behavior_index)})
        : *found;
    rule.add_signal(signal, *source, response, max_response, half_max, hill_power, use_for_dead);
}

void parse_csv_rules_v3(std::istream& file, const std::string& source,
                        const Signal_Behavior& signals, Cell_Definitions& definitions)
{
    std::cout << "Processing rules from " << source << " ... " << std::endl;
    std::size_t line_number = 0;
    std::string line;
    while (std::getline(file, line))
    {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line.compare(first, 2, "//") == 0)
            continue;
        try
        {
            parse_csv_rule_v3(signals, definitions, line);
        }
        catch (const std::exception& error)
        {
            throw std::invalid_argument(source + ":" + std::to_string(line_number) + ": " + error.what());
        }
    }
    if (!file.eof())
        throw std::runtime_error("Error reading cell rules from " + source);
    std::cout << "Done!" << std::endl << std::endl;
}

}

void setup_cell_rules(
    const Model_List<physicell_api::RulesetT>& rules, const Signal_Behavior& signals, Cell_Definitions& definitions,
    const std::function<void(const std::filesystem::path&)>& before_read)
{
	for (const auto& rule : rules)
	{
		if (!rule->enabled.value_or(false))
			continue;
		const auto format = rule->has_format() ? std::string_view(rule->format) : "csv";
		const auto protocol = rule->has_protocol() ? std::string_view(rule->protocol) : "CBHG";
		const auto version = rule->version.value_or(3.0);
		if ((format != "csv" && format != "CSV") || protocol != "CBHG" || version < 3.0 - 1e-10)
			throw std::invalid_argument("Cell rules require CBHG v3 CSV");
		const std::filesystem::path filename = rule->filename;
		if (const auto& csv = rule->csv_data; rule->has_csv_data())
		{
			const std::string data = csv;
			if (data.find_first_not_of(" \r\n\t") == std::string::npos || !filename.empty() || rule->has_folder())
				throw std::invalid_argument("Provide nonempty cell_rules.csv_data without a filename or folder");
			std::istringstream stream(data);
			parse_csv_rules_v3(stream, "cell_rules.csv_data", signals, definitions);
			continue;
		}
		if (filename.empty())
			throw std::invalid_argument("An enabled cell ruleset requires a filename or csv_data");
		const std::filesystem::path folder = rule->folder;
		const auto path = folder / filename;
		before_read(path);
		std::ifstream file(path);
		if (!file)
			throw std::runtime_error("Cannot open cell rules file " + path.string());
		parse_csv_rules_v3(file, path.string(), signals, definitions);
	}
}

}
