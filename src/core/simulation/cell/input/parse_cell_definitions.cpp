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
#include "io/input/config_resolution.h"
#include "physicell_api/yaml_generated.h"
#include <string_view>
#include "simulation/field/host/microenvironment.h"
#include <sstream>

#include "cell_config.h"
#include "physicell_api/model_generated.h"
#include "simulation/cell/model/constants.h"

#include <algorithm>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <unordered_set>

using namespace BioFVM;

namespace PhysiCell{

static Cell_Definition& default_cell_definition(Cell_Definitions& definitions)
{
    if (definitions.ordered.empty())
        throw std::logic_error("Cell definitions require a default definition");
    return *definitions.ordered.front();
}

static void prebuild_cell_definition_index_maps(const Model_List<physicell_api::CellT>& config, Cell_Definitions& definitions)
{
    std::unordered_set<std::string_view> earlier;
	for (std::size_t index = 0; index < config.size(); ++index)
	{
		const auto& definition = *config[index];
		const int id = checked_integer(definition.id.value_or(static_cast<std::int64_t>(index)));
		const std::string name = required(definition.name, "name");

        if (definition.has_parent() && !earlier.contains(definition.parent))
            throw std::invalid_argument("cells." + name +
                ".parent must name an earlier cell definition, got '" + definition.parent + "'");
        definitions.declare_type(name, id, static_cast<int>(index));
        earlier.insert(definition.name);
    }
}

static Cell_Definition* initialize_cell_definition(const physicell_api::CellT& cd_node, const physicell_api::CellTraitsT& traits,
                                                   const Cell_Definition& prototype,
                                                   Microenvironment& microenvironment, Cell_Definitions& definitions,
                                                   std::size_t index)
{
    auto* pCD = index == 0 ? &default_cell_definition(definitions) : &definitions.add(microenvironment);
    auto* pParent = cd_node.has_parent() ? definitions.find_loaded(cd_node.parent) : nullptr;
    if (index != 0)
        *pCD = pParent ? *pParent : prototype;
    pCD->name = cd_node.name;
    pCD->type = checked_integer(cd_node.id.value_or(static_cast<std::int64_t>(index)));

	// sync to microenvironment

	// figure out if this ought to be 2D
	if( microenvironment.options.simulate_2D )
	{
		std::cout << "Note: setting cell definition to 2D based on microenvironment domain settings ... "
		<< std::endl;
		pCD->phenotype.geometry.polarity = 1.0;
		pCD->phenotype.motility.restrict_to_2D = true;
	}

	// make sure phenotype.secretions are correctly sized

	// pCD->phenotype.secretion.sync_to_current_microenvironment();
	pCD->phenotype.secretion.sync_to_microenvironment(&microenvironment);

	// make sure that interactions and transfomations are correctly sized
	// this requires that prebuild_cell_definition_index_maps was already run
	pCD->phenotype.cell_interactions.sync_to_cell_definitions(definitions);
	pCD->phenotype.cell_transformations.sync_to_cell_definitions(definitions);
	pCD->phenotype.cycle.asymmetric_division.sync_to_cell_definitions(definitions);
	pCD->phenotype.mechanics.sync_to_cell_definitions(definitions);

    const auto& phenotype = traits;
	configure_cycle_and_death(*pCD, pParent, phenotype, definitions);
	configure_volume_mechanics_motility(*pCD, phenotype, microenvironment, definitions);
	configure_secretion_and_interactions(*pCD, phenotype, microenvironment, definitions);

    configure_metabolism(*pCD, phenotype.metabolism.get(), microenvironment);
    const auto& chemistry_node = phenotype.intracellular_chemistry;
    for (const auto& species : or_empty(chemistry_node).species)
    {
        const std::string_view measure = species->compartment;
        if (measure != "nucleus" && measure != "cytoplasm") continue;
        const auto& volume = phenotype.volume;
        if (!or_empty(volume).total || !or_empty(volume).nuclear)
            throw std::invalid_argument("Local compartments require explicit total and nuclear volumes");
    }
    configure_intracellular_chemistry(*pCD, chemistry_node.get());
    configure_protein_synthesis(*pCD, phenotype.protein_synthesis.get());
    configure_cell_biology(*pCD, phenotype, microenvironment);

	// set up custom data
	if (traits.has_custom_data() && traits.custom_data.empty())
        pCD->custom_data = {};
	for (const auto& entry : traits.custom_data)
	{
		const auto& name = entry->key;
		const std::string units = entry->value->units.empty() ? "dimensionless" : entry->value->units;
		const bool conserved = entry->value->conserved.value_or(false);
        auto values = entry->value->value;
        if (values.empty())
            throw std::invalid_argument("custom_data." + name + " requires a number or nonempty vector");

		// add variable if cell defaults
		// if the custom data is not yet found, add it
		// first, try scalar
		if( values.size() == 1 )
		{
			// find the variable
			int n = pCD->custom_data.find_variable_index( name );
			// if it exists, overwrite
			if( n > -1 )
			{
				pCD->custom_data[n] = values[0];
				pCD->custom_data.set_scalar_conserved(n, conserved);
			}
			// otherwise, add
			else
			{ pCD->custom_data.add_variable(name, units, values[0], conserved); }
		}
		// or vector
		else
		{
			// find the variable
			int n = pCD->custom_data.find_vector_variable_index( name );
			// if it exists, overwrite
			if( n > -1 )
			{
				pCD->custom_data.vector_value(n) = std::move(values);
				pCD->custom_data.set_vector_conserved(n, conserved);
			}
			// otherwise, add
			else
			{ pCD->custom_data.add_vector_variable(name, units, values, conserved); }
		}

		// set conserved attribute
	}

	return pCD;
}

void configure_cell_definitions(const physicell_api::ModelT& root, Microenvironment& microenvironment, Cell_Definitions& definitions)
{
	const auto& options = or_empty(root.options);
	default_cell_definition(definitions).behavior.virtual_wall = options.virtual_wall_at_domain_edge.value_or(false);
    Cell_Definition prototype(microenvironment, definitions);
    prototype = default_cell_definition(definitions);
	const auto& definitions_config = root.cells;
	if (definitions_config.empty())
		throw std::invalid_argument("Model configuration requires at least one cell definition");
	prebuild_cell_definition_index_maps(definitions_config, definitions);
	for (std::size_t index = 0; index < definitions_config.size(); ++index)
	{
		const auto& definition = *definitions_config[index];
		std::cout << "Processing " << definition.name << " ... " << std::endl;
		const auto& authored = or_empty(definition.traits);
        std::optional<physicell_api::CellTraitsT> resolved;
        if (const auto* profile = cell_profile(root, definition))
        {
            resolved.emplace(authored);
            physicell_api::substitute_profile(*resolved, *profile);
        }
        definitions.register_loaded(*initialize_cell_definition(
            definition, resolved ? *resolved : authored, prototype, microenvironment, definitions, index));
	}
}

} // namespace PhysiCell
