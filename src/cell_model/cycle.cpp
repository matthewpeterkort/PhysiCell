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

#include "phenotype.h"
#include "cell_definitions.h"

#include "field/microenvironment.h"
#include "constants.h"

using namespace BioFVM;

namespace PhysiCell{

Phase::Phase()
{
	index = 0;
	code = 0;
	name = "unnamed";

	division_at_phase_exit = false;
	removal_at_phase_exit = false;

	return;
}

Phase_Link::Phase_Link()
{
	start_phase_index = 0;
	end_phase_index = 0;

	fixed_duration = false;

	return;
}

Cycle_Data::Cycle_Data()
{
	pCycle_Model = NULL;

	current_phase_index = 0;
	elapsed_time_in_phase = 0.0;
	return;
}

double& Cycle_Data::rate_by_link(int phase, int link)
{
	return transition_rates[pCycle_Model->transition_offsets[phase] + link];
}

double& Cycle_Data::transition_rate( int start_phase_index , int end_phase_index )
{
	return rate_by_link(start_phase_index, pCycle_Model->phase_link_index(start_phase_index, end_phase_index));
}

double& Cycle_Data::exit_rate(int phase_index )
{
	return rate_by_link(phase_index, 0);
}

double Cycle_Data::exit_rate(int phase_index) const
{
	return transition_rates[pCycle_Model->transition_offsets[phase_index]];
}

Cycle_Model::Cycle_Model()
{
	inverse_index_maps.resize( 0 );

	name = "unnamed";

	phases.resize(0);
	phase_links.resize(0);

	data.pCycle_Model = this;

	code = PhysiCell_constants::custom_cycle_model;
	default_phase_index = 0;

	return;
}


Cycle_Model::Cycle_Model(const Cycle_Model& other)
    : transition_offsets(other.transition_offsets),
      inverse_index_maps(other.inverse_index_maps),
      name(other.name),
      time_units(other.time_units),
      code(other.code),
      phases(other.phases),
      phase_links(other.phase_links),
      default_phase_index(other.default_phase_index),
      data(other.data)
{
    data.pCycle_Model = this;
}

Cycle_Model& Cycle_Model::operator=(const Cycle_Model& other)
{
    if (this == &other)
        return *this;
    transition_offsets = other.transition_offsets;
    inverse_index_maps = other.inverse_index_maps;
    name = other.name;
    time_units = other.time_units;
    code = other.code;
    phases = other.phases;
    phase_links = other.phase_links;
    default_phase_index = other.default_phase_index;
    data = other.data;
    data.pCycle_Model = this;
    return *this;
}

int Cycle_Model::add_phase( int code, const std::string& name )
{
	int n = phases.size();

	// resize the data structures
	phases.resize( n+1 );
	phase_links.resize( n+1 );
	phase_links[n].resize(0);

	inverse_index_maps.resize( n+1 );
	inverse_index_maps[n].clear();

	// update phase n
	phases[n].code = code;
	phases[n].index = n;

	phases[n].name.assign( name );

	transition_offsets.push_back(transition_offsets.back());

	return n;
}

int Cycle_Model::add_phase_link( int start_index, int end_index ,
	bool arrest_until_rupture)
{
	// first, resize the phase links
	int n = phase_links[start_index].size();
	phase_links[start_index].resize( n + 1 );

	// now, update the new phase links
	phase_links[start_index][n].start_phase_index  = start_index;
	phase_links[start_index][n].end_phase_index = end_index;
	phase_links[start_index][n].arrest_until_rupture = arrest_until_rupture;

	// now, update the inverse index map
	inverse_index_maps[start_index][end_index] = n;

	// Insert before later phases so their rates remain associated with the same links.
	const auto next_phase = static_cast<std::size_t>(start_index) + 1;
	data.transition_rates.insert(data.transition_rates.begin() + transition_offsets[next_phase], 0.0);
	for (std::size_t phase = next_phase; phase < transition_offsets.size(); ++phase)
		++transition_offsets[phase];

	return n;
}

int Cycle_Model::add_phase_link( int start_index, int end_index , double rate ,
	bool arrest_until_rupture)
{
	int n = add_phase_link( start_index , end_index , arrest_until_rupture );
	data.transition_rate( start_index , end_index ) = rate;
	return n;
}

int Cycle_Model::find_phase_index( int code )
{
	for( int i=0 ; i < phases.size() ; i++ )
	{
		if( phases[i].code == code )
		{ return i; }
	}
	return 0;
}

int Cycle_Model::find_phase_index( const std::string& name )
{
	for( int i=0 ; i < phases.size() ; i++ )
	{
		if( phases[i].name == name )
		{ return i; }
	}
	return 0;
}

double& Cycle_Model::transition_rate( int start_index , int end_index )
{
	return data.transition_rate( start_index , end_index );
}

Phase_Link& Cycle_Model::phase_link( int start_index, int end_index )
{
	return phase_links[start_index][phase_link_index(start_index, end_index)];
}

int Cycle_Model::phase_link_index(int start_index, int end_index) const
{
	const auto& links = inverse_index_maps[start_index];
	const auto link = links.find(end_index);
	return link == links.end() ? 0 : link->second;
}


Death_Parameters::Death_Parameters()
{
	time_units = "min";

	// reference values: MCF-7 (1/min)
	unlysed_fluid_change_rate = 3.0/60.0; // apoptosis
	lysed_fluid_change_rate = 0.05/60.0; // lysed necrotic cell

	cytoplasmic_biomass_change_rate = 1.0/60.0; // apoptosis
	nuclear_biomass_change_rate = 0.35/60.0; // apoptosis

	calcification_rate = 0.0; // 0.0042 for necrotic cells

	relative_rupture_volume = 2.0;

	return;
}

int Death::add_death_model(double rate, const Cycle_Model* model)
{
	return add_death_model(rate, model, Death_Parameters{});
}

Death::Model_Configuration::Model_Configuration(const Cycle_Model& model, const Death_Parameters& parameters)
	: model(model), parameters(parameters),
	  unlysed_rates{parameters.cytoplasmic_biomass_change_rate, parameters.nuclear_biomass_change_rate,
	                parameters.unlysed_fluid_change_rate, parameters.calcification_rate},
	  lysed_rates{parameters.cytoplasmic_biomass_change_rate, parameters.nuclear_biomass_change_rate,
	              parameters.lysed_fluid_change_rate, parameters.calcification_rate}
{
}

int Death::add_death_model(double rate, const Cycle_Model* model, const Death_Parameters& parameters)
{
	auto updated = configurations
	    ? std::make_shared<std::vector<Model_Configuration>>(*configurations)
	    : std::make_shared<std::vector<Model_Configuration>>();
	updated->emplace_back(*model, parameters);
	rates.push_back(rate);
	configurations = std::move(updated);
	return static_cast<int>(rates.size() - 1);
}

void Death::detach_configurations()
{
    if (configurations && configurations.use_count() > 1)
        configurations = std::make_shared<std::vector<Model_Configuration>>(*configurations);
}

Cycle_Model& Death::edit_model(int index)
{
    detach_configurations();
    return (*configurations)[index].model;
}

const Cycle_Model& Death::model(int index) const
{
    return (*configurations)[index].model;
}

const Death_Parameters& Death::parameters(int index) const
{
	return (*configurations)[index].parameters;
}

void Death::set_parameters(int index, const Death_Parameters& parameters)
{
	auto updated = std::make_shared<std::vector<Model_Configuration>>(*configurations);
	auto& configuration = (*updated)[index];
	configuration = Model_Configuration(configuration.model, parameters);
	configurations = std::move(updated);
}

int Death::find_death_model_index(int code)
{
	if (configurations)
		for (std::size_t i = 0; i < configurations->size(); ++i)
			if ((*configurations)[i].model.code == code)
				return static_cast<int>(i);
	return 0;
}

int Death::find_death_model_index(const std::string& name)
{
	if (configurations)
		for (std::size_t i = 0; i < configurations->size(); ++i)
			if ((*configurations)[i].model.name == name)
				return static_cast<int>(i);
	return 0;
}

Cycle::Cycle()
{
	pCycle_Model = NULL;
	return;
}

Cycle_Model& Cycle::model( void )
{
	return *pCycle_Model;
}

void Cycle::sync_to_cycle_model( Cycle_Model& cm )
{
	pCycle_Model = &cm;
	data = cm.data;
	return;
}


} // namespace PhysiCell
