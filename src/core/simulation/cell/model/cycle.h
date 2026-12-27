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

#ifndef PHYSICELL_CYCLE_H
#define PHYSICELL_CYCLE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace PhysiCell {

class Cell_Definitions;
class Cycle_Model;

enum class Phase_Entry_Action { none, double_volume_targets, apoptosis, necrosis, lysis };

class Phase
{
 public:
	int index; // an internal index for the cycle model
	int code; // a global identifier code
	std::string name;

	bool division_at_phase_exit; // does this phase trigger division?
	bool removal_at_phase_exit; // does this phase trigger removal?

	Phase_Entry_Action entry = Phase_Entry_Action::none;

	Phase(); // done
};

class Phase_Link
{
 public:
	int start_phase_index;
	int end_phase_index;

	bool fixed_duration;

	bool arrest_until_rupture = false;
	std::uint8_t erlang_stages = 0;

	Phase_Link(); // done
};

class Cycle_Data
{
 private:
	friend class Cycle_Model;
	std::vector<double> transition_rates;
	double& rate_by_link(int phase, int link);

 public:
	Cycle_Model* pCycle_Model;

	int current_phase_index;
	double elapsed_time_in_phase;

#ifdef PHYSICELL_CAPTURE_PREPARED
	const auto& prepared_rates() const { return transition_rates; }
#endif
	Cycle_Data(); // done

	// return current phase (by reference)

	// access the transition rate from phase i to phase j (by reference)
	double& transition_rate(int start_phase_index, int end_phase_index ); // done

	double& exit_rate(int phase_index );
	double exit_rate(int phase_index) const; // This returns the first transition rate out of
		// phase # phase_index. It is only relevant if the phase has only one phase link
		// (true for many cycle models).
};

class Cycle_Model
{
 private:
	friend class Cycle_Data;
	int phase_link_index(int start_index, int end_index) const;
	std::vector<std::size_t> transition_offsets{0};

	// this maps the end_phase_index to the link index in each
	// phase_links[i]
	// So, index_inverse_map[i][j] = k, corresponds to
	// phases[i], phase_links[i][k] (which links from phase i to phase j)
	// transition_rates[i][k] (the transition rate from phase i to phase j)
	std::vector< std::unordered_map<int,int> > inverse_index_maps;

 public:
	std::string name;
	std::string time_units = "min";
	int code;

	std::vector<Phase> phases;
	std::vector< std::vector<Phase_Link> > phase_links;

	int default_phase_index;

	Cycle_Data data; // this will be copied to individual cell agents

	Cycle_Model();
	Cycle_Model(const Cycle_Model& other);
	Cycle_Model& operator=(const Cycle_Model& other);


	int add_phase( int code, const std::string& name ); // done

	int add_phase_link(int start_index, int end_index, bool arrest_until_rupture = false); // done

	double& transition_rate( int start_index , int end_index ); // done
	Phase_Link& phase_link(int start_index,int end_index ); // done

};

class Asymmetric_Division
{
private:
public:
	// rates of asymmetric division into different cell types
	std::vector<double> asymmetric_division_probabilities;

	// initialization
	Asymmetric_Division(); // done
	void sync_to_cell_definitions(const Cell_Definitions& definitions);

	double probabilities_total();

	// ease of access
};

class Cycle
{
 private:

 public:
	Cycle_Model* pCycle_Model;
	Cycle_Data data;

	Cycle();// done


	Cycle_Model& model( void ); // done

	void sync_to_cycle_model( Cycle_Model& cm ); // done

	Asymmetric_Division asymmetric_division;
};

class Death_Parameters
{
 public:
	std::string time_units;

	double unlysed_fluid_change_rate;
	double lysed_fluid_change_rate;

	double cytoplasmic_biomass_change_rate;
	double nuclear_biomass_change_rate;

	double calcification_rate;

	double relative_rupture_volume;

	Death_Parameters(); // done
};

struct Volume_Rates
{
	double cytoplasmic_biomass_change_rate;
	double nuclear_biomass_change_rate;
	double fluid_change_rate;
	double calcification_rate;
};

constexpr double default_relative_rupture_volume = 2.0;

class Death
{
 private:
	struct Model_Configuration
	{
		Cycle_Model model;
		Death_Parameters parameters;
		Volume_Rates unlysed_rates;
		Volume_Rates lysed_rates;

		Model_Configuration(const Cycle_Model& model, const Death_Parameters& parameters);
	};
	std::shared_ptr<std::vector<Model_Configuration>> configurations;
	void detach_configurations();

 public:
	std::vector<double> rates;

	bool dead = false;
	int current_death_model_index = 0;

	int add_death_model(double rate, const Cycle_Model* model);  // done
	int add_death_model(double rate, const Cycle_Model* model, const Death_Parameters& parameters);
	const Cycle_Model& model(int index) const;
	Cycle_Model& edit_model(int index);
	const Death_Parameters& parameters(int index) const;
	void set_parameters(int index, const Death_Parameters& parameters);

	int find_death_model_index( int code ); // done
	int find_death_model_index( const std::string& name ); // done



	// ease of access
};


} // namespace PhysiCell

#endif
