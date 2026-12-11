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

#ifndef __PhysiCell_phenotype_h__
#define __PhysiCell_phenotype_h__

#include <array>
#include <vector>
#include <string>
#include <memory>
#include <unordered_map>
#include <map> 

#include "../BioFVM/BioFVM.h" 

#include "../modules/PhysiCell_settings.h"

using namespace BioFVM; 

namespace PhysiCell{
class Cell;
class Cycle_Model; 
class Phenotype; 

class Cell_Definition; 

/*
// future use?
class BM_Point
{
 private:
 public:
	std::vector<double> position; 
	std::vector<double> unit_normal; 
		
	BM_Point(); 
	
	double distance_from_point( std::vector<double>& point ); 
	void displacement_from_point( std::vector<double>& point, std::vector<double>& displacement ); 
};
*/

class Phase
{
 public:
	int index; // an internal index for the cycle model
	int code; // a global identifier code 
	std::string name; 
	
	bool division_at_phase_exit; // does this phase trigger division? 
	bool removal_at_phase_exit; // does this phase trigger removal? 
	
	void (*entry_function)( Cell* pCell, Phenotype& phenotype, double dt ); 
	
	Phase(); // done
};

class Phase_Link
{
 public:
	int start_phase_index;
	int end_phase_index; 
	
	bool fixed_duration; 
	
	bool (*arrest_function)( Cell* pCell, Phenotype& phenotype, double dt ); 
		// return true if arrested, false if not 
		
	void (*exit_function)( Cell* pCell, Phenotype& phenotype, double dt );
		// function to be excecuted when completing the phase transition 
	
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
	
	Cycle_Data(); // done 
	
	// return current phase (by reference)
	Phase& current_phase( void ); // done 
	
	// access the transition rate from phase i to phase j (by reference)
	double& transition_rate(int start_phase_index, int end_phase_index ); // done

	double& exit_rate(int phase_index ); // This returns the first transition rate out of 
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
	
	void advance_model( Cell* pCell, Phenotype& phenotype, double dt ); // done 
	
	int add_phase( int code, std::string name ); // done 
	
	int add_phase_link( int start_index, int end_index , 
		bool (*arrest_function)( Cell* pCell, Phenotype& phenotype, double dt ) ); // done 
	int add_phase_link( int start_index, int end_index , double rate , 
		bool (*arrest_function)( Cell* pCell, Phenotype& phenotype, double dte ) ); // done 
	
	int find_phase_index( int code ); // done 
	int find_phase_index( std::string name ); // done 
	
	double& transition_rate( int start_index , int end_index ); // done 
	Phase_Link& phase_link(int start_index,int end_index ); // done 
	
	std::ostream& display( std::ostream& os ); // done 
};

class Asymmetric_Division
{
private:
public:
	// rates of asymmetric division into different cell types 
	std::vector<double> asymmetric_division_probabilities; 

	// initialization
	Asymmetric_Division(); // done 
	void sync_to_cell_definitions(); // done 

	double probabilities_total();

	// ease of access 
	double& asymmetric_division_probability( std::string type_name ); // done
};

class Cycle
{
 private:
 
 public:
	Cycle_Model* pCycle_Model; 
	Cycle_Data data; 
	
	Cycle();// done 
	
	void advance_cycle( Cell* pCell, Phenotype& phenotype, double dt ); // done 
	
	Cycle_Model& model( void ); // done 
	Phase& current_phase( void ); // done 
	int& current_phase_index( void ); // done 
	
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
		Cycle_Model* model;
		Death_Parameters parameters;
		Volume_Rates unlysed_rates;
		Volume_Rates lysed_rates;

		Model_Configuration(Cycle_Model* model, const Death_Parameters& parameters);
	};
	std::shared_ptr<const std::vector<Model_Configuration>> configurations;

 public:
	std::vector<double> rates; 
	
	bool dead = false;
	int current_death_model_index = 0;
	
	int add_death_model( double rate, Cycle_Model* pModel );  // done
	int add_death_model(double rate, Cycle_Model* model, const Death_Parameters& parameters);
	Cycle_Model& model(int index) const;
	const Death_Parameters& parameters(int index) const;
	void set_parameters(int index, const Death_Parameters& parameters);
	
	int find_death_model_index( int code ); // done 
	int find_death_model_index( std::string name ); // done 
	
	bool check_for_death( double dt ); // done
	void trigger_death( int death_model_index ); // done 
	
	Cycle_Model& current_model( void ); // done
	const Death_Parameters& current_parameters() const;
	std::shared_ptr<const Volume_Rates> current_volume_rates(bool lysed) const;

	// ease of access
	double& apoptosis_rate(void); 
	double& necrosis_rate(void); 
};

class Volume
{
 private:
	std::shared_ptr<const Volume_Rates> configured_rates;

 public:
	//
	// state variables 
	//
	double total;
	double fluid;
	double fluid_fraction; 
	
	double nuclear;
	double nuclear_fluid;
	double nuclear_solid; 

	double cytoplasmic;
	double cytoplasmic_fluid; 
	double cytoplasmic_solid; 
	
	double calcified_fraction;
	
	double rupture_volume; // in volume units 
	
	//
	// a function that can be set by the user. 
	//
	// void (*volume_update_function)( Cell* pCell, Phenotype& phenotype, double dt ); 
	
	//
	// parameters that can be set by users 
	//
	double target_solid_cytoplasmic;
	double target_solid_nuclear;
	double target_fluid_fraction;
	
	double target_cytoplasmic_to_nuclear_ratio;

	//
	// functions 
	//
	Volume(); // done 
	const Volume_Rates& rates() const;
	void set_rates(std::shared_ptr<const Volume_Rates> rates);
	
	void divide( void ); // done 
	void multiply_by_ratio(double); // done 
};

class Geometry
{
 public:
	double radius; 
	double nuclear_radius; 
	double surface_area; 
	
	double polarity; 
	
	Geometry(); // done 
	
	void update_radius( Cell* pCell, Phenotype& phenotype, double dt ); // done 
	void update_nuclear_radius( Cell* pCell, Phenotype& phenotype, double dt ); // done 
	void update_surface_area( Cell* pCell, Phenotype& phenotype, double dt ); // done 
	
	void update( Cell* pCell, Phenotype& phenotype, double dt ); // done 
};

class Mechanics
{
 private:
 public:
	double cell_cell_adhesion_strength; 
	double cell_BM_adhesion_strength;

	double cell_cell_repulsion_strength;
	double cell_BM_repulsion_strength; 

	std::vector<double> cell_adhesion_affinities; 
	double& cell_adhesion_affinity( std::string type_name ); // done 
	void sync_to_cell_definitions(); // done 
	void set_fully_heterotypic( void ); // done 
	void set_fully_homotypic( Cell* pCell ); // done 

	// this is a multiple of the cell (equivalent) radius
	double relative_maximum_adhesion_distance; 
	// double maximum_adhesion_distance; // needed? 

	/* for spring attachments */ 

	int maximum_number_of_attachments; 
	double attachment_elastic_constant; 

	double attachment_rate; 
	double detachment_rate; 

	Mechanics(); // done 
	
	void set_relative_maximum_adhesion_distance( double new_value ); // done 
	void set_relative_equilibrium_distance( double new_value ); // done 
	
	void set_absolute_equilibrium_distance( Phenotype& phenotype, double new_value ); // done 
	
	
};

class Motility
{
 public:
	bool is_motile; 
 
	double persistence_time; // mean time to keep going in one direction 
		// before resampling for a new direction. 
	double migration_speed; // migration speed along chosen direction, 
		// in absence of all other adhesive / repulsive forces 
	
	std::array<double, 3> migration_bias_direction{};
		// random motility is biased in this direction (e.g., chemotaxis)
	double migration_bias; // how biased is motility
		// if 0, completely random. if 1, deterministic along the bias vector 
		
	bool restrict_to_2D; 
		// if true, set random motility to 2D only. 
		
	std::array<double, 3> motility_vector{};
	
	int chemotaxis_index; 
	int chemotaxis_direction; 
	
	// advanced chemotaxis 
	std::vector<double> chemotactic_sensitivities; 
	double& chemotactic_sensitivity( std::string name ); 
	
	void sync_to_current_microenvironment( void ); 
	void sync_to_microenvironment( Microenvironment* pNew_Microenvironment ); 
	
		
	Motility(); // done 
};

class Secretion
{
 private:
 public:
	Microenvironment* pMicroenvironment; 
	
	std::vector<double> secretion_rates; 
	std::vector<double> uptake_rates; 
	std::vector<double> saturation_densities;
	std::vector<double> net_export_rates; 
	
	// in the default constructor, we'll size to the default microenvironment, if 
	// specified. (This ties to BioFVM.) 
	Secretion(); // done 

	// use this to properly size the secretion parameters to the microenvironment in 
	// pMicroenvironment
	void sync_to_current_microenvironment( void ); // done 
	
	bool prepare_secretion( Basic_Agent* pCell, Phenotype& phenotype, double dt );
	
	// use this to properly size the secretion parameters to the microenvironment 
	void sync_to_microenvironment( Microenvironment* pNew_Microenvironment ); // done 
	
	void set_all_secretion_to_zero( void ); // NEW
	void set_all_uptake_to_zero( void ); // NEW
	void scale_all_secretion_by_factor( double factor ); // NEW
	void scale_all_uptake_by_factor( double factor ); // NEW

	// ease of access
	double& secretion_rate( std::string name ); 
	double& uptake_rate( std::string name ); 
	double& saturation_density( std::string name ); 
	double& net_export_rate( std::string name );  	
};

class Cell_Functions
{
 private:
 public:
	Cell* (*instantiate_cell)(); 

	void (*volume_update_function)( Cell* pCell, Phenotype& phenotype , double dt ); // used in cell 
	void (*update_migration_bias)( Cell* pCell, Phenotype& phenotype, double dt ); 
	
	void (*update_phenotype)( Cell* pCell, Phenotype& phenotype, double dt ); // used in celll



	void (*update_velocity)( Cell* pCell, Phenotype& phenotype, double dt ); 
	
	void (*add_cell_basement_membrane_interactions)(Cell* pCell, Phenotype& phenotype, double dt );
	double (*calculate_distance_to_membrane)( Cell* pCell, Phenotype& phenotype, double dt );
	
	void (*set_orientation)(Cell* pCell, Phenotype& phenotype, double dt );
	

    void (*cell_division_function)(Cell* pCell1, Cell* pCell2 );
		
	/* prototyping / beta in 1.5.0 */ 
/*	
	void (*internal_substrate_function)(Cell* pCell, Phenotype& phenotype , double dt ); 
	void (*molecular_model_function)(Cell* pCell, Phenotype& phenotype , double dt ); 
*/



	
	Cell_Functions(); // done 
};

class Bools
{
	public:
		std::vector<bool> values; 
		std::unordered_map<std::string,int> name_map; 
		std::string& name( int i ); 
		std::vector<std::string> units; 
		
		int size( void ); 
		void resize( int n ); 
		int add( std::string name , std::string units , bool value ); 
		
		bool& operator[]( int i ); 
		bool& operator[]( std::string name ); 
		
		Bools(); 
};

class Molecular
{
	private:
	public: 
		Microenvironment* pMicroenvironment; 
	
		// model much of this from Secretion 
		Molecular(); 
 	
		// we'll set this to replace BioFVM's version		
		std::vector<double> internalized_total_substrates; 

		// for each substrate, a fraction 0 <= f <= 1 of the 
		// total internalized substrate is released back inot
		// the environment at death 
		std::vector<double> fraction_released_at_death; 

		// for each substrate, a fraction 0 <= f <= 1 of the 
		// total internalized substrate is transferred to the  
		// predatory cell when ingested 
		std::vector<double> fraction_transferred_when_ingested; 
		
		/* prototyping / beta in 1.5.0 */ 
		// Boolean, Integer, and Double parameters
/*		
		std::vector<bool> bools; 
		std::unordered_map<std::string,int> bool_name_map; 
		std::string& bool_name( int i ); 
		std::vector<std::string> bool_units; 
		void resize_bools( int n ); 
		int add_bool( std::string name , std::string units , bool value ); 
		bool& access_bool( std::string name ); 
		
		std::vector<int> ints; 
		std::unordered_map<std::string,int> int_name_map; 
		std::string& int_name( int i ); 
		std::vector<std::string> int_units; 
		int& access_int( std::string name ); 
		
		std::vector<int> doubles; 
		std::unordered_map<std::string,int> double_name_map; 
		std::string& double_name( int i ); 
		std::vector<std::string> double_units; 
		double& access_double( std::string name ); 
*/
	
		// use this to properly size the secretion parameters to the 
		// microenvironment in molecular.pMicroenvironment. 
		void sync_to_current_microenvironment( void ); // done 
		
//		void advance( Basic_Agent* pCell, Phenotype& phenotype , double dt ); 
		
		// use this to properly size the secretion parameters to the microenvironment in 
		// pMicroenvironment
		void sync_to_microenvironment( Microenvironment* pNew_Microenvironment ); // done 
		
		// use this 
		void sync_to_cell( Basic_Agent* pCell ); 

		// ease of access 
		double&  internalized_total_substrate( std::string name ); 
		
};

class Cell_Interactions
{
 private:
 public: 
	// phagocytosis parameters (e.g., macrophages)
	// generic dead phagocytosis rate
	// double dead_phagocytosis_rate; // deprecated 

	// specific dead phagocytosis rates
	double apoptotic_phagocytosis_rate;
	double necrotic_phagocytosis_rate;
	double other_dead_phagocytosis_rate; 

	std::vector<double> live_phagocytosis_rates; 
	// attack parameters (e.g., T cells)

	std::vector<double> attack_rates;
		// do I attack cell type j? 

	std::vector<double> immunogenicities; // new! 
		// how immnogenic am I to cell type j? 

	double attack_damage_rate;  

	Cell* pAttackTarget; 
	double total_damage_delivered; 

	double attack_duration; 

	// cell fusion parameters 
	std::vector<double> fusion_rates;
	
	// initialization 
	Cell_Interactions(); // done 
	void sync_to_cell_definitions(); // done 
	
	// ease of access 
	double& live_phagocytosis_rate( const std::string& type_name ); // done 
	double& attack_rate( const std::string& type_name ); // done 
	double& fusion_rate( const std::string& type_name ); // done 
	double& immunogenicity( const std::string& type_name ); // done 
	
	// automated cell phagocytosis, attack, and fusion 
//	void perform_interactions( Cell* pCell, Phenotype& phenotype, double dt ); 
};

class Cell_Transformations
{
 private:
 public: 
	// rates of transforming into different cell types 
	std::vector<double> transformation_rates; 
	
	// initialization
	Cell_Transformations(); // done 
	void sync_to_cell_definitions(); // done 
	
	// ease of access 
	double& transformation_rate( std::string type_name ); // done
	
	// automated cell transformations
	// void perform_transformations( Cell* pCell, Phenotype& phenotype, double dt ); 
};

// pre-beta functionality in 1.10.3 
class Cell_Integrity
{
 private:
 public: 
	// generic damage variable
	double damage; 
	double damage_rate; 
	double damage_repair_rate; 


/*
	// lipid damage (e.g, cell membrane, organelles)
	double lipid_damage; 
	double lipid_damage_rate; 
	double lipid_damage_repair_rate; 

	// DNA damage 
	double DNA_damage; 
	double DNA_damage_rate; 
	double DNA_damage_repair_rate; 

	// other damages?
	// mitochondrial? spindle? other? 
*/	

	Cell_Integrity(); 

	void advance_damage( double dt ); 
};

class Phenotype
{
 private:
 public:
	bool flagged_for_division; 
	bool flagged_for_removal; 
 
	Cycle cycle; 
	Death death; 
	Volume volume; 
	Geometry geometry; 
	Mechanics mechanics; 
	Motility motility; 
	Secretion secretion; 
	
	Molecular molecular; 

	Cell_Integrity cell_integrity; 

	
	Cell_Interactions cell_interactions; 
	Cell_Transformations cell_transformations; 
	
	Phenotype(); // done 

	void sync_to_microenvironment( Microenvironment* pMicroenvironment ); 
	
	// make sure cycle, death, etc. are synced to the defaults. 
	void sync_to_default_functions( void ); // done 
};

};

#endif
