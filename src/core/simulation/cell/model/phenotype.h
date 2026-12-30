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

#include <algorithm>
#include <array>
#include <vector>
#include <string>
#include <memory>
#include <optional>
#include <unordered_map>
#include <map> 


namespace BioFVM { class Microenvironment; }

#include "cycle.h"
#include "simulation/cell/fate/cycle/growth.h"
#include "simulation/mechanics/plate/parameters.h"

namespace PhysiCell{

class Cell_Definitions;
class Cycle_Model; 
class Phenotype; 

class Cell_Definition; 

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
	
	void multiply_by_ratio(double); // done 
};

class Geometry
{
 public:
	double radius; 
	double nuclear_radius; 
	double surface_area; 
	
	double polarity; 
	
	void update(const Volume& volume);

	Geometry(); // done 
	
	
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
	void sync_to_cell_definitions(const Cell_Definitions& definitions);

	// this is a multiple of the cell (equivalent) radius
	double relative_maximum_adhesion_distance; 
	// double maximum_adhesion_distance; // needed? 

	/* for spring attachments */ 

	int maximum_number_of_attachments; 
	double attachment_elastic_constant; 

	double attachment_rate; 
	double detachment_rate; 

	Mechanics(); // done 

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
	
	// temporal adaptation chemotaxis (runtime-resident adaptation state)
	bool temporal_chemotaxis = false;
	int temporal_substrate = 0;
	double temporal_half_saturation = 0.0;
	double temporal_adaptation_time = 0.0;
	double temporal_tumble_response = 0.0;
	double temporal_initial_adaptation = 0.0;
	double temporal_turn_concentration = 0.0;
	double temporal_twiddle_time = 0.0;
	double temporal_level_response = 0.0;
	double temporal_inhibition_response = 0.0;
	double temporal_inhibition_half_saturation = 0.0;
	double temporal_rate_response = 0.0;
	double temporal_signal_scale = 0.0;
	bool temporal_rectified_response = false;
	double persistence_time_spread = 0.0; // CV of the per-run lognormal persistence draw
	bool persistence_time_spread_per_cell = false; // draw once per cell instead of per run

	void sync_to_microenvironment( BioFVM::Microenvironment* pNew_Microenvironment );
	
		
	Motility(); // done 
};

class Secretion
{
public:
    std::vector<double> secretion_rates;
    std::vector<double> uptake_rates;
    std::vector<double> saturation_densities;
    std::vector<double> net_export_rates;

    void sync_to_microenvironment(BioFVM::Microenvironment* field);
};

class Cell_Interactions
{
 private:
 public: 
	// phagocytosis parameters (e.g., macrophages)
	// generic dead phagocytosis rate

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

	double total_damage_delivered; 

	double attack_duration; 

	// cell fusion parameters 
	std::vector<double> fusion_rates;
	
	// initialization 
	Cell_Interactions(); // done 
	void sync_to_cell_definitions(const Cell_Definitions& definitions);
	
	// ease of access 
	
	// automated cell phagocytosis, attack, and fusion 
};

class Cell_Transformations
{
 private:
 public: 
	// rates of transforming into different cell types 
	std::vector<double> transformation_rates; 
	
	// initialization
	Cell_Transformations(); // done 
	void sync_to_cell_definitions(const Cell_Definitions& definitions);
	
	// ease of access 
	
	// automated cell transformations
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


	Cell_Integrity(); 

};

struct Michaelis_Menten
{
    double max_rate;
    double half_saturation;
    double hypoxic_uptake_factor{1.0};
};

struct Membrane_Carrier
{
    double capacity{}, half{}, competitor_half{};
    unsigned int competitor{};
};

struct Membrane_Exchange
{
    unsigned int substrate;
    double kin, kout, initial_concentration, lysis_release_fraction, ingestion_transfer_fraction;
    bool transport_only = false;
    Membrane_Carrier carrier;
    std::vector<Membrane_Carrier> carriers;
};

struct Glycolysis
{
    unsigned int glucose, lactate;
    double lactate_per_glucose, hypoxic_lactate_per_glucose;
    bool has_acid{};
    unsigned int acid{};
    double acid_per_lactate{};
};

struct Conversion
{
    unsigned int substrate, product;
    double yield_per_uptake, hypoxic_yield_per_uptake;
};

struct ATP_Coupling_Config
{
    std::string energy_pool, spent_energy_pool;
    std::string size_basis = "total";
    double maintenance_fmol_per_min = 0;
    double reference_volume_um3 = 0;
    double max_recharges_per_carrier_per_min = 0;
    std::optional<double> maintenance_memory_min;
};

struct ATP_Accounting
{
    unsigned int oxygen, lactate;
    double p_to_o2, leak_weight, atp_linked_fraction, leak_fraction, glycolytic_atp_per_lactate;
    std::optional<ATP_Coupling_Config> coupling;
};

struct Substrate_Coefficient
{
    unsigned int substrate;
    double coefficient;
};

struct Maintenance_Demand
{
    unsigned int substrate;
    double rate;
};

struct Biosynthesis
{
    std::vector<Substrate_Coefficient> stoichiometry;
    std::vector<Maintenance_Demand> maintenance;
    double requested_biomass_rate;
    double volume_per_biomass_fmol{};
};

struct Oxidation
{
    unsigned int substrate, oxygen, product;
    double oxygen_per_substrate, product_per_substrate;
};

struct Carbon_Entry_Species
{
    unsigned int substrate;
    int carbon_atoms;
};

struct Carbon_Entry_Reaction
{
    std::string name;
    std::vector<Substrate_Coefficient> inputs, outputs;
    double requested_rate;
};

struct Carbon_Entry
{
    std::vector<Carbon_Entry_Species> species;
    std::vector<Carbon_Entry_Reaction> reactions;
};

struct Intracellular_Chemistry;
struct Protein_Synthesis_Config;

struct Metabolism
{
    std::map<unsigned int, Michaelis_Menten> uptake;
    std::vector<Membrane_Exchange> membrane;
    std::optional<Glycolysis> glycolysis;
    std::vector<Conversion> conversions;
    std::optional<ATP_Accounting> atp;
    std::optional<Biosynthesis> biosynthesis;
    std::optional<Oxidation> oxidation;
    std::optional<Carbon_Entry> carbon_entry;
    bool share_voxel_response = false;
    bool support_footprint = false;

    bool has_membrane(unsigned int substrate) const
    {
        return std::any_of(membrane.begin(), membrane.end(),
            [substrate](const auto& exchange) { return exchange.substrate == substrate; });
    }
};

class Phenotype
{
 private:
 public:
 
	Cycle cycle; 
	Death death; 
	Volume volume; 
	Geometry geometry; 
	Mechanics mechanics; 
	Motility motility; 
	Secretion secretion; 
    Metabolism metabolism;
    std::shared_ptr<const Intracellular_Chemistry> intracellular_chemistry;
    std::shared_ptr<const Protein_Synthesis_Config> protein_synthesis;
	BioFVM::growth_control growth;
	BioFVM::hypoxia_response hypoxia;
    BioFVM::plate_parameters plate;
	BioFVM::real matrix_guidance{};
	
	Cell_Integrity cell_integrity; 

	
	Cell_Interactions cell_interactions; 
	Cell_Transformations cell_transformations; 
	
	Phenotype(); // done 

	
};

};

#endif
