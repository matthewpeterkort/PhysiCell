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
 
#include "./PhysiCell_signal_behavior.h"

using namespace BioFVM; 

namespace PhysiCell{

std::vector<double> signal_scales; 

std::map<std::string,int> signal_to_int; 
std::map<std::string,int> behavior_to_int; 

std::map<int,std::string> int_to_signal; 
std::map<int,std::string> int_to_behavior; 

void setup_signal_behavior_dictionaries( void )
{
	extern std::unordered_map<std::string,int> cell_definition_indices_by_name; 
	extern std::unordered_map<int,int> cell_definition_indices_by_type; 
	extern std::unordered_map<int,Cell_Definition*> cell_definitions_by_type; 
	
	// set key parameters on number of signals, etc. 
	// make registry of signals 
	// make registry of responses 

	static bool setup_done = false; 
	if( setup_done == true )
	{ return; }
	setup_done = true; 

	int m = microenvironment.number_of_densities(); 
	int n = cell_definition_indices_by_name.size(); 

	signal_to_int.clear(); 
	int_to_signal.clear(); 

	// construct signals 

	// substrate densities 
	for( int i=0; i < m ; i++ )
	{
		std::string name = microenvironment.density_names[i]; 
		signal_to_int[ name ] = i;
		int_to_signal[i] = name; 
	}

    // internalized substrates 
    int map_index = m; 
    for( int i=0; i < m ; i++ )
	{
		std::string name = "intracellular " + microenvironment.density_names[i]; 
		signal_to_int[ name ] = m+i;
		int_to_signal[m+i] = name; 

		// synonym 
		name = "internalized " + microenvironment.density_names[i]; 
		signal_to_int[ name ] = m+i; 
	}

    // substrate gradients 
    map_index = 2*m; 
	for( int i=0; i < m ; i++ )
	{
		std::string name = microenvironment.density_names[i] + " gradient"; 
		signal_to_int[ name ] = map_index;
		int_to_signal[map_index] = name; 

        // synonym
        name = "grad(" + microenvironment.density_names[i] +")"; 
		signal_to_int[ name ] = map_index;

        // synonym 
        name = "gradient of " + microenvironment.density_names[i]; 
		signal_to_int[ name ] = map_index;

        map_index++; 
	}    
	
	// mechanical pressure 
	// int map_index = m; 
	signal_to_int[ "pressure"] = map_index; 
	int_to_signal[map_index] = "pressure"; 

	// total volume 

	map_index++; 
	signal_to_int[ "volume"] = map_index; 
	int_to_signal[map_index] = "volume"; 

	// contact with each cell type 
	for( int i=0; i < n ; i++ )
	{
		map_index++; 
		Cell_Definition* pCD = cell_definitions_by_type[i]; 
		std::string temp =  "contact with " + pCD->name; 
		signal_to_int[temp] = map_index; 
		// synonym 
		std::string temp1 = "contact with cell type " + std::to_string( pCD->type ); 
		signal_to_int[temp1] = map_index; 
		int_to_signal[map_index] = temp; 
	}
	
	// contact with (any) live cell 
	map_index++; 
	signal_to_int["contact with live cell"] = map_index; 
	int_to_signal[map_index] = "contact with live cell"; 
		// synonym 
	signal_to_int["contact with live cells"] = map_index; 
	
	// contact with (any) dead cell 
	map_index++; 
	signal_to_int["contact with dead cell"] = map_index; 
	int_to_signal[map_index] = "contact with dead cell"; 
		// synonym 
	signal_to_int["contact with dead cells"] = map_index; 	

	// contact with apoptotic cell 
	map_index++; 
	signal_to_int["contact with apoptotic cell"] = map_index; 
	int_to_signal[map_index] = "contact with apoptotic cell"; 
		// synonym 
	signal_to_int["contact with apoptotic cells"] = map_index; 	
	
	// contact with necrotic cell 
	map_index++; 
	signal_to_int["contact with necrotic cell"] = map_index; 
	int_to_signal[map_index] = "contact with necrotic cell"; 
		// synonym 
	signal_to_int["contact with necrotic cells"] = map_index; 	
		
	// contact with other dead cell 
	map_index++; 
	signal_to_int["contact with other dead cell"] = map_index; 
	int_to_signal[map_index] = "contact with other dead cell"; 
		// synonym 
	signal_to_int["contact with other dead cells"] = map_index; 	

	// contact with basement membrane 
	map_index++; 
	signal_to_int["contact with basement membrane"] = map_index; 
	int_to_signal[map_index] = "contact with basement membrane"; 
	// synonym
	signal_to_int["contact with BM"] = map_index; 
	
	// damage state 

	map_index++; 
	signal_to_int["damage"] = map_index; 
	int_to_signal[map_index] = "damage"; 

	map_index++; 
	signal_to_int["damage delivered"] = map_index; 
	int_to_signal[map_index] = "damage delivered"; 
	// synonym 
	signal_to_int["total damage delivered"] = map_index; 	

	// attacking yes/no?  
	map_index++; 
	signal_to_int["attacking"] = map_index; 
	int_to_signal[map_index] = "attacking"; 
	// synonym 
	signal_to_int["is attacking"] = map_index; 

	// live / dead state 
	map_index++; 
	signal_to_int["dead"] = map_index; 
	int_to_signal[map_index] = "dead"; 
	// synonym 
	signal_to_int["is dead"] = map_index; 

	// total attack time 
	map_index++; 
	signal_to_int["total attack time"] = map_index; 
	int_to_signal[map_index] = "total attack time"; 

	// current time
	map_index++; 
	signal_to_int["time"] = map_index; 
	int_to_signal[map_index] = "time"; 
	// synonyms 
	signal_to_int["current time"] = map_index; 
	signal_to_int["global time"] = map_index; 

	// custom signals
	for( int nc=0 ; nc < cell_defaults.custom_data.scalar_count() ; nc++ )
	{
		map_index++; 
		std::string custom_signal_name = "custom:" ; 
		custom_signal_name += cell_defaults.custom_data.scalar_metadata(nc).name;
		signal_to_int[custom_signal_name] = map_index; 
		int_to_signal[map_index] = custom_signal_name; 

		// synonyms  
		custom_signal_name = "custom: " ; 
		custom_signal_name += cell_defaults.custom_data.scalar_metadata(nc).name;
		signal_to_int[custom_signal_name] = map_index; 

		custom_signal_name = "custom " ; 
		custom_signal_name += std::to_string(nc); 
		signal_to_int[custom_signal_name] = map_index; 
	}

	map_index++; 
	signal_to_int["apoptotic"] = map_index; 
	int_to_signal[map_index] = "apoptotic"; 
	// synonyms 
	signal_to_int["is_apoptotic"] = map_index; 

	map_index++; 
	signal_to_int["necrotic"] = map_index; 
	int_to_signal[map_index] = "necrotic"; 
	// synonyms 
	signal_to_int["is_necrotic"] = map_index; 

/*
	// immunogenicity to each cell type 
	for( int i=0; i < n ; i++ )
	{
		map_index++; 
		Cell_Definition* pCD = cell_definitions_by_type[i]; 
		std::string temp =  "immunogenicity to " + pCD->name; 
		signal_to_int[temp] = map_index; 
		int_to_signal[map_index] = temp; 		
				// synonyms 
		std::string temp1 = "immunogenicity to cell type " + std::to_string( pCD->type ); 
		signal_to_int[temp1] = map_index; 
	}
*/



	/* add new signals above this line */

	behavior_to_int.clear(); 	
	int_to_behavior.clear(); 

	// construct behaviors 
	std::string name;
	std::string map_name;

	for( int i=0; i < m ; i++ )
	{
		map_index = i; 
		name = microenvironment.density_names[i]; 
		map_name = name + " " + "secretion";

		// secretion rate 
		behavior_to_int[ map_name ] = map_index;
		int_to_behavior[map_index] = map_name; 

		// secretion target 
		map_index = m+i; 
		map_name = name + " " + "secretion target"; 
		behavior_to_int[ map_name ] = map_index;
		int_to_behavior[map_index] = map_name; 
			// synonym 
			map_name = name + " " + "secretion saturation density"; 
			behavior_to_int[ map_name ] = map_index;

		// uptake rate 
		map_index = 2*m+i; 
		map_name = name + " " + "uptake"; 
		behavior_to_int[ map_name ] = map_index;
		int_to_behavior[map_index] = map_name; 

		// net export rate 
		map_index = 3*m+i; 
		map_name = name + " " + "export"; 
		behavior_to_int[ map_name ] = map_index;
		int_to_behavior[map_index] = map_name; 
	}
	
	map_index = 4*m; 
	map_name = "cycle entry";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

		// synonym 
		map_name = "exit from cycle phase 0"; 
		behavior_to_int[ map_name ] = map_index;

	// other cyle phases 
	for( int i=1; i < 6; i++ )
	{
		map_index++; 
		map_name = "exit from cycle phase " + std::to_string(i);
		behavior_to_int[ map_name ] = map_index;
		int_to_behavior[map_index] = map_name; 
	}

	map_index++; 
	map_name = "apoptosis";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "necrosis";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "migration speed";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "migration bias";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 
	
	map_index++; 
	map_name = "migration persistence time";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	// chemotactic sensitivities 
	for( int i=0; i < m ; i++ )
	{
		map_index++; 
		std::string name = "chemotactic response to " + microenvironment.density_names[i]; 
		behavior_to_int[ name ] = map_index;
		int_to_behavior[map_index] = name; 
		// synonym 
		name = "chemotactic sensitivity to " + microenvironment.density_names[i]; 
		behavior_to_int[ name ] = map_index;
	}
	
	// cell-cell adhesion 
	map_index++; 
	map_name = "cell-cell adhesion";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "cell-cell adhesion elastic constant";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

    // cell adhesion affinities 
	// cell-type specific adhesion 
	for( int i=0; i < n ; i++ )
	{
		map_index++; 
		Cell_Definition* pCD = cell_definitions_by_type[i]; 
		std::string temp =  "adhesive affinity to " + pCD->name; 
		behavior_to_int[temp] = map_index; 
		int_to_behavior[map_index] = temp; 

		// synonym 
		temp = "adhesive affinity to cell type " + std::to_string(pCD->type); 
		behavior_to_int[temp] = map_index; 
	}

	// max adhesion distance 
	map_index++; 
	map_name = "relative maximum adhesion distance";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 	

	// cell-cell repulsion 
	map_index++; 
	map_name = "cell-cell repulsion";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	// cell-BM adhesion 
	map_index++; 
	map_name = "cell-BM adhesion";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 
	behavior_to_int["cell-membrane adhesion"] = map_index; 
	
	// cell-BM repulsion 
	map_index++; 
	map_name = "cell-BM repulsion";
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 
	behavior_to_int["cell-membrane repulsion"] = map_index; 

	map_index++; 
	map_name = "phagocytose apoptotic cell"; 
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

		// synonym "phagocytosis of apoptotic cell";
		behavior_to_int[ "phagocytosis of apoptotic cell" ] = map_index; 
		behavior_to_int[ "phagocytosis of apoptotic cells" ] = map_index; 

	map_index++; 
	map_name = "phagocytose necrotic cell"; 
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

		// synonym "phagocytosis of necrotic cell";
		behavior_to_int[ "phagocytosis of necrotic cell" ] = map_index; 
		behavior_to_int[ "phagocytosis of necrotic cells" ] = map_index; 

	map_index++; 
	map_name = "phagocytose other dead cell"; 
	behavior_to_int[ map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

		// synonym "phagocytosis of other dead cell";
		behavior_to_int[ "phagocytosis of other dead cell" ] = map_index; 
		behavior_to_int[ "phagocytosis of other dead cells" ] = map_index; 
	
	// phagocytosis of each live cell type 
	for( int i=0; i < n ; i++ )
	{
		map_index++; 
		Cell_Definition* pCD = cell_definitions_by_type[i]; 
		std::string temp =  "phagocytose " + pCD->name; 
		behavior_to_int[temp] = map_index; 
		int_to_behavior[map_index] = temp; 

		// synonym 
		temp = "phagocytose cell type " + std::to_string(pCD->type); 
		behavior_to_int[temp] = map_index; 

		// synonym 
		temp = "phagocytosis of " + std::to_string(pCD->type); 
		behavior_to_int[temp] = map_index; 
	}

	// attack of each live cell type 
	for( int i=0; i < n ; i++ )
	{
		map_index++; 
		Cell_Definition* pCD = cell_definitions_by_type[i]; 
		std::string temp =  "attack " + pCD->name; 
		behavior_to_int[temp] = map_index; 
		int_to_behavior[map_index] = temp; 
		// synonym 
		temp = "attack cell type " + std::to_string(pCD->type); 
		behavior_to_int[temp] = map_index; 
	}

	// fusion 
	for( int i=0; i < n ; i++ )
	{
		map_index++; 
		Cell_Definition* pCD = cell_definitions_by_type[i]; 
		std::string temp =  "fuse to " + pCD->name; 
		behavior_to_int[temp] = map_index; 
		int_to_behavior[map_index] = temp; 
		// synonym 
		temp = "fuse to cell type " + std::to_string(pCD->type); 
		behavior_to_int[temp] = map_index; 
	}	
	
	// transformation / transition 
	for( int i=0; i < n ; i++ )
	{
		map_index++; 
		Cell_Definition* pCD = cell_definitions_by_type[i]; 
		// std::string temp =  "transform to " + pCD->name; 
		std::string temp =  "transition to " + pCD->name; 
		behavior_to_int[temp] = map_index; 
		int_to_behavior[map_index] = temp; 


		// synonym 
		temp = "transform to cell type " + std::to_string(pCD->type); 
		behavior_to_int[temp] = map_index; 

		temp = "transform to " + pCD->name; 
		behavior_to_int[temp] = map_index; 

		temp = "transition to cell type " + std::to_string(pCD->type); 
		behavior_to_int[temp] = map_index; 


	}	

	// asymmetic division
	for( int i=0; i < n ; i++ )
	{
		map_index++;
		Cell_Definition* pCD = cell_definitions_by_type[i];
		std::string temp =  "asymmetric division to " + pCD->name;
		behavior_to_int[temp] = map_index;
		int_to_behavior[map_index] = temp;
	}

	// custom behaviors
	for( int nc=0 ; nc < cell_defaults.custom_data.scalar_count() ; nc++ )
	{
		map_index++; 
		std::string custom_behavior_name = "custom:" ; 
		custom_behavior_name += cell_defaults.custom_data.scalar_metadata(nc).name;
		behavior_to_int[custom_behavior_name] = map_index; 
		int_to_behavior[map_index] = custom_behavior_name; 

		// synonyms  
		custom_behavior_name = "custom: " ; 
		custom_behavior_name += cell_defaults.custom_data.scalar_metadata(nc).name;
		behavior_to_int[custom_behavior_name] = map_index; 

		custom_behavior_name = "custom " ; 
		custom_behavior_name += std::to_string(nc); 
		behavior_to_int[custom_behavior_name] = map_index; 
	}

	map_index++; 
	map_name = "is_movable";
	behavior_to_int[map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 
	// synonyms
	behavior_to_int["movable"] = map_index; 
	behavior_to_int["is movable"] = map_index; 

	// immunogenicity to each cell type 
	for( int i=0; i < n ; i++ )
	{
		map_index++; 
		Cell_Definition* pCD = cell_definitions_by_type[i]; 
		std::string map_name =  "immunogenicity to " + pCD->name; 
		behavior_to_int[map_name ] = map_index;
		int_to_behavior[map_index] = map_name; 

		// synonyms 
		std::string temp1 = "immunogenicity to cell type " + std::to_string( pCD->type ); 
		behavior_to_int[temp1] = map_index; 
	}

	map_index++; 
	map_name = "cell attachment rate";
	behavior_to_int[map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "cell detachment rate";
	behavior_to_int[map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "maximum number of cell attachments";
	behavior_to_int[map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "attack damage rate";
	behavior_to_int[map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "attack duration";
	behavior_to_int[map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "damage rate";
	behavior_to_int[map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	map_index++; 
	map_name = "damage repair rate";
	behavior_to_int[map_name ] = map_index;
	int_to_behavior[map_index] = map_name; 

	/* add new behaviors above this line */

    // resize scales; 
    signal_scales.resize( int_to_signal.size() , 1.0 ); 


	return;
}

double& signal_scale( std::string signal_name )
{ return signal_scales[ find_signal_index(signal_name) ]; }

double& signal_scale( int signal_index  )
{ return signal_scales[signal_index]; }

int find_signal_index( std::string signal_name )
{
	auto search = signal_to_int.find( signal_name );
	// safety first! 
	if( search != signal_to_int.end() )
    { return search->second; }   

	std::cout << "having trouble finding " << signal_name << std::endl; 

    return -1; 
}

std::vector<int> find_signal_indices( std::vector<std::string> signal_names )
{
	std::vector<int> output( signal_names.size() , 0 ); 
	for( int n=0; n < signal_names.size(); n++ )
	{ output[n] = find_signal_index(signal_names[n]); }
	return output; 
}

std::string signal_name( int i )
{
	if( i >= 0 && i < int_to_signal.size() )
	{ return int_to_signal[i]; }	
	return "not found"; 
}

int find_parameter_index( std::string response_name )
{
	auto search = behavior_to_int.find( response_name );
	if( search != behavior_to_int.end() )
    { return search->second; }   
    return -1; 
}

int find_behavior_index( std::string response_name )
{ return find_parameter_index(response_name); }

std::vector<int> find_behavior_indices( std::vector<std::string> behavior_names )
{
	std::vector<int> output( behavior_names.size() , 0 ); 
	for( int n=0; n < behavior_names.size(); n++ )
	{ output[n] = find_behavior_index(behavior_names[n]); }
	return output; 
}

// create a full signal vector 
// create a signal vector of only the cell contacts
// behaviors

std::string behavior_name( int i )
{
	if( i >= 0 && i < int_to_behavior.size() )
	{ return int_to_behavior[i]; }
	return "not found";
}

std::vector<double> create_empty_behavior_vector()
{
	std::vector<double> parameters( int_to_behavior.size() , 0.0 );
	return parameters; 
}

void set_initial_behavior(Phenotype& phenotype, Custom_Cell_Data& custom, bool& movable, int index, double parameter)
{
	static int m = microenvironment.number_of_densities(); 
	static int n = cell_definition_indices_by_name.size(); 

	if( index < 0 )
	{
		std::cout << "Warning! Tried to set behavior of unknown index " << index << "!" << std::endl
				  << "         I'll ignore it, but you should fix it!" << std::endl;
		return;
	}

	// substrate-related behaviors 

	// first m entries are secretion 
	static int first_secretion_index = find_behavior_index( microenvironment.density_names[0] + " secretion" ); // 0; 
	if( index >= first_secretion_index && index < first_secretion_index + m )
	{ phenotype.secretion.secretion_rates[index-first_secretion_index] = parameter; return; }

	// next m entries are secretion targets
	static int first_secretion_target_index = find_behavior_index( microenvironment.density_names[0] + " secretion target" ); // m; 
	if( index >= first_secretion_target_index && index < first_secretion_target_index + m )
	{ phenotype.secretion.saturation_densities[index-first_secretion_target_index] = parameter; return; }

	// next m entries are uptake rates
	static int first_uptake_index = find_behavior_index( microenvironment.density_names[0] + " uptake" );  // 2*m; 
	if( index >= first_uptake_index && index < first_uptake_index + m )
	{ phenotype.secretion.uptake_rates[index-first_uptake_index] = parameter; return; }

	// next m entries are net export rates 
	static int first_export_index = find_behavior_index( microenvironment.density_names[0] + " export" ); //  3*m; 
	if( index >= first_export_index && index < first_export_index + m )
	{ phenotype.secretion.net_export_rates[index-first_export_index] = parameter; return; }

	// cycle entry (exit from phase 0) and exit from up to 5 more phases 
	static int first_cycle_index = find_behavior_index("exit from cycle phase 0" ); //  4*m; 
	if( index >= first_cycle_index && index < first_cycle_index+6 && !phenotype.death.dead )
	{
		int max_cycle_index = phenotype.cycle.model().phases.size();
		if( index < first_cycle_index + max_cycle_index )
		{ phenotype.cycle.data.exit_rate(index-first_cycle_index) = parameter; return; }
		std::cout << "Warning: Attempted to set a cycle exit rate outside the bounds of the cell's cycle model" << std::endl
			<<        "         Ignoring it, but you should fix this." << std::endl;
		return;
	}

	// death rates

	// apoptosis
	static int apoptosis_model_index = phenotype.death.find_death_model_index( PhysiCell_constants::apoptosis_death_model );
	static int apoptosis_parameter_index = find_behavior_index( "apoptosis");
	if( index == apoptosis_parameter_index )
	{ phenotype.death.rates[apoptosis_model_index] = parameter; return; }

	// necrosis 
	static int necrosis_model_index = phenotype.death.find_death_model_index( PhysiCell_constants::necrosis_death_model );
	static int necrosis_parameter_index = find_behavior_index( "necrosis");
	if( index == necrosis_parameter_index )
	{ phenotype.death.rates[necrosis_model_index] = parameter; return; }

	// migration speed
	static int migration_speed_index = find_behavior_index( "migration speed");
	if( index == migration_speed_index )
	{ phenotype.motility.migration_speed = parameter; return; }

	// migration bias 
	static int migration_bias_index = find_behavior_index( "migration bias");
	if( index == migration_bias_index )
	{ phenotype.motility.migration_bias = parameter; return; }

	// migration persistence time
	static int persistence_time_index = find_behavior_index( "migration persistence time");
	if( index == persistence_time_index )
	{ phenotype.motility.persistence_time = parameter; return; }

	// chemotactic sensitivities 
	static int first_chemotaxis_index = find_behavior_index( "chemotactic response to " + microenvironment.density_names[0] ); 
	if( index >= first_chemotaxis_index && index < first_chemotaxis_index + m )
	{ phenotype.motility.chemotactic_sensitivities[index-first_chemotaxis_index] = parameter; return; }

	// cell-cell adhesion 
	static int cca_index = find_behavior_index( "cell-cell adhesion");
	if( index == cca_index )
	{ phenotype.mechanics.cell_cell_adhesion_strength = parameter; return; }

	// cell-cell "springs"
	static int elastic_index = find_behavior_index( "cell-cell adhesion elastic constant");
	if( index == elastic_index )
	{ phenotype.mechanics.attachment_elastic_constant = parameter; return; }

    // cell adhesion affinities 
	static int first_affinity_index = find_behavior_index( "adhesive affinity to " + cell_definitions_by_type[0]->name );
	if( index >= first_affinity_index && index < first_affinity_index + n )
	{ phenotype.mechanics.cell_adhesion_affinities[index-first_affinity_index] = parameter; return; }

	// max relative maximum adhesion distance 
	static int max_adh_distance_index = find_behavior_index( "relative maximum adhesion distance" );
	if( index == max_adh_distance_index )
	{ phenotype.mechanics.relative_maximum_adhesion_distance = parameter; return; }

	// cell-cell repulsion 
	static int ccr_index = find_behavior_index( "cell-cell repulsion" );
	if( index == ccr_index )
	{ phenotype.mechanics.cell_cell_repulsion_strength = parameter; return; }

	// cell-BM adhesion 
	static int cba_index = find_behavior_index( "cell-BM adhesion" );
	if( index == cba_index )
	{ phenotype.mechanics.cell_BM_adhesion_strength = parameter; return; }
	
	// cell-BM repulsion 
	static int cbr_index = find_behavior_index( "cell-BM repulsion" );
	if( index == cbr_index )
	{ phenotype.mechanics.cell_BM_repulsion_strength = parameter; return; }

	// apoptotic cell phagocytosis
	static int apop_phago_index = find_behavior_index( "phagocytose apoptotic cell" );
	if( index == apop_phago_index )
	{ phenotype.cell_interactions.apoptotic_phagocytosis_rate = parameter; return; }

	// necrotic cell phagocytosis
	static int necro_phago_index = find_behavior_index( "phagocytose necrotic cell" );
	if( index == necro_phago_index )
	{ phenotype.cell_interactions.necrotic_phagocytosis_rate = parameter; return; }

	// other dead cell phagocytosis
	static int other_dead_phago_index = find_behavior_index( "phagocytose other dead cell" );
	if( index == other_dead_phago_index )
	{ phenotype.cell_interactions.other_dead_phagocytosis_rate = parameter; return; }

    // phagocytosis of each live cell type 
	static int first_phagocytosis_index = find_behavior_index( "phagocytose " + cell_definitions_by_type[0]->name ); 
	if( index >= first_phagocytosis_index && index < first_phagocytosis_index + n )
	{ phenotype.cell_interactions.live_phagocytosis_rates[index-first_phagocytosis_index] = parameter ; return; }

	// attack of each live cell type 
	static int first_attack_index = find_behavior_index( "attack " + cell_definitions_by_type[0]->name ); 
	if( index >= first_attack_index && index < first_attack_index + n )
	{ phenotype.cell_interactions.attack_rates[index-first_attack_index] = parameter; return; }

	// fusion 
	static int first_fusion_index = find_behavior_index( "fuse to " + cell_definitions_by_type[0]->name ); 
	if( index >= first_fusion_index && index < first_fusion_index + n )
	{ phenotype.cell_interactions.fusion_rates[index-first_fusion_index] = parameter; return; }

 	// transformation 
	static int first_transformation_index = find_behavior_index( "transform to " + cell_definitions_by_type[0]->name ); 
	if( index >= first_transformation_index && index < first_transformation_index + n )
	{ phenotype.cell_transformations.transformation_rates[index-first_transformation_index] = parameter; return; }

	// asymmetric division
	static int first_asymmetric_division_index = find_behavior_index( "asymmetric division to " + cell_definitions_by_type[0]->name );
	if( index >= first_asymmetric_division_index && index < first_asymmetric_division_index + n )
	{ phenotype.cycle.asymmetric_division.asymmetric_division_probabilities[index-first_asymmetric_division_index] = parameter; return; }

	// custom behavior
	static int first_custom_ind = find_behavior_index( "custom 0"); 
	static int max_custom_ind = first_custom_ind + custom.scalar_count();
	if( first_custom_ind >= 0 && index >= first_custom_ind && index < max_custom_ind )
	{ custom[index-first_custom_ind] = parameter; }

	// set cell to movable / not movable
	static int movable_ind = find_behavior_index( "is_movable"); 
	if( index == movable_ind )
	{
		if( parameter > 0.5 )
		{ movable = true; }
		else
		{ movable = false; }
	}

    // immunogenicity to each cell type
	static int first_immunogenicity_index = find_behavior_index( "immunogenicity to " + cell_definitions_by_type[0]->name );
	if( index >= first_immunogenicity_index && index < first_immunogenicity_index + n )
	{ phenotype.cell_interactions.immunogenicities[index-first_immunogenicity_index] = parameter ; return; }


	// set cell attachment rate  
	static int attachment_rate_ind = find_behavior_index( "cell attachment rate"); 
	if( index == attachment_rate_ind )
	{ phenotype.mechanics.attachment_rate = parameter; }

	// set cell detachment rate  
	static int detachment_rate_ind = find_behavior_index( "cell detachment rate"); 
	if( index == detachment_rate_ind )
	{ phenotype.mechanics.detachment_rate = parameter; }

	// maximum number of cell attachments 
	static int max_attachments_ind = find_behavior_index( "maximum number of cell attachments"); 
	if( index == max_attachments_ind )
	{ phenotype.mechanics.maximum_number_of_attachments = (int) parameter; }

	// cell damage rate (for effector attack)
	static int attack_damage_rate_ind = find_behavior_index( "attack damage rate"); 
	if( index == attack_damage_rate_ind )
	{ phenotype.cell_interactions.attack_damage_rate = parameter; }

    // attack duration (for effector attack)
    static int attack_duration_ind = find_behavior_index( "attack duration");
	if( index == attack_duration_ind )
    { phenotype.cell_interactions.attack_duration = parameter; }

    // damage rate (non-effector)
    static int damage_rate_ind = find_behavior_index( "damage rate");
	if( index == damage_rate_ind )
    { phenotype.cell_integrity.damage_rate = parameter; }

    // damage repair rate (non-effector)
    static int damage_repair_rate_ind = find_behavior_index( "damage repair rate");
	if( index == damage_repair_rate_ind )
    { phenotype.cell_integrity.damage_repair_rate = parameter; }

	return;
}

double get_single_base_behavior( Cell_Definition* pCD , int index )
{
	static int m = microenvironment.number_of_densities(); 
	static int n = cell_definition_indices_by_name.size(); 

	// Cell_Definition* pCD = find_cell_definition( pCell->type_name() );

	if( index < 0 )
	{
		std::cout << "Warning: attempted to get behavior with unknown index " << index << std::endl	
				  << "         I'm ignoring it, but you should fix it!" << std::endl; 
		return 0.0; 
	}

	// substrate-related behaviors 

	// first m entries are secretion 
	static int first_secretion_index = find_behavior_index( microenvironment.density_names[0] + " secretion" ); // 0; 
	if( index >= first_secretion_index && index < first_secretion_index + m )
	{ return pCD->phenotype.secretion.secretion_rates[index-first_secretion_index]; }

	// next m entries are secretion targets
	static int first_secretion_target_index = find_behavior_index( microenvironment.density_names[0] + " secretion target" ); // m; 
	if( index >= first_secretion_target_index && index < first_secretion_target_index + m )
	{ return pCD->phenotype.secretion.saturation_densities[index-first_secretion_target_index]; }

	// next m entries are uptake rates
	static int first_uptake_index = find_behavior_index( microenvironment.density_names[0] + " uptake" );  // 2*m; 
	if( index >= first_uptake_index && index < first_uptake_index + m )
	{ return pCD->phenotype.secretion.uptake_rates[index-first_uptake_index]; }

	// next m entries are net export rates 
	static int first_export_index = find_behavior_index( microenvironment.density_names[0] + " export" ); //  3*m; 
	if( index >= first_export_index && index < first_export_index + m )
	{ return pCD->phenotype.secretion.net_export_rates[index-first_export_index]; }

	// cycle entry (exit from phase 0) and exit from up to 5 more phases 
	static int first_cycle_index = find_behavior_index("exit from cycle phase 0" ); //  4*m; 
	int max_cycle_index = pCD->phenotype.cycle.model().phases.size(); 
	if( max_cycle_index > 6 )
	{
		max_cycle_index = 6; 
		std::cout << "Warning: Standardized behaviors only support exit rate from the first 6 phases of a cell cycle!" << std::endl 
		          << "         Ignoring any later phase exit rates." << std::endl; 
	}
	if( index >= first_cycle_index && index < first_cycle_index + 6 )
	{
		int ind = index - first_cycle_index; 
		if( ind < max_cycle_index )
		{ return pCD->phenotype.cycle.data.exit_rate( ind ); }
		return 0.0; 
	}

	static int apoptosis_index = pCD->phenotype.death.find_death_model_index( PhysiCell_constants::apoptosis_death_model ); 
	static int necrosis_index = pCD->phenotype.death.find_death_model_index( PhysiCell_constants::necrosis_death_model ); 

	static int apop_param_index = find_behavior_index( "apoptosis"); 
	static int necr_param_index = find_behavior_index( "necrosis"); 

	// apoptosis 
	if( index == apop_param_index )
	{ return pCD->phenotype.death.rates[apoptosis_index]; }

	// necrosis 
	if( index == necr_param_index )
	{ return pCD->phenotype.death.rates[necrosis_index]; }

	// migration speed
	static int migr_spd_index = find_behavior_index( "migration speed"); 
	if( index == migr_spd_index )
	{ return pCD->phenotype.motility.migration_speed; }

	// migration bias 
	static int migr_bias_index = find_behavior_index( "migration bias"); 
	if( index == migr_bias_index )
	{ return pCD->phenotype.motility.migration_bias; }

	// migration persistence time
	static int migr_pt_index = find_behavior_index( "migration persistence time"); 
	if( index == migr_pt_index )
	{ return pCD->phenotype.motility.persistence_time; }

	// chemotactic sensitivities 
	static int first_chemotaxis_index = find_behavior_index( "chemotactic response to " + microenvironment.density_names[0] ); 
	if( index >= first_chemotaxis_index && index < first_chemotaxis_index + m )
	{ return pCD->phenotype.motility.chemotactic_sensitivities[index-first_chemotaxis_index]; }

	// cell-cell adhesion 
	static int cca_index = find_behavior_index( "cell-cell adhesion" ); 
	if( index == cca_index )
	{ return pCD->phenotype.mechanics.cell_cell_adhesion_strength; }

	// cell-cell "springs"
	static int cca_spring_index = find_behavior_index( "cell-cell adhesion elastic constant" );  
	if( index == cca_spring_index )
	{ return pCD->phenotype.mechanics.attachment_elastic_constant; }

    // cell adhesion affinities 
	static int first_affinity_index = find_behavior_index("adhesive affinity to " + cell_definitions_by_type[0]->name ); 
	if( index >= first_affinity_index && index < first_affinity_index + n )
	{ return pCD->phenotype.mechanics.cell_adhesion_affinities[index-first_affinity_index]; }

	// max relative maximum adhesion distance 
	static int max_adh_index = find_behavior_index("relative maximum adhesion distance" ); 
	if( index == max_adh_index )
	{ return pCD->phenotype.mechanics.relative_maximum_adhesion_distance; }

	// cell-cell repulsion 
	static int ccr_index = find_behavior_index("cell-cell repulsion" ); 
	if( index == ccr_index )
	{ return pCD->phenotype.mechanics.cell_cell_repulsion_strength; }

	// cell-BM adhesion 
	static int cba_index = find_behavior_index("cell-BM adhesion" ); 
	if( index == cba_index )
	{ return pCD->phenotype.mechanics.cell_BM_adhesion_strength; }
	
	// cell-BM repulsion 
	static int cbr_index = find_behavior_index("cell-BM repulsion" ); 
	if( index == cbr_index )
	{ return pCD->phenotype.mechanics.cell_BM_repulsion_strength; }

	// apoptotic cell phagocytosis
	static int apop_phag_index = find_behavior_index("phagocytose apoptotic cell" ); 
	if( index == apop_phag_index )
	{ return pCD->phenotype.cell_interactions.apoptotic_phagocytosis_rate; }

	// necrotic cell phagocytosis
	static int necro_phag_index = find_behavior_index("phagocytose necrotic cell" ); 
	if( index == necro_phag_index )
	{ return pCD->phenotype.cell_interactions.necrotic_phagocytosis_rate; }

	// other dead cell phagocytosis
	static int other_dead_phag_index = find_behavior_index("phagocytose other dead cell" ); 
	if( index == other_dead_phag_index )
	{ return pCD->phenotype.cell_interactions.other_dead_phagocytosis_rate; }

    // phagocytosis of each live cell type 
	static int first_phagocytosis_index = find_behavior_index( "phagocytose " + cell_definitions_by_type[0]->name ); 
	if( index >= first_phagocytosis_index && index < first_phagocytosis_index + n )
	{ return pCD->phenotype.cell_interactions.live_phagocytosis_rates[index-first_phagocytosis_index]; } 

	// attack of each live cell type 
	static int first_attack_index = find_behavior_index( "attack " + cell_definitions_by_type[0]->name ); 
	if( index >= first_attack_index && index < first_attack_index + n )
	{ return pCD->phenotype.cell_interactions.attack_rates[index-first_attack_index]; } 

	// fusion 
	static int first_fusion_index = find_behavior_index( "fuse to " + cell_definitions_by_type[0]->name ); 
	if( index >= first_fusion_index && index < first_fusion_index + n )
	{ return pCD->phenotype.cell_interactions.fusion_rates[index-first_fusion_index]; } 

 	// transformation 
	static int first_transformation_index = find_behavior_index( "transform to " + cell_definitions_by_type[0]->name ); 
	if( index >= first_transformation_index && index < first_transformation_index + n )
	{ return pCD->phenotype.cell_transformations.transformation_rates[index-first_transformation_index]; } 

	// asymmetric division
	static int first_asymmetric_division_index = find_behavior_index( "asymmetric division to " + cell_definitions_by_type[0]->name );
	if( index >= first_asymmetric_division_index && index < first_asymmetric_division_index + n )
	{ return pCD->phenotype.cycle.asymmetric_division.asymmetric_division_probabilities[index-first_asymmetric_division_index]; }

	// custom behavior
	static int first_custom_ind = find_behavior_index( "custom 0"); 
	static int max_custom_ind = first_custom_ind + pCD->custom_data.scalar_count();
	if( first_custom_ind >= 0 && index >= first_custom_ind && index < max_custom_ind )
	{ return pCD->custom_data[index-first_custom_ind]; }

	// is the cell movable / not movable 
	static int movable_ind = find_behavior_index( "is_movable"); 
	if( index == movable_ind )
	{
		if( pCD->is_movable == true )
		{ return 1.0; }
		else
		{ return 0.0; }
	}

	// vector of immunogenicity behaviors 
	static int start_immunogenicity_ind = find_behavior_index( "immunogenicity to " + cell_definitions_by_type[0]->name ); 
	static int max_immunogenicity_ind = start_immunogenicity_ind + n; 
	if( start_immunogenicity_ind > -1 && index >= start_immunogenicity_ind && index < max_immunogenicity_ind )
	{ return pCD->phenotype.cell_interactions.immunogenicities[index-start_immunogenicity_ind]; }

	// set cell attachment rate  
	static int attachment_rate_ind = find_behavior_index( "cell attachment rate"); 
	if( index == attachment_rate_ind )
	{ return pCD->phenotype.mechanics.attachment_rate; }

	// set cell detachment rate  
	static int detachment_rate_ind = find_behavior_index( "cell detachment rate"); 
	if( index == detachment_rate_ind )
	{ return pCD->phenotype.mechanics.detachment_rate; }

	// maximum number of cell attachments 
	static int max_attachments_ind = find_behavior_index( "maximum number of cell attachments"); 
	if( index == max_attachments_ind )
	{ return pCD->phenotype.mechanics.maximum_number_of_attachments; }

	// cell attack damage rate (effector attack)
	static int attack_damage_rate_ind = find_behavior_index( "attack damage rate"); 
	if( index == attack_damage_rate_ind )
	{ return pCD->phenotype.cell_interactions.attack_damage_rate; }

	// cell attack duration (effector attack)
	static int attack_duration_ind = find_behavior_index( "attack duration"); 
	if( index == attack_duration_ind )
	{ return pCD->phenotype.cell_interactions.attack_duration; }

	// damage rate (non-effector)
	static int damage_rate_ind = find_behavior_index( "damage rate"); 
	if( index == damage_rate_ind )
	{ return pCD->phenotype.cell_integrity.damage_rate; }

	// damage repair rate (non-effector)
	static int damage_repair_rate_ind = find_behavior_index( "damage repair rate"); 
	if( index == damage_repair_rate_ind )
	{ return pCD->phenotype.cell_integrity.damage_repair_rate; }

	return -1; 
}

double get_single_base_behavior( Cell_Definition* pCD , std::string name )
{ return get_single_base_behavior(pCD,find_behavior_index(name)); }

};
