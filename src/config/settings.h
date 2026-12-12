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

#ifndef __PhysiCell_settings_h__
#define __PhysiCell_settings_h__

#include <iostream>
#include <ctime>
#include <cmath>
#include <optional>
#include <string>
#include <vector>
#include <random>
#include <chrono>
#include <unordered_map>

#include "yaml_config.h"
#include "microenvironment/field.h"

#include "cell_model/constants.h"
#include "host_random.h"
#include "cuda/mechanics_work.h"
#include <string_view>

using namespace BioFVM; 

namespace PhysiCell{
 	
struct Time_Steps
{
    double diffusion = 0.01;
    double mechanics = 0.1;
    double phenotype = 6.0;
};

BioFVM::mechanics_work_mode parse_mechanics_work(std::string_view value, std::string_view option);

class PhysiCell_Settings
{
public:
	// overall 
	double max_time = 60*24*45;
	Time_Steps time_steps;

	// units
	std::string time_units = "min"; 
	std::string space_units = "micron"; 
 
	// save options
	std::string folder = "."; 

	double full_save_interval = 60;  
	bool enable_full_saves = false;

	bool disable_automated_spring_adhesions = false; 
	BioFVM::mechanics_work_mode gpu_mechanics_work = BioFVM::mechanics_work_mode::spatial;
	
	// cell rules option
	bool rules_enabled = false; 
	std::string rules_protocol = "Cell Behavior Hypothesis Grammar (CBHG)"; 
	std::string rules_protocol_version = "1.0"; 
	
	PhysiCell_Settings();
	
	void read_config(Config_Node root, BioFVM::Microenvironment_Options& field_options, Host_Random& random);
};

template <class T> 
class Parameter
{
 private:
	template <class Y>
	friend std::ostream& operator<<(std::ostream& os, const Parameter<Y>& param); 

 public: 
	std::string name; 
	std::string units; 
	T value; 
	
	Parameter();
	Parameter( std::string my_name ); 
	
	void operator=( T& rhs ); 
	void operator=( T rhs ); 
	void operator=( Parameter& p ); 
};

template <class T>
class Parameters
{
 private:
	std::unordered_map<std::string,int> name_to_index_map; 
	
	template <class Y>
	friend std::ostream& operator<<( std::ostream& os , const Parameters<Y>& params ); 

 public: 
	Parameters(); 
 
	std::vector< Parameter<T> > parameters; 
	
	void add_parameter( std::string my_name ); 
	void add_parameter( std::string my_name , T my_value ); 
	void add_parameter( std::string my_name , T my_value , std::string my_units ); 
	
	void add_parameter( Parameter<T> param );
	
	int find_index( std::string search_name ); 
	
	// these access the values 
	T& operator()( int i );
	T& operator()( std::string str ); 

	// these access the full, raw parameters 
	Parameter<T>& operator[]( int i );
	Parameter<T>& operator[]( std::string str ); 
	
	int size( void ) const;

	void assert_not_exists(std::string search_name);
};

class User_Parameters
{
 private:
	friend std::ostream& operator<<( std::ostream& os , const User_Parameters up ); 
 
 public:
	Parameters<bool> bools; 
	Parameters<int> ints; 
	Parameters<double> doubles; 
	Parameters<std::string> strings; 
	
	void read_config(Config_Node root);
}; 


void configure_run(Config_Node root, PhysiCell_Settings& settings, User_Parameters& parameters,
                   BioFVM::Microenvironment& field, Host_Random& random,
                   const std::optional<std::string>& output_directory,
                   std::optional<bool> snapshots);



}

#endif
