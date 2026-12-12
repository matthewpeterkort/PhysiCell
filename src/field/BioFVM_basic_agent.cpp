/*
#############################################################################
# If you use BioFVM in your project, please cite BioFVM and the version     #
# number, such as below:                                                    #
#                                                                           #
# We solved the diffusion equations using BioFVM (Version 1.1.7) [1]        #
#                                                                           #
# [1] A. Ghaffarizadeh, S.H. Friedman, and P. Macklin, BioFVM: an efficient #
#    parallelized diffusive transport solver for 3-D biological simulations,#
#    Bioinformatics 32(8): 1256-8, 2016. DOI: 10.1093/bioinformatics/btv730 #
#                                                                           #
#############################################################################
#                                                                           #
# BSD 3-Clause License (see https://opensource.org/licenses/BSD-3-Clause)   #
#                                                                           #
# Copyright (c) 2015-2025, Paul Macklin and the BioFVM Project              #
# All rights reserved.                                                      #
#                                                                           #
# Redistribution and use in source and binary forms, with or without        #
# modification, are permitted provided that the following conditions are    #
# met:                                                                      #
#                                                                           #
# 1. Redistributions of source code must retain the above copyright notice, #
# this list of conditions and the following disclaimer.                     #
#                                                                           #
# 2. Redistributions in binary form must reproduce the above copyright      #
# notice, this list of conditions and the following disclaimer in the       #
# documentation and/or other materials provided with the distribution.      #
#                                                                           #
# 3. Neither the name of the copyright holder nor the names of its          #
# contributors may be used to endorse or promote products derived from this #
# software without specific prior written permission.                       #
#                                                                           #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS       #
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED #
# TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A           #
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER #
# OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,  #
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,       #
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR        #
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF    #
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING      #
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS        #
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.              #
#                                                                           #
#############################################################################
*/

#include <cstring>
#include "BioFVM_basic_agent.h"
#include "BioFVM_agent_container.h"
#include "BioFVM_vector.h"

#include <cmath>

namespace BioFVM{

std::vector<Basic_Agent*> all_basic_agents(0); 

static int max_basic_agent_ID = 0;

void reset_max_basic_agent_ID( void )
{
	max_basic_agent_ID = 0;
}

Basic_Agent::Basic_Agent()
	: Basic_Agent(Internalized_Storage::owned)
{
}

Basic_Agent::Basic_Agent(Internalized_Storage storage)
	: owned_rates(new std::vector<double>[4]),
	  owned_internalized(storage == Internalized_Storage::owned ? new std::vector<double>[3] : nullptr)
{
	//give the agent a unique ID  
	ID = max_basic_agent_ID; // 
	max_basic_agent_ID++; 
	// initialize position and velocity
	is_active=true;
	
	volume = 1.0; 
	
	// link into the microenvironment, if one is defined 
	secretion_rates = &owned_rates[0];
	uptake_rates = &owned_rates[1];
	saturation_densities = &owned_rates[2];
	net_export_rates = &owned_rates[3];
	internalized_substrates = owned_internalized.get();
	fraction_released_at_death = owned_internalized ? &owned_internalized[1] : nullptr;
	fraction_transferred_when_ingested = owned_internalized ? &owned_internalized[2] : nullptr;
	register_microenvironment( get_default_microenvironment() );
	
	// these are done in register_microenvironment
	// internalized_substrates.assign( get_default_microenvironment()->number_of_densities() , 0.0 ); 
	
	return;	
}

void Basic_Agent::bind_secretion_rates(std::vector<double>& secretion, std::vector<double>& uptake,
                                      std::vector<double>& saturation, std::vector<double>& export_rates)
{
	owned_rates.reset();
	secretion_rates = &secretion;
	uptake_rates = &uptake;
	saturation_densities = &saturation;
	net_export_rates = &export_rates;
}

void Basic_Agent::bind_internalized_substrates(std::vector<double>& substrates, std::vector<double>& released,
                                               std::vector<double>& transferred)
{
	owned_internalized.reset();
	internalized_substrates = &substrates;
	fraction_released_at_death = &released;
	fraction_transferred_when_ingested = &transferred;
}

void Basic_Agent::update_position(double dt){ 
//make sure to update current_voxel_index if you are implementing this function
};
bool Basic_Agent::assign_position(std::vector<double> new_position)
{
	return assign_position(new_position[0], new_position[1], new_position[2]);
}

bool Basic_Agent::assign_position(double x, double y, double z)
{
	if( !get_microenvironment()->mesh.is_position_valid(x,y,z))
	{	
		// std::cout<<"Error: the new position for agent "<< ID << " is invalid: "<<x<<","<<y<<","<<"z"<<std::endl;
		return false;
	}
	position[0]=x;
	position[1]=y;
	position[2]=z;
	update_voxel_index();
	
	// make sure the agent is not already registered
	get_microenvironment()->agent_container->register_agent(this);
	return true;
}

void Basic_Agent::update_voxel_index()
{
	auto& mesh = microenvironment->mesh;
	const bool inside = mesh.is_position_valid(position[0], position[1], position[2]);
	set_diffusion_voxel(inside ? mesh.nearest_voxel_index(position[0], position[1], position[2]) : -1);
}

void Basic_Agent::set_diffusion_voxel(int voxel)
{
	current_voxel_index = voxel;
	if (voxel < 0)
		is_active = false;
}

int mycount = 0; 

void Basic_Agent::copy_uptake_constants(const Basic_Agent& other)
{
	uptake_coefficients = other.uptake_coefficients;
}

void Basic_Agent::set_internal_uptake_constants(double dt)
{
	const double voxel_volume = microenvironment->voxels(current_voxel_index).volume;
	const double weight = dt * volume / voxel_volume;
	const auto& secretion = *secretion_rates;
	const auto& uptake = *uptake_rates;
	const auto& saturation = *saturation_densities;
	uptake_coefficients.resize(secretion.size());
	for (std::size_t substrate = 0; substrate < secretion.size(); ++substrate)
	{
		auto& coefficients = uptake_coefficients[substrate];
		// Keep the operation order of the original vector updates.
		coefficients.source = ((0.0 + secretion[substrate]) * saturation[substrate]) * weight;
		double denominator = 1.0 + weight * secretion[substrate];
		denominator += weight * uptake[substrate];
		coefficients.denominator = denominator;
	}

	const auto& rates = *net_export_rates;
	const double inverse_voxel_volume = 1.0 / voxel_volume;
	bool has_export = false;
	if (export_coefficients)
		export_coefficients->resize(rates.size());
	for (std::size_t substrate = 0; substrate < rates.size(); ++substrate)
	{
		const double amount = rates[substrate] * dt;
		const double density = amount * inverse_voxel_volume;
		const bool needs_storage = amount != 0.0 || density != 0.0 ||
		                           std::signbit(amount) || std::signbit(density);
		has_export |= needs_storage;
		if (!export_coefficients && needs_storage)
			export_coefficients.reset(new std::vector<Export_Coefficients>(rates.size()));
		if (export_coefficients)
			(*export_coefficients)[substrate] = {amount, density};
	}
	if (!has_export)
		export_coefficients.reset();

	volume_is_changed = false;
}

void Basic_Agent::register_microenvironment( Microenvironment* microenvironment_in )
{
	microenvironment = microenvironment_in;
	const auto density_count = microenvironment->number_of_densities();
	secretion_rates->resize( density_count , 0.0 );
	saturation_densities->resize( density_count , 0.0 );
	uptake_rates->resize( density_count , 0.0 );
	net_export_rates->resize( density_count , 0.0 );

	uptake_coefficients.resize(density_count);
	if (export_coefficients)
		export_coefficients->resize(density_count);

	if (internalized_substrates)
	{
		internalized_substrates->resize(density_count, 0.0);
		fraction_released_at_death->resize(density_count, 0.0);
		fraction_transferred_when_ingested->resize(density_count, 1.0);
	}

	return; 
}

void Basic_Agent::release_internalized_substrates( void )
{
	Microenvironment* pS = get_default_microenvironment();

	// A cell that has left the domain has current_voxel_index == -1 (see
	// register_microenvironment / is_out_of_domain). Indexing voxels(-1) or
	// (*pS)(-1) below is an out-of-bounds access and segfaults (notably when
	// such a cell is die()'d during an episode reset). There is no voxel to
	// release into, so skip the release for out-of-domain agents.
	if( current_voxel_index < 0 ||
	    current_voxel_index >= (int) pS->number_of_voxels() )
	{ return; }

	// change in total in voxel:
	// total_ext = total_ext + fraction*total_internal 
	// total_ext / vol_voxel = total_ext / vol_voxel + fraction*total_internal / vol_voxel 
	// density_ext += fraction * total_internal / vol_volume 
	
	*internalized_substrates /=  pS->voxels(current_voxel_index).volume; // turn to density
	*internalized_substrates *= *fraction_released_at_death;  // what fraction is released?

	// release this amount into the authoritative AoS density vector
	const unsigned int ns_r = pS->number_of_densities();
	const double* __restrict__ pi = internalized_substrates->data();
	double* __restrict__ pr = (*pS)(current_voxel_index).data();
	#pragma omp simd
	for( unsigned int s = 0; s < ns_r; s++ )
		pr[s] += pi[s];

	internalized_substrates->assign( internalized_substrates->size() , 0.0 ); 
	
	return; 
}

Microenvironment* Basic_Agent::get_microenvironment( void )
{ return microenvironment; }

Basic_Agent* create_basic_agent( void )
{
	Basic_Agent* pNew; 
	pNew = new Basic_Agent;	 
	all_basic_agents.push_back( pNew ); 
	pNew->index=all_basic_agents.size()-1;
	return pNew; 
}

void delete_basic_agent( int index )
{
	auto* removed = all_basic_agents.at(index);
	removed->get_microenvironment()->agent_container->remove_agent(removed);
	all_basic_agents.back()->index = index;
	all_basic_agents[index] = all_basic_agents.back();
	all_basic_agents.pop_back();
	delete removed;
}

void delete_basic_agent( Basic_Agent* pDelete )
{
	// First, figure out the index of this agent. This is not efficient. 

	// int delete_index = 0; 
	// while( all_basic_agents[ delete_index ] != pDelete )
	// { delete_index++; }

	delete_basic_agent(pDelete->index);
	return; 
}

int Basic_Agent::get_current_voxel_index( void )
{
	return current_voxel_index;
}

const std::vector<double>& Basic_Agent::read_local_densities()
{
	return microenvironment->read_density_vector(current_voxel_index);
}

std::vector<double>& Basic_Agent::nearest_density_vector( void ) 
{  
	return microenvironment->nearest_density_vector( current_voxel_index ); 
}


// directly access the gradient of substrate n nearest to the cell 
std::vector<double>& Basic_Agent::nearest_gradient( int substrate_index )
{
	return microenvironment->gradient_vector(current_voxel_index)[substrate_index]; 
}

	// directly access a vector of gradients, one gradient per substrate 
std::vector<gradient>& Basic_Agent::nearest_gradient_vector( void )
{
	return microenvironment->gradient_vector(current_voxel_index); 
}

void Basic_Agent::set_total_volume(double volume)
{
	this->volume = volume;
	volume_is_changed = true;
}

double Basic_Agent::get_total_volume()
{
	return volume;
}

const std::array<double, 3>& Basic_Agent::get_previous_velocity( void ) {
	return previous_velocity;
}

void Basic_Agent::simulate_secretion_and_uptake( Microenvironment* pS, double dt )
{
	if(!is_active)
	{ return; }
	
	if( volume_is_changed )
	{
		set_internal_uptake_constants(dt);
		volume_is_changed = false;
	}
	
	// Fused secretion/uptake/export, reading+writing the SoA buffer directly at this
	// cell's voxel (soa_p[s*nv + voxel], stride nv across substrates). Operating on SoA
	// lets the diffusion solver run without a per-step AoS<->SoA transpose: secretion
	// only touches occupied voxels (~cell count), far fewer than a full-field unpack.
	// AoS is synced lazily only when a non-secretion reader (sensing, I/O) needs it.
	//
	// IMPORTANT: a cell that SENSED the field earlier this step (nearest_density_vector /
	// nearest_gradient) went through the AoS accessor, which sets aos_dirty. If AoS holds
	// writes not yet in SoA, reading soa_p here would operate on stale data and silently
	// diverge from the reference (field-wide, on slow/low-diffusion substrates). Flush any
	// pending AoS writes into SoA before touching soa_p.
	pS->sync_soa_before_soa_write();
	{
		const unsigned int ns  = pS->number_of_densities();
		const unsigned int nv  = pS->number_of_voxels();
		double* __restrict__ base = pS->get_soa_p() + (unsigned int)current_voxel_index;
		const auto* coefficients = uptake_coefficients.data();
		const auto* exports = export_coefficients ? export_coefficients->data() : nullptr;

		if (default_microenvironment_options.track_internalized_substrates_in_each_agent)
		{
			const double voxel_vol = pS->voxels(current_voxel_index).volume;
			double* __restrict__ pint = internalized_substrates->data();
			for (unsigned int s = 0; s < ns; ++s)
			{
				double& rho = base[s * nv];
				const double rho_old = rho;
				const double rho_mid = (rho_old + coefficients[s].source) / coefficients[s].denominator;
				pint[s] -= (rho_mid - rho_old) * voxel_vol;
				pint[s] -= exports ? exports[s].amount : 0.0;
				rho = rho_mid + (exports ? exports[s].density : 0.0);
			}
		}
		else
		{
			for (unsigned int s = 0; s < ns; ++s)
			{
				double& rho = base[s * nv];
				rho = (rho + coefficients[s].source) / coefficients[s].denominator
				      + (exports ? exports[s].density : 0.0);
			}
		}
	}

	return;
}

bool Basic_Agent::pack_secretion_row( double dt,
	int& voxel_out, double* temp1_out, double* temp2_out, double* export2_out )
{
	if( !is_active ) { voxel_out = -1; return false; }
	if( volume_is_changed )
	{
		set_internal_uptake_constants( dt );
		volume_is_changed = false;
	}
	voxel_out = current_voxel_index;
	const auto* exports = export_coefficients ? export_coefficients->data() : nullptr;
	for (std::size_t s = 0; s < uptake_coefficients.size(); ++s)
	{
		temp1_out[s] = uptake_coefficients[s].source;
		temp2_out[s] = uptake_coefficients[s].denominator;
		export2_out[s] = exports ? exports[s].density : 0.0;
	}
	return true;
}

bool Basic_Agent::refresh_packed_secretion_row(double dt, double* source, double* denominator,
                                              double* export_density, bool& has_export)
{
	if (volume_is_changed)
	{
		set_internal_uptake_constants(dt);
		volume_is_changed = false;
	}
	const auto* exports = export_coefficients ? export_coefficients->data() : nullptr;
	has_export = exports != nullptr;
	bool changed = false;
	const auto update = [&changed](double& stored, double value) {
		// Compare the representation so signed zero and stable NaNs are handled.
		if (std::memcmp(&stored, &value, sizeof(double)) != 0)
		{
			stored = value;
			changed = true;
		}
	};
	for (std::size_t s = 0; s < uptake_coefficients.size(); ++s)
	{
		update(source[s], uptake_coefficients[s].source);
		update(denominator[s], uptake_coefficients[s].denominator);
		if (export_density)
			update(export_density[s], exports ? exports[s].density : 0.0);
	}
	return changed;
}

};
