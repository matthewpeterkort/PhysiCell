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

#include <cmath>
#include "BioFVM_mesh.h" 
#include <memory>
#include <stdexcept>
#include <utility>

namespace BioFVM{
	
/* voxels */
const int mesh_min_x_index=0;
const int mesh_min_y_index=1;
const int mesh_min_z_index=2;
const int mesh_max_x_index=3;
const int mesh_max_y_index=4;
const int mesh_max_z_index=5;	
bool Cartesian_Mesh::is_position_valid(double x, double y, double z)
{
	if(x< bounding_box[mesh_min_x_index] || x>bounding_box[mesh_max_x_index])
		return false;
	if(y< bounding_box[mesh_min_y_index] || y>bounding_box[mesh_max_y_index])
		return false;
	if(z< bounding_box[mesh_min_z_index] || z>bounding_box[mesh_max_z_index])
		return false;
	return true;
}

unsigned int Cartesian_Mesh::voxel_index( unsigned int i, unsigned int j, unsigned int k )
{
 return ( k*y_coordinates.size() + j )*x_coordinates.size() + i; 
}

std::vector<unsigned int> Cartesian_Mesh::cartesian_indices( unsigned int n )
{
	std::vector<unsigned int> out(3, -1 ); 

	// figure out i; 
	unsigned int XY = x_coordinates.size() * y_coordinates.size();
	out[2] = (unsigned int) floor( n/XY ); 
 
	// figure out j; 
	out[1] = (unsigned int) floor(   (n - out[2]*XY) / x_coordinates.size() );
 
	// figure out k; 
	out[0] = n - x_coordinates.size()*(   out[1] + y_coordinates.size()*out[2] ); 

	return out; 
}

void Cartesian_Mesh::use_implicit_voxels()
{
	store_voxels = false;
	decltype(voxels){}.swap(voxels);
}

unsigned int Cartesian_Mesh::voxel_count() const
{
	if (store_voxels)
		return voxels.size();
	return x_coordinates.size() * y_coordinates.size() * z_coordinates.size();
}

std::array<double, 3> Cartesian_Mesh::voxel_center(unsigned int index) const
{
	if (store_voxels)
	{
		const auto& center = voxels[index].center;
		return {center[0], center[1], center[2]};
	}
	const auto nx = x_coordinates.size(), ny = y_coordinates.size();
	return {x_coordinates[index % nx], y_coordinates[index / nx % ny], z_coordinates[index / nx / ny]};
}

double Cartesian_Mesh::voxel_volume(unsigned int index) const
{
	return store_voxels ? voxels[index].volume : dV;
}

void Cartesian_Mesh::write_to_matlab(std::string filename)
{
	std::unique_ptr<FILE, decltype(&std::fclose)> file(
	    write_matlab_header(4, voxel_count(), filename, "mesh"), std::fclose);
	if (!file)
		throw std::runtime_error("Cannot open mesh snapshot " + filename);
	for (unsigned int voxel = 0; voxel < voxel_count(); ++voxel)
	{
		const auto center = voxel_center(voxel);
		const std::array<double, 4> row{center[0], center[1], center[2], voxel_volume(voxel)};
		if (std::fwrite(row.data(), sizeof(double), row.size(), file.get()) != row.size())
			throw std::runtime_error("Cannot write mesh snapshot " + filename);
	}
	if (std::fflush(file.get()) != 0)
		throw std::runtime_error("Cannot flush mesh snapshot " + filename);
}

void Cartesian_Mesh::resize(double x_start, double x_end, double y_start, double y_end,
                            double z_start, double z_end, int x_nodes, int y_nodes, int z_nodes)
{
    dx = x_nodes < 2 ? 1.0 : (x_end - x_start) / x_nodes;
    dy = y_nodes < 2 ? 1.0 : (y_end - y_start) / y_nodes;
    dz = z_nodes < 2 ? 1.0 : (z_end - z_start) / z_nodes;
    constexpr double tolerance = 1e-16;
    uniform_mesh = !(std::abs(dx - dy) > tolerance && x_nodes > 1 && y_nodes > 1)
                && !(std::abs(dy - dz) > tolerance && y_nodes > 1 && z_nodes > 1)
                && !(std::abs(dx - dz) > tolerance && x_nodes > 1 && z_nodes > 1);
    set_grid({x_start, y_start, z_start, x_end, y_end, z_end}, x_nodes, y_nodes, z_nodes);
}

void Cartesian_Mesh::resize(double x_start, double x_end, double y_start, double y_end,
                            double z_start, double z_end, double dx_new, double dy_new, double dz_new)
{
    dx = dx_new;
    dy = dy_new;
    dz = dz_new;
    constexpr double tolerance = 1e-16;
    const int x_nodes = static_cast<int>(std::ceil(tolerance + (x_end - x_start) / dx));
    const int y_nodes = static_cast<int>(std::ceil(tolerance + (y_end - y_start) / dy));
    const int z_nodes = static_cast<int>(std::ceil(tolerance + (z_end - z_start) / dz));
    uniform_mesh = std::abs(dx - dy) <= tolerance && std::abs(dy - dz) <= tolerance
                && std::abs(dx - dz) <= tolerance;
    set_grid({x_start, y_start, z_start, x_end, y_end, z_end}, x_nodes, y_nodes, z_nodes);
}

void Cartesian_Mesh::set_grid(std::vector<double> bounds, int nx, int ny, int nz)
{
    bounding_box = std::move(bounds);
    regular_mesh = true;
    dV = dx * dy * dz;
    const auto fill_axis = [](std::vector<double>& coordinates, int count, double start, double spacing) {
        coordinates.resize(count);
        for (int i = 0; i < count; ++i)
            coordinates[i] = start + (i + 0.5) * spacing;
    };
    fill_axis(x_coordinates, nx, bounding_box[0], dx);
    fill_axis(y_coordinates, ny, bounding_box[1], dy);
    fill_axis(z_coordinates, nz, bounding_box[2], dz);
    if (!store_voxels)
        return;

    voxels.assign(x_coordinates.size() * y_coordinates.size() * z_coordinates.size(), Voxel{});
    auto voxel = voxels.begin();
    for (const double z : z_coordinates)
        for (const double y : y_coordinates)
            for (const double x : x_coordinates)
            {
                voxel->center = {x, y, z};
                voxel->volume = dV;
                ++voxel;
            }
}

void Cartesian_Mesh::resize( int x_nodes, int y_nodes, int z_nodes )
{ return resize( 0-.5, x_nodes-1+.5 , 0-.5 , y_nodes-1+.5 , 0-.5 , z_nodes - 1+.5 , x_nodes, y_nodes, z_nodes ); } 

void Cartesian_Mesh::resize_uniform( double x_start, double x_end, double y_start, double y_end, double z_start, double z_end , double dx_new )
{ return resize( x_start, x_end, y_start, y_end, z_start, z_end , dx_new, dx_new , dx_new ); }

int Cartesian_Mesh::nearest_voxel_index(std::vector<double>& position)
{
	return nearest_voxel_index(position[0], position[1], position[2]);
}

int Cartesian_Mesh::nearest_voxel_index( double x, double y, double z)
{
	unsigned int i = (unsigned int) floor( (x-bounding_box[0])/dx );
	unsigned int j = (unsigned int) floor( (y-bounding_box[1])/dy );
	unsigned int k = (unsigned int) floor( (z-bounding_box[2])/dz );

	//  add some bounds checking -- truncate to inside the computational domain   

	if( i >= x_coordinates.size() ){ i = x_coordinates.size()-1; }
	if( i < 0 ){ i = 0; }

	if( j >= y_coordinates.size() ){ j = y_coordinates.size()-1; }
	if( j < 0 ){ j = 0; }

	if( k >= z_coordinates.size() ){ k = z_coordinates.size()-1; }
	if( k < 0 ){ k = 0; }

	return ( k*y_coordinates.size() + j )*x_coordinates.size() + i; 
}

std::vector<unsigned int> Cartesian_Mesh::nearest_cartesian_indices( std::vector<double>& position )
{
	std::vector<unsigned int> out; 
	out.assign(3, 0 ); 
	out[0] = (unsigned int) floor( (position[0]-bounding_box[0])/dx ); 
	out[1] = (unsigned int) floor( (position[1]-bounding_box[1])/dy ); 
	out[2] = (unsigned int) floor( (position[2]-bounding_box[2])/dz ); 

	//  add some bounds checking -- truncate to inside the computational domain  

	if( out[0] >= x_coordinates.size() ){ out[0] = x_coordinates.size()-1; }
	if( out[0] < 0 ){ out[0] = 0; }

	if( out[1] >= y_coordinates.size() ){ out[1] = y_coordinates.size()-1; }
	if( out[1] < 0 ){ out[1] = 0; }

	if( out[2] >= z_coordinates.size() ){ out[2] = z_coordinates.size()-1; }
	if( out[2] < 0 ){ out[2] = 0; }

	return out; 
}

Voxel& Cartesian_Mesh::nearest_voxel( std::vector<double>& position )
{ return voxels[ nearest_voxel_index( position ) ]; }

void Cartesian_Mesh::display_information( std::ostream& os )
{
	os << std::endl << "Mesh information: " << std::endl;
	if( uniform_mesh ) 
	{ os << "type: uniform Cartesian" << std::endl; }
	else
	{
		if( regular_mesh )
		{ os << "type: regular Cartesian" << std::endl; }
		else
		{ os << "type: general Cartesian" << std::endl; }
	}
	os << "Domain: " 
	<< "[" << bounding_box[0] << "," << bounding_box[3] << "] " <<  units << " x " 
	<< "[" << bounding_box[1] << "," << bounding_box[4] << "] " <<  units << " x " 
	<< "[" << bounding_box[2] << "," << bounding_box[5] << "] " <<  units << std::endl
	<< "   resolution: dx = " << dx << " " << units; 
	if( !uniform_mesh )
	{
		os	<< ", dy = " << dy << " " << units 
			<< ", dz = " << dz << " " << units ; 
	}
	os << std::endl 
	<< "   voxels: " << voxel_count() << std::endl
	<< "   volume: " << ( bounding_box[3]-bounding_box[0] )*( bounding_box[4]-bounding_box[1] )*( bounding_box[5]-bounding_box[2] ) 
		<< " cubic " << units << std::endl; 	

	return; 
}

}
