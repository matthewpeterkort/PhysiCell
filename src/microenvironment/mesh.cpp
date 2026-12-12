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

#include <algorithm>
#include <cmath>
#include "mesh.h"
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

unsigned int Cartesian_Mesh::voxel_count() const
{
	return x_coordinates.size() * y_coordinates.size() * z_coordinates.size();
}

std::array<double, 3> Cartesian_Mesh::voxel_center(unsigned int index) const
{
	const auto nx = x_coordinates.size(), ny = y_coordinates.size();
	return {x_coordinates[index % nx], y_coordinates[index / nx % ny], z_coordinates[index / nx / ny]};
}

void Cartesian_Mesh::write_to_matlab(std::string filename) const
{
	std::unique_ptr<FILE, decltype(&std::fclose)> file(
	    write_matlab_header(4, voxel_count(), filename, "mesh"), std::fclose);
	if (!file)
		throw std::runtime_error("Cannot open mesh snapshot " + filename);
	const auto voxels = voxel_count();
	constexpr unsigned int batch_voxels = 16384;
	constexpr std::size_t width = 4;
	std::vector<double> rows(width * std::min(voxels, batch_voxels));
	for (unsigned int first = 0; first < voxels;)
	{
		const auto count = std::min(batch_voxels, voxels - first);
		for (unsigned int i = 0; i < count; ++i)
		{
			const auto center = voxel_center(first + i);
			auto* row = rows.data() + i * width;
			std::copy(center.begin(), center.end(), row);
			row[3] = dV;
		}
		const auto elements = count * width;
		if (std::fwrite(rows.data(), sizeof(double), elements, file.get()) != elements)
			throw std::runtime_error("Cannot write mesh snapshot " + filename);
		first += count;
	}
	if (std::fflush(file.get()) != 0)
		throw std::runtime_error("Cannot flush mesh snapshot " + filename);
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
