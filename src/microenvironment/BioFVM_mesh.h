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

#ifndef __BioFVM_mesh_h__
#define __BioFVM_mesh_h__

#include <array>
#include <iostream>
#include <vector> 

#include "BioFVM_matlab.h"

namespace BioFVM
{

class Voxel
{
public:
    double volume = 1000.0;
    std::vector<double> center{0.0, 0.0, 0.0};
    bool is_Dirichlet = false;
};

class Cartesian_Mesh
{
    bool store_voxels = true;

    void set_grid(std::vector<double> bounds, int nx, int ny, int nz);

public:
    // xmin, ymin, zmin, xmax, ymax, zmax
    std::vector<double> bounding_box{-0.5, -0.5, -0.5, 0.5, 0.5, 0.5};
    std::vector<Voxel> voxels{Voxel{1.0, {0.0, 0.0, 0.0}, false}};
    std::vector<double> x_coordinates{0.0};
    std::vector<double> y_coordinates{0.0};
    std::vector<double> z_coordinates{0.0};

    double dx = 1.0;
    double dy = 1.0;
    double dz = 1.0;
    double dV = 1.0;

    bool Cartesian_mesh = true;
    bool uniform_mesh = true;
    bool regular_mesh = true;
    std::string units = "none";

    void use_implicit_voxels();
    unsigned int voxel_count() const;
    std::array<double, 3> voxel_center(unsigned int index) const;
    double voxel_volume(unsigned int index) const;
    void write_to_matlab(std::string filename);

    void resize(int nx, int ny, int nz);
    void resize(double x_start, double x_end, double y_start, double y_end, double z_start, double z_end,
                int nx, int ny, int nz);
    void resize(double x_start, double x_end, double y_start, double y_end, double z_start, double z_end,
                double dx, double dy, double dz);
    void resize_uniform(double x_start, double x_end, double y_start, double y_end, double z_start, double z_end,
                        double dx);

    bool is_position_valid(double x, double y, double z);
    unsigned int voxel_index(unsigned int i, unsigned int j, unsigned int k);
    std::vector<unsigned int> cartesian_indices(unsigned int index);
    int nearest_voxel_index(std::vector<double>& position);
    int nearest_voxel_index(double x, double y, double z);
    std::vector<unsigned int> nearest_cartesian_indices(std::vector<double>& position);
    Voxel& nearest_voxel(std::vector<double>& position);

    void display_information(std::ostream& os);
};

}

#endif
