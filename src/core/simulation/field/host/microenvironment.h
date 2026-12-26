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

#pragma once

#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "mesh.h"
#include "simulation/field/host/boundary.h"
#include "simulation/field/host/well_fluid.h"
#include "simulation/field/host/vascular_supply.h"
#include "simulation/field/records/mesh/fiber.h"

namespace BioFVM
{

enum class Initial_Field_Format { csv, matlab };

struct Initial_Field_File
{
    Initial_Field_Format format;
    std::string path;
};

struct Buffer_Component
{
    double pka, total_mM, co2_mM;
};

struct Buffer_Model
{
    bool active = false;
    bool share_voxel_response = false;
    unsigned int acid_substrate = 0;
    double initial_ph = 7.4, water_p_kw = 13.62;
    std::vector<Buffer_Component> components;
};

struct Microenvironment_Options
{
    std::string name = "microenvironment";
    std::string time_units = "min";
    std::string spatial_units = "micron";
    double dx = 20.0;
    double dy = 20.0;
    double dz = 20.0;
    std::vector<double> X_range{-500.0, 500.0};
    std::vector<double> Y_range{-500.0, 500.0};
    std::vector<double> Z_range{-500.0, 500.0};
    std::vector<double> initial_condition_vector;
    std::optional<Initial_Field_File> initial_field_file;
    bool simulate_2D = false;
    std::vector<Fixed_Field_Face> fixed_faces;
    std::vector<Boundary_Change> boundary_schedule;
    std::vector<Medium_Change> medium_schedule;
    fluid_program fluid;
    Buffer_Model buffer;
    std::vector<fiber_direction> fibers;
    std::vector<vessel_exchange> vessels;
    bool track_internalized_substrates_in_each_agent = false;
};

class Microenvironment
{
public:
    Microenvironment_Options options;
    Cartesian_Mesh mesh;
    std::string spatial_units = "none";
    std::string time_units = "none";
    std::string name = "unnamed";
    std::vector<std::string> density_names{"unnamed"};
    std::vector<std::string> density_units{"none"};
    std::vector<double> diffusion_coefficients{0.0};
    std::vector<double> decay_rates{0.0};

    unsigned int number_of_densities() const { return density_names.size(); }
    unsigned int number_of_voxels() const { return mesh.voxel_count(); }
    int find_density_index(const std::string& name) const;
    void set_density(int index, std::string name, std::string units);
    void add_density(std::string name, std::string units);

    void set_uniform_initial_density(const std::vector<double>& values);
    void set_initial_density(unsigned int voxel, unsigned int substrate, double value);
    void display_information(std::ostream& out);
    bool has_spatial_initial_field() const noexcept { return !initial_field.empty(); }
    std::vector<real> take_initial_concentrations();
    std::span<const real> initial_concentrations() const noexcept
    {
        return initial_field.empty() ? uniform_initial_density : initial_field;
    }

private:
    std::vector<real> uniform_initial_density;
    std::vector<real> initial_field;
};

void initialize_microenvironment(Microenvironment& field);

}
