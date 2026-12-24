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

#pragma once

#include <cstddef>
#include <functional>
#include <future>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "simulation/field/host/microenvironment.h"
#include "simulation/population/snapshot.h"
#include "snapshot_format.h"
#include "flux_projection.h"

namespace BioFVM { struct gpu_resident_cells; }

namespace PhysiCell
{
class Phenotype;
class Cell_Definitions;
using Initial_Snapshot_Phenotype = std::function<Phenotype*(std::size_t)>;


inline constexpr std::string_view output_reservation = ".physicell-writing";

struct Run_Summary
{
    double simulation_time;
    std::string time_units;
    std::size_t cell_count;
    double simulation_wall_seconds;
    bool snapshots;
};

void write_run_summary(const std::string& path, const Run_Summary& summary);
void write_extracellular(const std::string& path, const BioFVM::extracellular_program& program,
                         const BioFVM::extracellular_snapshot& captured, std::size_t voxels, unsigned int layers);

void write_wet_columns(const std::string& path, const BioFVM::resident_snapshot& snapshot,
                       std::span<const double> weights);
void write_snapshot_mesh(const std::string& path, const BioFVM::Cartesian_Mesh& mesh,
                         std::span<const double> column_fraction = {});
std::string_view write_snapshot_field(const std::string& path, const BioFVM::Cartesian_Mesh& mesh, std::size_t substrates,
                                      std::span<const BioFVM::real> values, Snapshot_Format format,
                                      std::span<const double> column_fraction = {});

struct Snapshot_Graph_Files
{
    std::string neighbors, attached, springs;
};

Snapshot_Graph_Files write_snapshot_graphs(const BioFVM::resident_snapshot& snapshot,
                                          const std::string& base, Snapshot_Format format);

void save_snapshot(const std::string& base, const std::string& mesh_path, const BioFVM::Microenvironment& field,
    const Cell_Definitions& definitions, double time, const BioFVM::resident_snapshot& snapshot,
    const std::vector<BioFVM::resident_type>& types, Snapshot_Format format,
    const Initial_Snapshot_Phenotype& initial_phenotype, std::span<const BioFVM::real> captured_field,
    const Flux_Columns& flux_columns);

void capture_snapshot_cells(BioFVM::gpu_resident_cells& cells, BioFVM::resident_snapshot& snapshot,
                            const std::string& base, std::span<const BioFVM::resident_type> types);

class Async_Snapshot_Writer
{
    // Only recycle data arrays. IDs, selection and graph metadata describe
    // one instant and must never leak into the next frame.
    struct Buffers
    {
        std::vector<BioFVM::resident_snapshot_row> rows;
        std::vector<BioFVM::resident_snapshot_volume> volumes;
        std::vector<unsigned int> contacts;
        std::vector<BioFVM::real> field;
    };
    Buffers available;
    std::future<Buffers> pending;

public:
    Flux_Columns flux_columns;
    void finish();
    BioFVM::resident_snapshot begin_capture();
    std::vector<BioFVM::real> take_field_buffer() { return std::move(available.field); }
    void enqueue(const std::string& base, const std::string& mesh_path, const BioFVM::Microenvironment& field,
        const Cell_Definitions& definitions, double time, BioFVM::resident_snapshot snapshot,
        const std::vector<BioFVM::resident_type>& types, Snapshot_Format format,
        std::vector<Phenotype> initial_defaults, std::vector<BioFVM::real> values);
};
}
