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

#ifndef PHYSICELL_ENGINE_RESIDENT_POPULATION_H
#define PHYSICELL_ENGINE_RESIDENT_POPULATION_H

#include <memory>
#include <string>
#include <vector>
#include "simulation/run/run_settings.h"
#include "simulation/population/api.h"
#include "simulation/population/lifecycle/removal/wash.h"
#include "simulation/field/device.h"
#include "io/snapshot/snapshot_format.h"

namespace PhysiCell{

struct Initial_Tissue;
class Host_Random;
namespace checkpoint { class Archive; }
class Cell_Definitions;
class Signal_Behavior;
class Async_Snapshot_Writer;
struct Insertion_Requirements;
struct Gpu_Runtime_Options;

void validate_population(BioFVM::Microenvironment& field, const Cell_Definitions& definitions,
                         const Initial_Tissue& tissue, Host_Random& random, const Signal_Behavior& signals,
                         const PhysiCell_Settings& settings, const Gpu_Runtime_Options& runtime_options,
                         Snapshot_Format format, Insertion_Requirements insertions);

class Resident_Population
{
	BioFVM::Device_Field resident_field;
	BioFVM::resident_cells_handle resident_cells;
	std::vector<BioFVM::resident_type> resident_snapshot_types;
	std::string resident_snapshot_mesh;
	const Snapshot_Format snapshot_format;
	BioFVM::Microenvironment& microenvironment;
	const Cell_Definitions& definitions;
	const Time_Steps steps;
	double last_cell_cycle_time = 0.0;
	double last_mechanics_time = 0.0;
	bool initialized = false;

public:
    Resident_Population(BioFVM::Microenvironment& field, const Cell_Definitions& definitions,
                        const Initial_Tissue& tissue, Host_Random& random, const Signal_Behavior& signals,
                        const PhysiCell_Settings& settings,
                        const Gpu_Runtime_Options& runtime_options,
                        const std::string& initial_path, double time, Snapshot_Format format,
                        Async_Snapshot_Writer& writer, Insertion_Requirements insertions);
    std::vector<BioFVM::lineage_event> advance(double time, bool track_lineage,
                                              std::vector<BioFVM::Medium_Receipt>* receipts);
    BioFVM::wash_receipt wash(const BioFVM::plate_wash& operation);
    std::uint64_t insert(std::span<const BioFVM::scheduled_cell> batch,
                         std::span<const BioFVM::initial_measurement> measurements);
    void transfer_state(checkpoint::Archive& archive);
    void write_snapshot(const std::string& path, double time, Async_Snapshot_Writer& writer) const;
    std::size_t cell_count() const;
    void report_state() const { BioFVM::report_resident_state(*resident_cells); }
    const BioFVM::gpu_field& device_field() const { return *resident_field; }
    void release_device_state()
    {
        resident_cells.reset();
        resident_field.reset();
    }
};

}
#endif
