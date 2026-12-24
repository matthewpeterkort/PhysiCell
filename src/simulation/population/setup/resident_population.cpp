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

#include "simulation/population/output/restart/checkpoint.h"
#include "resident_population.h"
#include "simulation/cell/model/constants.h"
#include "simulation/numerics/vector_math.h"
#include "simulation/cell/model/cell_definitions.h"
#include "simulation/cell/model/signal_behavior.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include "io/snapshot/snapshot.h"
#include "io/checkpoint/archive.h"

using namespace BioFVM;

namespace PhysiCell{

wash_receipt Resident_Population::wash(const plate_wash& operation)
{
    return wash_plate(*resident_cells, operation, microenvironment.density_names);
}

std::uint64_t Resident_Population::insert(std::span<const BioFVM::scheduled_cell> batch,
                         std::span<const BioFVM::initial_measurement> measurements)
{
    return BioFVM::insert_resident_cells(*resident_cells, batch, measurements);
}

std::vector<lineage_event> Resident_Population::advance(double t, bool track_lineage,
                                                         std::vector<Medium_Receipt>* receipts)
{
    advance_medium_schedule(*resident_field, std::round(t / steps.diffusion), receipts);
    advance_boundary_schedule(*resident_field, std::round(t / steps.diffusion));
	const auto cycle_elapsed = t - last_cell_cycle_time;
	const auto mechanics_elapsed = t - last_mechanics_time;
	const auto cycle_step = !initialized ? steps.phenotype :
	    cycle_elapsed > steps.phenotype - 0.5 * steps.diffusion ? cycle_elapsed : 0.0;
	const auto mechanics_step = !initialized ? steps.mechanics :
	    mechanics_elapsed > steps.mechanics - 0.5 * steps.diffusion ? mechanics_elapsed : 0.0;
	const bool can_emit_events = advance_resident_cells(*resident_cells, steps.diffusion, cycle_step, mechanics_step, t);
	if (cycle_step > 0.0)
		last_cell_cycle_time = t;
	if (mechanics_step > 0.0)
		last_mechanics_time = t;
	initialized = true;
    return track_lineage && can_emit_events ? drain_lineage_events(*resident_cells) :
           std::vector<lineage_event>{};
}

void Resident_Population::transfer_state(checkpoint::Archive& archive)
{
    archive.value(last_cell_cycle_time);
    archive.value(last_mechanics_time);
    auto active = static_cast<std::uint8_t>(initialized);
    archive.value(active);
    if (active > 1 || !std::isfinite(last_cell_cycle_time) || !std::isfinite(last_mechanics_time))
        throw std::runtime_error("Invalid checkpoint phase clocks");
    initialized = active != 0;
    checkpoint_resident_cells(*resident_cells, archive);
    // Keep the original checkpoint layout when no events are configured.
    if (microenvironment.options.medium_schedule.empty())
        return;
    auto next_medium = static_cast<std::uint64_t>(medium_schedule_cursor(*resident_field));
    archive.value(next_medium);
    if (next_medium > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        throw std::runtime_error("Invalid checkpoint medium schedule cursor");
    if (archive.loading())
    {
        try
        {
            restore_medium_schedule_cursor(*resident_field, static_cast<std::size_t>(next_medium));
        }
        catch (const std::out_of_range&)
        {
            throw std::runtime_error("Invalid checkpoint medium schedule cursor");
        }
    }
}

std::size_t Resident_Population::cell_count() const
{
	return resident_cell_count(*resident_cells);
}

void Resident_Population::write_snapshot(const std::string& path, double time, Async_Snapshot_Writer& writer) const
{
	auto snapshot = writer.begin_capture();
	capture_snapshot_cells(*resident_cells, snapshot, path, resident_snapshot_types);
	auto values = writer.take_field_buffer();
	values.resize(static_cast<std::size_t>(microenvironment.number_of_voxels()) * microenvironment.number_of_densities());
	download_snapshot_field(*resident_field, values);
	writer.enqueue(path, resident_snapshot_mesh, microenvironment, definitions, time,
	               std::move(snapshot), resident_snapshot_types, snapshot_format, {}, std::move(values));
}

}
