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

#include "io/snapshot/observations.h"
#include "io/snapshot/observations/sinks.h"
#include "io/snapshot/snapshot_cells.h"
#include "simulation/population/snapshot.h"
#include "io/snapshot/binary_file.h"
#include "snapshot_projection.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

using namespace BioFVM;

namespace PhysiCell
{

static std::size_t write_cell_snapshot_column(std::span<real> output,
    std::size_t slot,
    const resident_snapshot& snapshot, const std::vector<resident_type>& types,
    const Cell_Definitions& definitions, const Initial_Snapshot_Phenotype& initial_phenotype,
    const Snapshot_Schema& frame)
{
	const auto& row = snapshot.cell(slot);
	const auto& definition = definitions.ordered[row.type];
	auto& phenotype = initial_phenotype ? *initial_phenotype(slot) : definition->phenotype;
	const Snapshot_Observations observations{frame};
	const Snapshot_Row context{frame, slot, definition->custom_data, &phenotype, bool(initial_phenotype),
                               types, definition->type, !snapshot.profile_indices.empty()};
	std::size_t index = 0;
	const Row_Buffer value{output, index};
	const Row_Sink emit{context, value};
	observations.visit(emit);
	return index;
}

namespace
{
struct Column_Run
{
    std::size_t logical_start, stored_start, size;
};

void add_column(std::vector<Column_Run>& runs, std::size_t column)
{
    if (runs.empty())
        runs.push_back({column, 0, 1});
    else if (auto& last = runs.back(); last.logical_start + last.size == column)
        ++last.size;
    else
        runs.push_back({column, last.stored_start + last.size, 1});
}

}

std::size_t write_cell_snapshot(const std::string& cell_path, const std::string& shared_path,
    std::size_t width, std::span<const std::size_t> shared_columns,
    int type_count, const resident_snapshot& snapshot,
    const std::vector<resident_type>& types, const Cell_Definitions& definitions,
    const Initial_Snapshot_Phenotype& initial_phenotype,
    const Snapshot_Schema& frame)
{
    const auto count = snapshot.size();
    const auto shared_width = shared_columns.size();
    const auto dense_width = width - shared_width;
    const bool projected = !snapshot.profile_indices.empty();
    const bool imported = shared_width && frame.imported;
    const auto projected_bytes = snapshot.dense_volume ? sizeof(Volume_Row) : sizeof(Projected_Row);
    if ((projected && dense_width * sizeof(real) != projected_bytes) ||
        (imported && dense_width != Imported_Row{}.size()))
        throw std::logic_error("Compact cell layout disagrees with the snapshot schema");

    constexpr std::size_t batch_bytes = 1U << 20;
    const auto rows_per_batch = std::max<std::size_t>(1, batch_bytes / (width * sizeof(real)));
    const auto batch_rows = std::min(count, rows_per_batch);
    std::vector<real> batch((shared_width ? std::min<std::size_t>(batch_rows, 1) : batch_rows) * width);
    if (projected)
    {
        if (snapshot.profile_indices.size() != count || snapshot.cells.empty())
            throw std::logic_error("Incomplete compact cell profiles");
        Binary_File profiles(shared_path);
        if (snapshot.streamed_ids.empty())
        {
            auto cells = open_matlab_matrix(cell_path, dense_width, count, "cells");
            write_projected_rows(cells, snapshot.projected, snapshot.volumes);
            cells.finish();
        }
        std::vector<real> values;
        values.reserve(batch_rows * shared_width);
        for (std::size_t record = 0; record < snapshot.cells.size(); ++record)
        {
            const auto written = write_cell_snapshot_column(batch,
                record, snapshot, types, definitions, initial_phenotype, frame);
            if (written != width)
                throw std::runtime_error("Invalid cell profile width in " + shared_path);
            for (auto column : shared_columns)
                values.push_back(batch[column]);
            if (values.size() == batch_rows * shared_width)
            {
                profiles.write(std::span<const real>(values));
                values.clear();
            }
        }
        profiles.write(std::span<const real>(values));
        profiles.write(std::span<const std::uint32_t>(snapshot.profile_indices));
        profiles.finish();
        return rows_per_batch;
    }
    auto cells = open_matlab_matrix(cell_path, dense_width, count, "cells");
    std::optional<Binary_File> shared;
    std::vector<real> defaults(type_count * shared_width);
    std::vector<unsigned char> has_defaults(type_count);
    std::vector<Column_Run> dense_runs, shared_runs;
    std::vector<real> dense, shared_values, overrides;
    std::vector<std::uint32_t> override_indices;
    if (shared_width)
    {
        shared.emplace(shared_path);
        shared->write(std::span<const real>(defaults));
        for (std::size_t column = 0; column < width; ++column)
        {
            const bool is_shared = std::binary_search(shared_columns.begin(), shared_columns.end(), column);
            add_column(is_shared ? shared_runs : dense_runs, column);
        }
        dense.resize(batch_rows * dense_width);
    }
    for (std::size_t first = 0; first < count;)
    {
        const auto rows = std::min(rows_per_batch, count - first);
        overrides.clear();
        override_indices.clear();
        const auto end = first + rows;
        for (auto slot = first; slot < end; ++slot)
        {
            const auto row = slot - first;
            const auto& cell = snapshot.cell(slot);
            const auto type = cell.type;
            if (imported)
            {
                const auto data = imported_row(snapshot, slot, definitions.ordered[type]->type);
                std::memcpy(dense.data() + row * dense_width, data.data(), sizeof(data));
                if (has_defaults[type])
                    continue;
            }
            auto* values = batch.data() + (shared_width ? 0 : row * width);
            const auto written = write_cell_snapshot_column(
                std::span<real>(values, width),
                slot, snapshot, types, definitions, initial_phenotype, frame);
            if (written != width)
                throw std::runtime_error("Invalid cell snapshot row width in " + cell_path);
            if (!shared_width)
                continue;
            if (!imported)
                for (const auto& run : dense_runs)
                    std::memcpy(dense.data() + row * dense_width + run.stored_start, values + run.logical_start,
                                run.size * sizeof(real));

            auto* type_defaults = defaults.data() + type * shared_width;
            const bool known = has_defaults[type];
            for (const auto& run : shared_runs)
            {
                const auto* source = values + run.logical_start;
                auto* reference = type_defaults + run.stored_start;
                const auto bytes = run.size * sizeof(real);
                if (!known)
                    std::memcpy(reference, source, bytes);
                else if (std::memcmp(source, reference, bytes) != 0)
                {
                    for (std::size_t offset = 0; offset < run.size; ++offset)
                    {
                        if (std::memcmp(source + offset, reference + offset, sizeof(real)) == 0)
                            continue;
                        const auto index = row * shared_width + run.stored_start + offset;
                        override_indices.push_back(static_cast<std::uint32_t>(index));
                        overrides.push_back(source[offset]);
                    }
                }
            }
            has_defaults[type] = true;
        }
        if (!shared_width)
            cells.write(std::span<const real>(batch.data(), rows * width));
        else
        {
            cells.write(std::span<const real>(dense.data(), rows * dense_width));
            const auto values = rows * shared_width;
            const bool sparse = overrides.size() * (sizeof(real) + sizeof(std::uint32_t)) < values * sizeof(real);
            const auto header = sparse ? static_cast<std::uint32_t>(overrides.size())
                                       : std::numeric_limits<std::uint32_t>::max();
            shared->write(std::span<const std::uint32_t>(&header, 1));
            if (sparse)
            {
                shared->write(std::span<const std::uint32_t>(override_indices));
                shared->write(std::span<const real>(overrides));
            }
            else
            {
                shared_values.resize(values);
                for (std::size_t row = 0; row < rows; ++row)
                {
                    const auto type = snapshot.cell(first + row).type;
                    std::memcpy(shared_values.data() + row * shared_width, defaults.data() + type * shared_width,
                                shared_width * sizeof(real));
                }
                for (std::size_t i = 0; i < overrides.size(); ++i)
                    shared_values[override_indices[i]] = overrides[i];
                shared->write(std::span<const real>(shared_values));
            }
        }
        first += rows;
    }
    cells.finish();
    if (shared)
    {
        shared->rewind();
        shared->write(std::span<const real>(defaults));
        shared->finish();
    }
    return rows_per_batch;
}

} // namespace PhysiCell
