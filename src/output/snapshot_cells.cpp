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

#include "output/snapshot_cells.h"
#include "output/binary_file.h"
#include "microenvironment/matlab.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

namespace PhysiCell
{
static double radius_from_volume(double volume)
{
    return std::pow(volume / 4.188790204786391, 1.0 / 3.0);
}

static std::size_t write_cell_snapshot_column(std::span<double> output, int substrates, int type_count, int death_count,
    std::size_t slot,
    const resident_snapshot& snapshot, const std::vector<resident_type>& types,
    const Cell_Definitions& definitions, const Initial_Snapshot_Phenotype& initial_phenotype)
{
	const auto& row = snapshot.cell(slot);
	const auto& definition = definitions.ordered[row.type];
	auto& phenotype = initial_phenotype ? *initial_phenotype(slot) : definition->phenotype;
	const auto& custom = definition->custom_data;
	const auto& volume = phenotype.volume;
	const auto& motility = phenotype.motility;
	const auto& mechanics = phenotype.mechanics;
	const auto& secretion = phenotype.secretion;
	const auto& interactions = phenotype.cell_interactions;
	const auto dead = row.death >= 0;
	const auto death_index = dead ? row.death : phenotype.death.current_death_model_index;
	auto& model = dead ? phenotype.death.model(death_index) : phenotype.cycle.model();
	auto& cycle = dead ? model.data : phenotype.cycle.data;
	const auto phase = row.phase - (dead ? types[row.type].deaths[death_index].first_phase :
	    types[row.type].live_phase);
	const auto elapsed = row.elapsed;
	const auto total = row.phenotype.total;
	const auto nuclear = row.phenotype.nuclear;
	const resident_attack_state no_attack{0.0, interactions.total_damage_delivered, gpu_no_contact};
	const auto& attack = !snapshot.attacks.empty() ? snapshot.attacks[slot] : no_attack;
	const double zeros[3]{};
	std::size_t index = 0;
	const auto buffer_array = [&](const double* values, std::size_t count) {
		constexpr auto max_count = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double);
		if (count > max_count || count > output.size() - index)
			throw std::runtime_error("Cell snapshot column exceeds buffer");
		if (count > 0)
			std::memcpy(output.data() + index, values, count * sizeof(double));
		index += count;
	};
	const auto value = [&](double datum) {
		if (index == output.size())
			throw std::runtime_error("Cell snapshot column exceeds buffer");
		output[index++] = datum;
	};

	// Cell identity, geometry, and state
	const auto source = snapshot.projected.empty() ? slot : snapshot.selected_slots[slot];
	value(static_cast<double>(snapshot.id(source)));
	buffer_array(snapshot.projected.empty() ? snapshot.locations[slot].position : snapshot.projected[source].position, 3);
	value(total);
	value(definition->type);
	value(model.code);
	value(model.phases[phase].code);
	value(elapsed);
	value(nuclear);
	value(!initial_phenotype ? total - nuclear : volume.cytoplasmic);
	value(!initial_phenotype ? row.phenotype.fluid / (total + 1e-16) : volume.fluid_fraction);
	value(row.phenotype.calcified);
	buffer_array(snapshot.orientation(slot), 3);
	value(types[row.geometry_type].polarity);
	buffer_array(zeros, 3);
	value(row.pressure);
	value(static_cast<double>(row.nuclei));
	value(attack.time);
	value(false);

	// Cycle, death, and volume
	value(model.phase_links[phase].empty() ? 0.0 : cycle.exit_rate(phase));
	value(elapsed);
	value(dead);
	value(death_index);
	buffer_array(row.death_rates, death_count);
	value(row.phenotype.cytoplasmic_rate);
	value(row.phenotype.nuclear_rate);
	value(row.phenotype.fluid_rate);
	value(row.phenotype.calcification_rate);
	value(row.cytoplasmic_target);
	value(row.phenotype.target_nuclear);
	value(row.phenotype.target_fluid);
	value(row.radius);
	value(radius_from_volume(nuclear));
	value(total / radius_from_volume(total) * 3.0);

	// Mechanics
	value(mechanics.cell_cell_adhesion_strength);
	value(mechanics.cell_BM_adhesion_strength);
	value(mechanics.cell_cell_repulsion_strength);
	value(mechanics.cell_BM_repulsion_strength);
	buffer_array(mechanics.cell_adhesion_affinities.data(), type_count);
	value(mechanics.relative_maximum_adhesion_distance);
	value(mechanics.maximum_number_of_attachments);
	value(mechanics.attachment_elastic_constant);
	value(mechanics.attachment_rate);
	value(mechanics.detachment_rate);

	// Motility, secretion, and molecular state
	value(motility.is_motile && !dead);
	value(motility.persistence_time);
	value(row.speed);
	buffer_array(row.bias_direction, 3);
	value(motility.migration_bias);
	buffer_array(row.motility, 3);
	value(motility.chemotaxis_index);
	value(motility.chemotaxis_direction);
	buffer_array(motility.chemotactic_sensitivities.data(), substrates);
	buffer_array(row.secretion, substrates);
	for (int s = 0; s < substrates; ++s)
		value(dead ? secretion.uptake_rates[s] * 0.10 : secretion.uptake_rates[s]);
	buffer_array(secretion.saturation_densities.data(), substrates);
	for (int s = 0; s < substrates; ++s)
		value(dead ? 0.0 : secretion.net_export_rates[s]);
	buffer_array(phenotype.molecular.internalized_total_substrates.data(), substrates);
	buffer_array(phenotype.molecular.fraction_released_at_death.data(), substrates);
	buffer_array(phenotype.molecular.fraction_transferred_when_ingested.data(), substrates);

	// Interactions, transitions, and integrity
	value(interactions.apoptotic_phagocytosis_rate);
	value(interactions.necrotic_phagocytosis_rate);
	value(interactions.other_dead_phagocytosis_rate);
	buffer_array(interactions.live_phagocytosis_rates.data(), type_count);
	buffer_array(interactions.attack_rates.data(), type_count);
	buffer_array(interactions.immunogenicities.data(), type_count);
	double attack_id = -1.0;
	if (attack.target != gpu_no_contact)
		attack_id = snapshot.id(attack.target);
	value(attack_id);
	value(interactions.attack_damage_rate);
	value(interactions.attack_duration);
	value(attack.delivered);
	buffer_array(interactions.fusion_rates.data(), type_count);
	buffer_array(phenotype.cell_transformations.transformation_rates.data(), type_count);
	buffer_array(phenotype.cycle.asymmetric_division.asymmetric_division_probabilities.data(), type_count);
	value(row.phenotype.damage);
	value(phenotype.cell_integrity.damage_rate);
	value(phenotype.cell_integrity.damage_repair_rate);

	if (!snapshot.custom_values.empty())
	{
		const auto width = snapshot.custom_values.size() / snapshot.size();
		buffer_array(snapshot.custom_values.data() + slot * width, width);
	}
	else
	{
		const auto& schema = definitions.ordered[snapshot.cell(0).type]->custom_data;
		for (int k = 0; k < schema.scalar_count(); ++k)
			value(custom[k]);
		for (int k = 0; k < schema.vector_count(); ++k)
		{
			const auto& entry = custom.vector_value(k);
			buffer_array(entry.data(), entry.size());
		}
	}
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

// Keep the original host math for radii and surface area. Device pow() can
// differ in the last bit even with exactly the same volume inputs.
using Volume_Row = std::array<double, 21>;

void write_projected_rows(Binary_File& file, const resident_snapshot& snapshot)
{
    if (snapshot.volumes.empty())
    {
        file.write(std::span<const resident_snapshot_row>(snapshot.projected));
        return;
    }
    if (snapshot.volumes.size() != snapshot.size())
        throw std::logic_error("Incomplete snapshot volume data");
    std::vector<Volume_Row> batch(8192);
    for (std::size_t start = 0; start < snapshot.size();)
    {
        const auto count = std::min(batch.size(), snapshot.size() - start);
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto& row = snapshot.projected[start + i];
            const auto& v = snapshot.volumes[start + i];
            batch[i] = {row.id, row.position[0], row.position[1], row.position[2], v.total, row.type,
                v.nuclear, v.total - v.nuclear, v.fluid / (v.total + 1e-16),
                row.orientation[0], row.orientation[1], row.orientation[2], row.pressure,
                row.death_rates[0], row.death_rates[1], row.radius, radius_from_volume(v.nuclear),
                v.total / radius_from_volume(v.total) * 3.0, row.motility[0], row.motility[1], row.motility[2]};
        }
        file.write(std::span<const Volume_Row>(batch.data(), count));
        start += count;
    }
}
}

std::size_t write_cell_snapshot(const std::string& cell_path, const std::string& shared_path,
    std::size_t width, std::span<const std::size_t> shared_columns,
    int substrates, int type_count, int death_count, const resident_snapshot& snapshot,
    const std::vector<resident_type>& types, const Cell_Definitions& definitions,
    const Initial_Snapshot_Phenotype& initial_phenotype)
{
    const auto count = snapshot.size();
    const auto shared_width = shared_columns.size();
    const auto dense_width = width - shared_width;
    const bool projected = !snapshot.projected.empty();
    const bool imported = shared_width && !snapshot.imports.empty() && snapshot.custom_values.empty();
    const auto projected_bytes = snapshot.volumes.empty() ? sizeof(resident_snapshot_row) : sizeof(Volume_Row);
    if ((projected && dense_width * sizeof(double) != projected_bytes) ||
        (imported && dense_width != 9))
        throw std::logic_error("Compact cell layout disagrees with the snapshot schema");
    Binary_File cells(cell_path, write_matlab_header(dense_width, count, cell_path, "cells"));

    const auto rows_per_batch = std::max<std::size_t>(1, (1024 * 1024) / (width * sizeof(double)));
    const auto batch_rows = std::min(count, rows_per_batch);
    std::vector<double> batch((shared_width ? std::min<std::size_t>(batch_rows, 1) : batch_rows) * width);
    if (projected)
    {
        if (snapshot.profile_indices.size() != count || snapshot.selected_slots.size() != snapshot.cells.size())
            throw std::logic_error("Incomplete compact cell profiles");
        Binary_File profiles(shared_path);
        write_projected_rows(cells, snapshot);
        cells.finish();
        std::vector<double> values;
        values.reserve(batch_rows * shared_width);
        for (std::size_t record = 0; record < snapshot.cells.size(); ++record)
        {
            const auto written = write_cell_snapshot_column(batch, substrates, type_count, death_count,
                record, snapshot, types, definitions, initial_phenotype);
            if (written != width)
                throw std::runtime_error("Invalid cell profile width in " + shared_path);
            for (auto column : shared_columns)
                values.push_back(batch[column]);
            if (values.size() == batch_rows * shared_width)
            {
                profiles.write(std::span<const double>(values));
                values.clear();
            }
        }
        profiles.write(std::span<const double>(values));
        profiles.write(std::span<const std::uint32_t>(snapshot.profile_indices));
        profiles.finish();
        return rows_per_batch;
    }
    std::optional<Binary_File> shared;
    std::vector<double> defaults(type_count * shared_width);
    std::vector<unsigned char> has_defaults(type_count);
    std::vector<Column_Run> dense_runs, shared_runs;
    std::vector<double> dense, shared_values, overrides;
    std::vector<std::uint32_t> override_indices;
    if (shared_width)
    {
        shared.emplace(shared_path);
        shared->write(std::span<const double>(defaults));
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
                const auto& position = snapshot.locations[slot].position;
                const auto& direction = snapshot.imports[slot].orientation;
                const std::array<double, 9> data{
                    static_cast<double>(slot), position[0], position[1], position[2],
                    static_cast<double>(definitions.ordered[type]->type),
                    direction[0], direction[1], direction[2], cell.radius};
                std::memcpy(dense.data() + row * dense_width, data.data(), sizeof(data));
                if (has_defaults[type])
                    continue;
            }
            auto* values = batch.data() + (shared_width ? 0 : row * width);
            const auto written = write_cell_snapshot_column(
                std::span<double>(values, width), substrates, type_count, death_count,
                slot, snapshot, types, definitions, initial_phenotype);
            if (written != width)
                throw std::runtime_error("Invalid cell snapshot row width in " + cell_path);
            if (!shared_width)
                continue;
            if (!imported)
                for (const auto& run : dense_runs)
                    std::memcpy(dense.data() + row * dense_width + run.stored_start, values + run.logical_start,
                                run.size * sizeof(double));

            auto* type_defaults = defaults.data() + type * shared_width;
            const bool known = has_defaults[type];
            for (const auto& run : shared_runs)
            {
                const auto* source = values + run.logical_start;
                auto* reference = type_defaults + run.stored_start;
                const auto bytes = run.size * sizeof(double);
                if (!known)
                    std::memcpy(reference, source, bytes);
                else if (std::memcmp(source, reference, bytes) != 0)
                {
                    for (std::size_t offset = 0; offset < run.size; ++offset)
                    {
                        if (std::memcmp(source + offset, reference + offset, sizeof(double)) == 0)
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
            cells.write(std::span<const double>(batch.data(), rows * width));
        else
        {
            cells.write(std::span<const double>(dense.data(), rows * dense_width));
            const auto values = rows * shared_width;
            const bool sparse = overrides.size() * (sizeof(double) + sizeof(std::uint32_t)) < values * sizeof(double);
            const auto header = sparse ? static_cast<std::uint32_t>(overrides.size())
                                       : std::numeric_limits<std::uint32_t>::max();
            shared->write(std::span<const std::uint32_t>(&header, 1));
            if (sparse)
            {
                shared->write(std::span<const std::uint32_t>(override_indices));
                shared->write(std::span<const double>(overrides));
            }
            else
            {
                shared_values.resize(values);
                for (std::size_t row = 0; row < rows; ++row)
                {
                    const auto type = snapshot.cell(first + row).type;
                    std::memcpy(shared_values.data() + row * shared_width, defaults.data() + type * shared_width,
                                shared_width * sizeof(double));
                }
                for (std::size_t i = 0; i < overrides.size(); ++i)
                    shared_values[override_indices[i]] = overrides[i];
                shared->write(std::span<const double>(shared_values));
            }
        }
        first += rows;
    }
    cells.finish();
    if (shared)
    {
        shared->rewind();
        shared->write(std::span<const double>(defaults));
        shared->finish();
    }
    return rows_per_batch;
}

} // namespace PhysiCell
