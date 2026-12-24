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

#include "io/snapshot/snapshot_cells.h"
#include "simulation/population/snapshot.h"
#include "simulation/mechanics/contact/axial_extent.h"
#include "simulation/mechanics/plate/coating.h"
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

static std::size_t write_cell_snapshot_column(std::span<real> output, int substrates, int type_count, int death_count,
    std::size_t slot,
    const resident_snapshot& snapshot, const std::vector<resident_type>& types,
    const Cell_Definitions& definitions, const Initial_Snapshot_Phenotype& initial_phenotype, bool legacy_phase_timer,
    const Flux_Projection& projection)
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
	const double total = row.phenotype.total;
	const double nuclear = row.phenotype.nuclear;
	const resident_attack_state no_attack{0.0, real(interactions.total_damage_delivered), gpu_no_contact};
	const auto& attack = !snapshot.attacks.empty() ? snapshot.attacks[slot] : no_attack;
	const double zeros[3]{};
	std::size_t index = 0;
	const auto buffer_array = [&](const auto* values, std::size_t count) {
		constexpr auto max_count = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(real);
		if (count > max_count || count > output.size() - index)
			throw std::runtime_error("Cell snapshot column exceeds buffer");
		if (count > 0)
			std::copy_n(values, count, output.data() + index);
		index += count;
	};
	const auto value = [&](double datum) {
		if (index == output.size())
			throw std::runtime_error("Cell snapshot column exceeds buffer");
		output[index++] = datum;
	};
	const auto rule_rate = [&](resident_behavior behavior, unsigned int target, double rate) {
		return snapshot.rule_rates.resolve(slot, row.type, {behavior, target}, rate);
	};

	const auto axial = snapshot.tracks_vertical ?
		axial_extent::from_plate(snapshot.plate[slot].gap_um, total, row.radius,
		                         snapshot.tracks_spreading ? snapshot.footprints[slot].area : real(0)) :
		axial_extent{};

	// Cell identity, geometry, and state
	if (snapshot.profile_indices.empty())
	{
		value(snapshot_id_matrix_value(snapshot.id(slot)));
		for (int axis = 0; axis < 3; ++axis)
			value(axis == 2 && snapshot.tracks_vertical ? axial.center :
			      snapshot.frame.world(snapshot.locations[slot].position[axis], axis));
	}
	else
	{
		// Identity and position are dense columns and never part of a profile.
		index += 4;
	}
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
	const auto cycle_rate = model.phase_links[phase].empty() ? 0.0 : cycle.exit_rate(phase);
	value(!dead ? rule_rate(resident_behavior::cycle_entry, phase, cycle_rate) : cycle_rate);
	if (legacy_phase_timer)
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
	value(rule_rate(resident_behavior::adhesion, 0, mechanics.cell_cell_adhesion_strength));
	value(rule_rate(resident_behavior::basement_adhesion, 0, mechanics.cell_BM_adhesion_strength));
	value(rule_rate(resident_behavior::repulsion, 0, mechanics.cell_cell_repulsion_strength));
	value(rule_rate(resident_behavior::basement_repulsion, 0, mechanics.cell_BM_repulsion_strength));
	const auto* affinities = !initial_phenotype && row.affinity_profile ?
	    snapshot.affinity_profiles->data() + static_cast<std::size_t>(row.affinity_profile - 1) * type_count : nullptr;
	for (int i = 0; i < type_count; ++i)
		value(rule_rate(resident_behavior::adhesion_affinity, i,
		    affinities ? double(affinities[i]) : mechanics.cell_adhesion_affinities[i]));
	value(rule_rate(resident_behavior::adhesion_distance, 0, mechanics.relative_maximum_adhesion_distance));
	value(initial_phenotype ? double(mechanics.maximum_number_of_attachments) : double(row.attachment_limit));
	value(rule_rate(resident_behavior::spring_elasticity, 0, mechanics.attachment_elastic_constant));
	value(rule_rate(resident_behavior::attachment_rate, 0, mechanics.attachment_rate));
	value(rule_rate(resident_behavior::detachment_rate, 0, mechanics.detachment_rate));

	// Motility, secretion, and molecular state
	value(motility.is_motile && !dead);
	value(rule_rate(resident_behavior::persistence_time, 0, motility.persistence_time));
	value(row.speed);
	buffer_array(row.bias_direction, 3);
	value(rule_rate(resident_behavior::migration_bias, 0, motility.migration_bias));
	buffer_array(row.motility, 3);
	value(motility.chemotaxis_index);
	value(motility.chemotaxis_direction);
	for (int s = 0; s < substrates; ++s)
		value(rule_rate(resident_behavior::chemotaxis, s, motility.chemotactic_sensitivities[s]));
	for (int s = 0; s < substrates; ++s)
	{
		const auto base = real(secretion.secretion_rates[s]);
		const bool dynamic = !snapshot.secretion_rates.empty() && !snapshot.secretion_rates[s].empty();
		value(dynamic ? snapshot.secretion_rates[s][slot] : dead ? real(0) : base);
	}
	const auto* exchange = !initial_phenotype && row.substrate_profile ?
	    snapshot.substrate_profiles->data() + static_cast<std::size_t>(row.substrate_profile - 1) * substrates : nullptr;
	for (int s = 0; s < substrates; ++s)
	{
		const double uptake = exchange ? double(exchange[s].uptake) : secretion.uptake_rates[s];
		value(rule_rate(resident_behavior::uptake, s, dead ? uptake * 0.10 : uptake));
	}
	for (int s = 0; s < substrates; ++s)
		value(rule_rate(resident_behavior::secretion_target, s,
		    exchange ? double(exchange[s].saturation) : secretion.saturation_densities[s]));
	for (int s = 0; s < substrates; ++s)
		value(rule_rate(resident_behavior::export_rate, s,
		    dead ? 0.0 : exchange ? double(exchange[s].export_rate) : secretion.net_export_rates[s]));
	if (snapshot.internalized_substrates.empty())
		for (int s = 0; s < substrates; ++s)
			value(0.0);
	else
		buffer_array(snapshot.internalized_substrates.data() + slot * substrates, substrates);
	for (int s = 0; s < substrates; ++s)
	{
		const auto index = static_cast<std::size_t>(row.type) * substrates + s;
		value(index < snapshot.membrane_release.size() ? snapshot.membrane_release[index] : 0.0);
	}
	for (int s = 0; s < substrates; ++s)
	{
		const auto index = static_cast<std::size_t>(row.type) * substrates + s;
		value(index < snapshot.membrane_transfer.size() ? snapshot.membrane_transfer[index] : 0.0);
	}

	// Interactions, transitions, and integrity
	value(rule_rate(resident_behavior::dead_phagocytosis, 0, interactions.apoptotic_phagocytosis_rate));
	value(rule_rate(resident_behavior::dead_phagocytosis, 1, interactions.necrotic_phagocytosis_rate));
	value(rule_rate(resident_behavior::dead_phagocytosis, 2, interactions.other_dead_phagocytosis_rate));
	for (int i = 0; i < type_count; ++i)
		value(rule_rate(resident_behavior::live_phagocytosis, i, interactions.live_phagocytosis_rates[i]));
	for (int i = 0; i < type_count; ++i)
		value(rule_rate(resident_behavior::attack, i, interactions.attack_rates[i]));
	for (int i = 0; i < type_count; ++i)
		value(rule_rate(resident_behavior::immunogenicity, i, interactions.immunogenicities[i]));
	double attack_id = -1.0;
	if (attack.target != gpu_no_contact)
		attack_id = snapshot_id_matrix_value(snapshot.id(attack.target));
	value(attack_id);
	value(rule_rate(resident_behavior::attack_damage, 0, interactions.attack_damage_rate));
	value(rule_rate(resident_behavior::attack_duration, 0, interactions.attack_duration));
	value(attack.delivered);
	for (int i = 0; i < type_count; ++i)
		value(rule_rate(resident_behavior::fusion, i, interactions.fusion_rates[i]));
	for (int i = 0; i < type_count; ++i)
		value(rule_rate(resident_behavior::transformation, i, phenotype.cell_transformations.transformation_rates[i]));
	for (int i = 0; i < type_count; ++i)
		value(rule_rate(resident_behavior::asymmetric_division, i,
		    phenotype.cycle.asymmetric_division.asymmetric_division_probabilities[i]));
	value(row.phenotype.damage);
	value(row.phenotype.damage_rate);
	value(row.phenotype.repair_rate);
	for (std::size_t i = 0; i < snapshot.metabolic_columns.size(); ++i)
		value(snapshot.metabolic_rates.empty() ? 0 : snapshot.metabolic_rates[slot * snapshot.metabolic_columns.size() + i]);
	if (!snapshot.intracellular_substrates.empty())
		for (const auto& column : snapshot.metabolic_columns)
			if (column.direction == metabolic_direction::consumption)
			{
				const auto amount = snapshot.intracellular_substrates[
					slot * static_cast<std::size_t>(substrates) + column.substrate];
				value(total > 0 ? amount / (total * 1e-3) : 0);
			}
	const auto pool_width = snapshot.chemical_pool_names.size();
	for (std::size_t i = 0; i < pool_width; ++i)
		value(snapshot.chemical_amounts[slot * pool_width + i]);
	const auto flux_width = snapshot.chemical_flux_names.size();
	if (projection.selected)
	{
		for (const auto& column : projection.columns)
		{
			const auto& flux = snapshot.chemical_fluxes[slot * flux_width + column.index];
			value(column.rate ? flux.rate : flux.extent);
		}
	}
	else
	{
		for (std::size_t i = 0; i < flux_width; ++i)
		{
			const auto& flux = snapshot.chemical_fluxes[slot * flux_width + i];
			value(flux.rate);
			value(flux.extent);
		}
	}
	for (std::size_t i = 0; i < snapshot.lesion_columns.size(); ++i)
		value(snapshot.lesion_counts[slot * snapshot.lesion_columns.size() + i].count);
	for (std::size_t i = 0; i < snapshot.locus_names.size(); ++i)
	{
		const auto& state = snapshot.chromatin[slot * snapshot.locus_names.size() + i];
		value(state.accessible());
		value(state.reversible);
		value(state.persistent);
	}
	for (std::size_t i = 0; i < snapshot.production_variation_targets.size(); ++i)
	{
		const auto& state = snapshot.production_variation[slot * snapshot.production_variation_targets.size() + i];
		value(state.initialized ? real(state.activity.total_active_min) : real(0));
		value(state.initialized ? real(state.requested_fmol) : real(0));
		const auto column = snapshot.production_variation_targets[i].transcript_column;
		if (column == no_chemical_index)
			value(state.initialized ? state.capacity.multiplier : real(1));
		else
		{
			value(state.initialized && state.activity.active);
			value(state.initialized ? std::round(snapshot.chemical_amounts[slot * pool_width + column] * molecules_per_fmol) : 0);
		}
	}
	if (snapshot.tracks_replication)
	{
		const auto& state = snapshot.replication[slot];
		value(state.progress);
		value(state.incorporated);
		value(state.analog_incorporated);
		value(state.stress);
		value(state.arrested);
	}
	if (snapshot.tracks_mitosis)
	{
		const auto& m = snapshot.mitosis[slot];
		const auto& profile = snapshot.fork_profiles[snapshot.cell(slot).type];
		value(m.units);
		value(m.unattached);
		value(m.merotelic);
		value(m.errors);
		value(m.imbalance(profile.mitosis));
		value(static_cast<unsigned int>(m.outcome));
		value(m.target(profile.mitosis, profile.replication.target));
	}
	if (snapshot.tracks_damage)
		value(snapshot.dna_damage[slot].lesions);
	if (snapshot.gates_entry)
		value(snapshot.checkpoints[slot].quiescent);
	if (snapshot.tracks_forks)
	{
		const auto& sites = snapshot.forks[slot];
		const auto& profile = snapshot.fork_profiles[snapshot.cell(slot).type];
		const auto& p = profile.forks;
		value(sites.phosphorylated);
		value(sites.fired);
		value(sites.active);
		value(sites.stalled);
		value(sites.restarted);
		value(sites.collapsed);
		value(sites.completed);
		const auto target = snapshot.tracks_mitosis ?
			snapshot.mitosis[slot].target(profile.mitosis, profile.replication.target) : profile.replication.target;
		value(p.enabled() ? (target - snapshot.replication[slot].progress) / p.fmol_per_bp : 0);
		value(sites.unresolved_bp);
		value(sites.inherited_bp);
		value(sites.repaired_bp);
		value(sites.inherited_loci(p));
		value(sites.firing_time);
		value(sites.synthesis_time);
	}
	if (snapshot.tracks_labels)
	{
		const auto& detail = snapshot.labels[slot];
		value(detail.labeled);
		value(detail.first_stops);
		value(detail.first_resumed);
		value(detail.repeat_stops);
		value(detail.lost);
		value(detail.closed);
		value(detail.new_origins);
	}
	if (snapshot.tracks_response)
	{
		const auto& detail = snapshot.response[slot];
		value(detail.engaged);
		value(detail.recruited);
		value(detail.bypasses);
		value(detail.aborts);
		value(detail.bypass_bp);
		value(detail.reprimed);
		value(detail.gaps);
		value(detail.inherited);
		value(detail.filled);
		value(detail.resynthesized);
		value(detail.resected);
		value(detail.reversed);
		value(detail.protected_count);
		value(detail.restored);
		value(detail.degraded);
		value(detail.accessible);
		value(detail.nascent);
		value(detail.nascent_analog);
		value(detail.released_analog);
		value(detail.ordinary_bp);
		value(detail.cleared);
		value(detail.cleaved);
		value(detail.pending);
		value(detail.masked);
		value(detail.terminal_repairs);
		value(detail.progress_low);
		const auto& p = snapshot.fork_profiles[row.type].forks;
		for (unsigned i = 0; i < p.auxiliary_count; ++i)
		{
			value(p.auxiliary[i] == no_chemical_index ? -1.0 : double(p.auxiliary[i]));
			value(detail.residual[i]);
		}
	}
	if (snapshot.tracks_handoff)
	{
		value(snapshot.handoff[slot].waiting);
		value(snapshot.handoff[slot].returned);
	}
	if (snapshot.tracks_dormant_origins)
		value(snapshot.dormant_origins[slot]);
	if (snapshot.tracks_fork_recovery)
	{
		const auto& recovery = snapshot.fork_recovery[slot];
		value(recovery.shortage);
		value(recovery.analog_blocked);
		const auto& p = snapshot.fork_profiles[row.type].forks.recovery;
		value(recovery.residual.nucleotide);
		value(recovery.residual.product);
		value(recovery.residual.incorporated);
		value(recovery.residual.analog);
		value(p.free_column == no_chemical_index ? -1.0 : p.free_column + (p.membrane_free ? pool_width : 0));
		value(p.product_column == no_chemical_index ? -1.0 : double(p.product_column));
	}
	if (snapshot.tracks_apoptosis)
	{
		const auto& state = snapshot.apoptosis[slot];
		value(state.cleaved_fraction());
		value(state.commitment_time);
		value(state.pending());
	}
	if (snapshot.tracks_contacts)
		value(snapshot.membrane_contacts[slot]);
	if (snapshot.tracks_protein_growth)
		value(snapshot.pending_solid[slot]);
	if (snapshot.tracks_maintenance)
		value(snapshot.maintenance_history[slot]);
	if (snapshot.tracks_atp)
		for (unsigned int i = 0; i < resident_atp_columns; ++i)
			value(snapshot.atp_rates.empty() ? 0 : snapshot.atp_rates[slot * resident_atp_columns + i]);
	if (snapshot.tracks_buffer)
		value(snapshot.buffer_ph.empty() ? 0 : snapshot.buffer_ph[slot]);
	if (snapshot.tracks_biosynthesis)
		for (unsigned int i = 0; i < resident_biosynthesis_columns; ++i)
			value(snapshot.biosynthesis_rates.empty() ? 0 :
				snapshot.biosynthesis_rates[slot * resident_biosynthesis_columns + i]);
	if (snapshot.tracks_hypoxia)
		value(snapshot.hypoxia_memory[slot]);
	if (snapshot.tracks_plate)
	{
		const auto& pose = snapshot.plate[slot];
		value(pose.gap_um);
		value(pose.attached);
		value(pose.gap_um == 0);
		if (snapshot.tracks_vertical) value(axial.half_height);
		if (snapshot.tracks_extrusion) value(snapshot.extrusion[slot].remaining_um);
	}
	if (snapshot.tracks_spreading)
	{
		const auto& footprint = snapshot.footprints[slot];
		value(footprint.area);
		value(footprint.area > 0 ? total / footprint.area : 0);
		value(footprint.radius());
		value(footprint.traction);
		if (snapshot.coating.radius_um > 0)
			value(coated_fraction(snapshot.coating, snapshot.frame, snapshot.locations[slot].position, footprint.radius()));
	}
	if (snapshot.tracks_sheet)
	{
		const auto& cell = snapshot.sheet[slot];
		value(cell.boundary.area);
		value(cell.boundary.perimeter);
		value(cell.boundary.free_length);
		value(cell.boundary.contacts);
		value(cell.elastic_pN.x);
		value(cell.elastic_pN.y);
		value(cell.propulsion_pN.x);
		value(cell.propulsion_pN.y);
		value(row.previous_velocity[0]);
		value(row.previous_velocity[1]);
		if (snapshot.tracks_basal_fibers)
		{
			value(cell.fibers.recruitment);
			value(cell.fibers.edge_load_pN);
			value(cell.fibers.crawl_pN.x);
			value(cell.fibers.crawl_pN.y);
			value(cell.fibers.aligned_pN);
			value(cell.fibers.isotropic_pN);
			value(cell.substrate_reaction_pN.x);
			value(cell.substrate_reaction_pN.y);
		}
		if (snapshot.tracks_anchorage)
		{
			value(cell.local_area_um2);
			value(cell.drag_pN_min_per_um);
		}
	}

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

}

std::size_t write_cell_snapshot(const std::string& cell_path, const std::string& shared_path,
    std::size_t width, std::span<const std::size_t> shared_columns,
    int substrates, int type_count, int death_count, const resident_snapshot& snapshot,
    const std::vector<resident_type>& types, const Cell_Definitions& definitions,
    const Initial_Snapshot_Phenotype& initial_phenotype, bool legacy_phase_timer,
    const Flux_Projection& projection)
{
    const auto count = snapshot.size();
    const auto shared_width = shared_columns.size();
    const auto dense_width = width - shared_width;
    const bool projected = !snapshot.profile_indices.empty();
    const bool imported = shared_width && snapshot.imports_share_type_defaults();
    const auto projected_bytes = snapshot.dense_volume ? sizeof(Volume_Row) : sizeof(Projected_Row);
    if ((projected && dense_width * sizeof(real) != projected_bytes) ||
        (imported && dense_width != 9))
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
            const auto written = write_cell_snapshot_column(batch, substrates, type_count, death_count,
                record, snapshot, types, definitions, initial_phenotype, legacy_phase_timer, projection);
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
                const auto& position = snapshot.locations[slot].position;
                const auto* direction = snapshot.orientation(slot);
                const std::array<real, 9> data{
                    snapshot_id_matrix_value(snapshot.id(slot)), static_cast<real>(snapshot.frame.world(position[0], 0)),
                    static_cast<real>(snapshot.frame.world(position[1], 1)), static_cast<real>(snapshot.frame.world(position[2], 2)),
                    static_cast<real>(definitions.ordered[type]->type), static_cast<real>(direction[0]),
                    static_cast<real>(direction[1]), static_cast<real>(direction[2]), static_cast<real>(cell.radius)};
                std::memcpy(dense.data() + row * dense_width, data.data(), sizeof(data));
                if (has_defaults[type])
                    continue;
            }
            auto* values = batch.data() + (shared_width ? 0 : row * width);
            const auto written = write_cell_snapshot_column(
                std::span<real>(values, width), substrates, type_count, death_count,
                slot, snapshot, types, definitions, initial_phenotype, legacy_phase_timer, projection);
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
