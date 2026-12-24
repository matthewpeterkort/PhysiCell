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

#include "snapshot_cells.h"
#include "simulation/population/snapshot.h"
#include "binary_file.h"
#include "snapshot_projection.h"
#include "simulation/cell/model/model.h"
#include "io/snapshot/snapshot_paths.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>


using namespace BioFVM;

namespace PhysiCell
{
namespace
{
struct Snapshot_Label
{
    std::string name, units;
    int index, size;
    bool shared_by_type;
};

// The owning run holds the directory lease until the writer has drained.
class Json_Publication
{
    std::filesystem::path destination;
    std::filesystem::path staged;
    std::ofstream output;

public:
    explicit Json_Publication(const std::string& path)
        : destination(path),
          staged(destination.parent_path() / output_reservation / destination.filename()),
          output(staged)
    {
        if (!output)
            throw std::runtime_error("Cannot stage output JSON " + path);
    }

    ~Json_Publication()
    {
        if (output.is_open())
            output.close();
        std::error_code ignored;
        std::filesystem::remove(staged, ignored);
    }

    std::ostream& stream() { return output; }

    void publish()
    {
        output.close();
        if (!output)
            throw std::runtime_error("Cannot write output JSON " + destination.string());
        std::filesystem::rename(staged, destination);
    }
};

static void write_json_string(std::ostream& output, std::string_view value)
{
    static constexpr std::string_view hex = "0123456789abcdef";
    output.put('"');
    for (const unsigned char character : value)
    {
        if (character == '"' || character == '\\')
            output << '\\' << character;
        else if (character < 0x20)
            output << "\\u00" << hex[character >> 4] << hex[character & 0xf];
        else
            output.put(static_cast<char>(character));
    }
    output.put('"');
}

static void write_json_numbers(std::ostream& output, const std::vector<double>& numbers)
{
    output << '[';
    for (std::size_t i = 0; i < numbers.size(); ++i)
    {
        if (i)
            output << ',';
        output << numbers[i];
    }
    output << ']';
}

} // namespace

void write_run_summary(const std::string& path, const Run_Summary& summary)
{
    Json_Publication publication(path);
    auto& output = publication.stream();
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10) << std::boolalpha;
    output << "{\n  \"schema_version\": 1,\n  \"simulation_time\": " << summary.simulation_time
           << ",\n  \"time_units\": ";
    write_json_string(output, summary.time_units);
    output << ",\n  \"cell_count\": " << summary.cell_count
           << ",\n  \"simulation_wall_seconds\": " << summary.simulation_wall_seconds
           << ",\n  \"snapshots\": " << summary.snapshots << "\n}\n";
    publication.publish();
}

static Cartesian_Mesh liquid_mesh(const Cartesian_Mesh& initial, const fluid_snapshot& fluid)
{
    auto mesh = initial;
    const auto depth = fluid.depth_um();
    mesh.dz = depth / mesh.z_coordinates.size();
    mesh.dV = fluid.volume_ml * 1e12 / mesh.voxel_count();
    mesh.bounding_box[2] = mesh.z_coordinates.size() > 1 ? 0 : -depth / 2;
    mesh.bounding_box[5] = mesh.bounding_box[2] + depth;
    for (std::size_t z = 0; z < mesh.z_coordinates.size(); ++z)
        mesh.z_coordinates[z] = mesh.bounding_box[2] + (z + 0.5) * mesh.dz;
    mesh.uniform_mesh = mesh.dx == mesh.dy && mesh.dx == mesh.dz;
    return mesh;
}

void save_snapshot(const std::string& base, const std::string& mesh_path, const Microenvironment& field,
    const Cell_Definitions& definitions, double time, const resident_snapshot& snapshot,
    const std::vector<resident_type>& types, Snapshot_Format format,
    const Initial_Snapshot_Phenotype& initial_phenotype,
    std::span<const real> captured_field, const Flux_Columns& flux_columns)
{
    const int m = field.number_of_densities();
    const int n = definitions.ordered.size();
    const auto& schema =
        *definitions.ordered[snapshot.size() ? snapshot.cell(0).type : 0];
    const int nd = schema.phenotype.death.rates.size();
    const bool imported = snapshot.imports_share_type_defaults();
    const bool projected = !snapshot.profile_indices.empty() || imported;
    const bool shared_volume = projected && !snapshot.dense_volume;
    const bool compact = format == Snapshot_Format::compact;
    int width = 0;
    std::vector<Snapshot_Label> labels;
    const auto add = [&](std::string name, std::string units, int size, std::optional<bool> shared = {}) {
        labels.push_back({std::move(name), std::move(units), width, size, shared.value_or(projected)});
        width += size;
    };
    add("ID", "none", 1, false);
    add("position", "microns", 3, false);
    add("total_volume", "cubic microns", 1, shared_volume);
    add("cell_type", "none", 1, false);
    add("cycle_model", "none", 1);
    add("current_phase", "none", 1);
    add("elapsed_time_in_phase", "min", 1);
    add("nuclear_volume", "cubic microns", 1, shared_volume);
    add("cytoplasmic_volume", "cubic microns", 1, shared_volume);
    add("fluid_fraction", "none", 1, shared_volume);
    add("calcified_fraction", "none", 1);
    add("orientation", "none", 3, false);
    add("polarity", "none", 1, true);
    add("velocity", "micron/min", 3, true);
    add("pressure", "none", 1, imported);
    add("number_of_nuclei", "none", 1);
    add("total_attack_time", "min", 1);
    add("contact_with_basement_membrane", "none", 1, true);
    add("current_cycle_phase_exit_rate", "1/min", 1);
    if (!compact)
        add("elapsed_time_in_phase", "min", 1);
    add("dead", "none", 1);
    add("current_death_model", "none", 1);
    add("death_rates", "1/min", nd, imported);
    add("cytoplasmic_biomass_change_rate", "1/min", 1);
    add("nuclear_biomass_change_rate", "1/min", 1);
    add("fluid_change_rate", "1/min", 1);
    add("calcification_rate", "1/min", 1);
    add("target_solid_cytoplasmic", "cubic microns", 1);
    add("target_solid_nuclear", "cubic microns", 1);
    add("target_fluid_fraction", "none", 1);
    add("radius", "microns", 1, false);
    add("nuclear_radius", "microns", 1, shared_volume);
    add("surface_area", "square microns", 1, shared_volume);
    add("cell_cell_adhesion_strength", "micron/min", 1, true);
    add("cell_BM_adhesion_strength", "micron/min", 1, true);
    add("cell_cell_repulsion_strength", "micron/min", 1, true);
    add("cell_BM_repulsion_strength", "micron/min", 1, true);
    add("cell_adhesion_affinities", "none", n, true);
    add("relative_maximum_adhesion_distance", "none", 1, true);
    add("maximum_number_of_attachments", "none", 1, true);
    add("attachment_elastic_constant", "1/min", 1, true);
    add("attachment_rate", "1/min", 1, true);
    add("detachment_rate", "1/min", 1, true);
    add("is_motile", "none", 1);
    add("persistence_time", "min", 1, true);
    add("migration_speed", "micron/min", 1);
    add("migration_bias_direction", "none", 3);
    add("migration_bias", "none", 1, true);
    add("motility_vector", "micron/min", 3, imported);
    add("chemotaxis_index", "none", 1, true);
    add("chemotaxis_direction", "none", 1, true);
    add("chemotactic_sensitivities", "none", m, true);
    add("secretion_rates", "1/min", m);
    add("uptake_rates", "1/min", m);
    add("saturation_densities", "stuff/cubic micron", m, true);
    add("net_export_rates", "stuff/min", m);
    add("internalized_total_substrates", "stuff", m, true);
    add("fraction_released_at_death", "none", m, true);
    add("fraction_transferred_when_ingested", "none", m, true);
    add("apoptotic_phagocytosis_rate", "1/min", 1, true);
    add("necrotic_phagocytosis_rate", "1/min", 1, true);
    add("other_dead_phagocytosis_rate", "1/min", 1, true);
    add("live_phagocytosis_rates", "1/min", n, true);
    add("attack_rates", "1/min", n, true);
    add("immunogenicities", "none", n, true);
    add("attack_target", "none", 1);
    add("attack_damage_rate", "1/min", 1, true);
    add("attack_duration", "min", 1, true);
    add("attack_total_damage_delivered", "none", 1);
    add("fusion_rates", "1/min", n, true);
    add("transformation_rates", "1/min", n, true);
    add("asymmetric_division_probabilities", "none", n, true);
    add("damage", "none", 1);
    add("damage_rate", "1/min", 1, true);
    add("damage_repair_rate", "1/min", 1, true);
    for (const auto& column : snapshot.metabolic_columns)
        add(column.name(field.density_names[column.substrate]), "fmol/min", 1);
    if (!snapshot.membrane_release.empty())
        for (const auto& column : snapshot.metabolic_columns)
            if (column.direction == metabolic_direction::consumption)
                add("intracellular_" + field.density_names[column.substrate], "mM", 1);
    for (const auto& name : snapshot.chemical_pool_names)
        add("chemical_pool_" + name, "fmol", 1);
    const Flux_Projection projection(snapshot.chemical_flux_names, flux_columns);
    if (projection.selected)
    {
        for (const auto& column : projection.columns)
            add(column.label, column.rate ? "fmol/min" : "fmol", 1);
    }
    else
    {
        for (const auto& name : snapshot.chemical_flux_names)
        {
            add("chemical_rate_" + name, "fmol/min", 1);
            add("chemical_extent_" + name, "fmol", 1);
        }
    }
    for (const auto& column : snapshot.lesion_columns)
        add(column, column.starts_with("repair_carrier_") ? "fmol" : "lesions", 1);
    for (const auto& locus : snapshot.locus_names)
    {
        add("chromatin_accessible_" + locus, "none", 1);
        add("chromatin_reversible_" + locus, "none", 1);
        add("chromatin_persistent_" + locus, "none", 1);
    }
    for (const auto& target : snapshot.production_variation_targets)
    {
        if (target.transcript_column != no_chemical_index)
        {
            add("transcription_active_time_" + target.name + "_min", "min", 1);
            add("transcription_requested_" + target.name + "_fmol", "fmol", 1);
            add("promoter_on_" + target.name, "none", 1);
            add("transcript_molecules_" + target.name, "molecules", 1);
            continue;
        }
        add("translation_active_time_" + target.name + "_min", "min", 1);
        add("translation_requested_" + target.name + "_fmol", "fmol", 1);
        add("expression_capacity_" + target.name, "none", 1);
    }
    if (snapshot.tracks_replication)
    {
        add("replication_progress", "fmol", 1);
        add("dna_nucleotide", "fmol", 1);
        add("dna_analog", "fmol", 1);
        add("replication_stress", "none", 1);
        add("replication_arrested", "none", 1);
    }
    if (snapshot.tracks_mitosis)
    {
        for (const auto* label : {"chromosome_units", "unattached_units", "merotelic_units",
                                  "missegregated_units", "chromosome_imbalance"})
            add(label, "groups", 1);
        add("mitotic_outcome", "none", 1);
        add("replication_target", "fmol", 1);
    }
    if (snapshot.tracks_damage)
        add("dna_lesions", "lesions", 1);
    if (snapshot.gates_entry)
        add("quiescent", "none", 1);
    if (snapshot.tracks_forks)
    {
        add("mcm_phosphorylated_fraction", "none", 1);
        add("fired_origins", "origins", 1);
        for (const auto* name : {"active_forks", "stalled_forks", "restarted_forks", "collapsed_forks", "completed_forks"})
            add(name, "forks", 1);
        for (const auto* name : {"remaining_template_bp", "unresolved_bp", "inherited_bp", "gap_filled_bp"})
            add(name, "bp", 1);
        add("inherited_loci", "loci", 1);
        add("origin_firing_time", "min", 1);
        add("synthesis_onset_time", "min", 1);
    }
    if (snapshot.tracks_labels)
    {
        add("pulse_labeled", "forks", 1);
        add("pulse_first_stops", "forks", 1);
        add("pulse_first_resumed", "forks", 1);
        add("pulse_repeat_stops", "forks", 1);
        add("pulse_lost", "forks", 1);
        add("pulse_closed", "forks", 1);
        add("pulse_new_origins", "origins", 1);
    }
    if (snapshot.tracks_response)
    {
        add("fork_engaged", "forks", 1);
        add("fork_recruited", "forks", 1);
        add("fork_bypasses", "forks", 1);
        add("fork_aborts", "forks", 1);
        add("fork_bypass_bp", "bp", 1);
        add("fork_reprimed", "forks", 1);
        add("fork_gaps", "bp", 1);
        add("fork_inherited", "bp", 1);
        add("fork_filled", "bp", 1);
        add("fork_resynthesized", "bp", 1);
        add("fork_resected", "bp", 1);
        add("fork_reversed", "forks", 1);
        add("fork_protected_count", "forks", 1);
        add("fork_restored", "forks", 1);
        add("fork_degraded", "bp", 1);
        add("fork_accessible", "bp", 1);
        add("fork_nascent", "fmol", 1);
        add("fork_nascent_analog", "fmol", 1);
        add("fork_released_analog", "fmol", 1);
        add("fork_ordinary_bp", "bp", 1);
        add("fork_cleared", "forks", 1);
        add("fork_cleaved", "forks", 1);
        add("fork_pending_extension", "forks", 1);
        add("fork_masked_total", "forks", 1);
        add("fork_terminal_repairs", "forks", 1);
        add("fork_progress_remainder", "fmol", 1);
        for (unsigned i = 0; i < BioFVM::fork_parameters::auxiliary_count; ++i)
        {
            add("fork_aux_index_" + std::to_string(i), "none", 1);
            add("fork_aux_remainder_" + std::to_string(i), "fmol", 1);
        }
    }
    if (snapshot.tracks_handoff)
    {
        add("fork_handoff_waiting", "forks", 1);
        add("fork_handoff_returned", "forks", 1);
    }
    if (snapshot.tracks_dormant_origins)
        add("fired_dormant_origins", "origins", 1);
    if (snapshot.tracks_fork_recovery)
    {
        add("nucleotide_starved_forks", "forks", 1);
        add("analog_blocked_forks", "forks", 1);
        for (const auto* name : {"repair_free_remainder", "repair_product_remainder",
                                 "repair_natural_remainder", "repair_analog_remainder"})
            add(name, "fmol", 1);
        add("repair_free_index", "none", 1);
        add("repair_product_index", "none", 1);
    }
    if (snapshot.tracks_apoptosis)
    {
        add("cleaved_target_fraction", "none", 1);
        add("apoptosis_commitment_time", "min", 1);
        add("apoptosis_pending", "none", 1);
    }
    if (snapshot.tracks_contacts)
        add("membrane_contacts", "cells", 1);
    if (snapshot.tracks_protein_growth)
        add("pending_protein_solid", "um^3", 1);
    if (snapshot.tracks_maintenance)
        add("maintenance_shortfall_history", "none", 1);
    if (snapshot.tracks_atp)
    {
        add("atp_oxidative", "fmol/min", 1);
        add("atp_glycolytic", "fmol/min", 1);
        add("atp_total", "fmol/min", 1);
        add("oxygen_atp_linked", "fmol/min", 1);
        add("oxygen_leak", "fmol/min", 1);
        add("oxygen_unassigned", "fmol/min", 1);
    }
    if (snapshot.tracks_buffer)
        add("extracellular_ph", "none", 1);
    if (snapshot.tracks_biosynthesis)
    {
        add("biomass_produced", "fmol/min", 1);
        add("biomass_maintenance_satisfied", "none", 1);
        add("biomass_maintenance_shortfall", "fmol/min", 1);
    }
    if (snapshot.tracks_hypoxia)
        add("hypoxia_memory", "none", 1);
    if (snapshot.tracks_plate)
    {
        add("plate_gap_um", "micron", 1);
        add("plate_attached", "none", 1);
        add("plate_floor_contact", "none", 1);
        if (snapshot.tracks_vertical) add("plate_half_height_um", "micron", 1);
        if (snapshot.tracks_extrusion) add("extrusion_remaining_um", "micron", 1);
    }
    if (snapshot.tracks_spreading)
    {
        add("plate_area_um2", "micron^2", 1);
        add("plate_height_um", "micron", 1);
        add("mechanical_radius_um", "micron", 1);
        add("plate_traction_pN", "pN", 1);
        if (snapshot.coating.radius_um > 0) add("plate_coated_fraction", "none", 1);
    }
    if (snapshot.tracks_sheet)
    {
        add("sheet_area_um2", "micron^2", 1);
        add("sheet_perimeter_um", "micron", 1);
        add("sheet_free_edge_um", "micron", 1);
        add("sheet_neighbors", "cells", 1);
        add("sheet_elastic_force_pN", "pN", 2);
        add("sheet_edge_drive_pN", "pN", 2);
        add("sheet_step_velocity_um_min", "micron/min", 2);
        if (snapshot.tracks_basal_fibers)
        {
            add("sheet_fiber_recruitment", "none", 1);
            add("sheet_edge_load_pN", "pN", 1);
            add("sheet_crawl_force_pN", "pN", 2);
            add("sheet_aligned_load_pN", "pN", 1);
            add("sheet_isotropic_load_pN", "pN", 1);
            add("sheet_substrate_reaction_pN", "pN", 2);
        }
        if (snapshot.tracks_anchorage)
        {
            add("sheet_local_area_um2", "micron^2", 1);
            add("sheet_drag_pN_min_per_um", "pN min/micron", 1);
        }
    }
    const auto& custom = schema.custom_data;
    for (int i = 0; i < custom.scalar_count(); ++i)
    {
        const auto& entry = custom.scalar_metadata(i);
        add(entry.name, entry.units, 1);
    }
    for (int i = 0; i < custom.vector_count(); ++i)
    {
        const auto& entry = custom.vector_metadata(i);
        add(entry.name, entry.units, custom.vector_value(i).size());
    }

    const auto cell_path = snapshot_paths::path(base, snapshot_paths::File::cells);
    const auto field_path = snapshot_paths::path(base, compact ? snapshot_paths::File::concentrations : snapshot_paths::File::legacy_field);
    const auto policy = snapshot.size() >= 65536 ? std::launch::async : std::launch::deferred;
    auto graphs = std::async(policy, [&] { return write_snapshot_graphs(snapshot, base, format); });
    const auto& plan = field.options.fluid;
    const auto liquid = snapshot.fluid.volume_ml ? snapshot.fluid : fluid_snapshot{plan.initial_ml, plan.area_um2, 0};
    const auto cell_columns = snapshot_paths::path(base, snapshot_paths::File::well_columns);
    if (plan.floor.wet_columns) write_wet_columns(cell_columns, snapshot, plan.column_fraction);
    const auto bath = snapshot_paths::path(base, snapshot_paths::File::extracellular);
    if (plan.chemistry.enabled())
        write_extracellular(bath, plan.chemistry, snapshot.extracellular, field.mesh.voxel_count(), plan.layers);
    std::optional<Cartesian_Mesh> captured_mesh;
    if (liquid.volume_ml) captured_mesh.emplace(liquid_mesh(field.mesh, liquid));
    if (captured_mesh && plan.floor.wet_columns) captured_mesh->uniform_mesh = false;
    const auto& mesh = captured_mesh ? *captured_mesh : field.mesh;
    const auto frame_mesh = snapshot_paths::path(base, snapshot_paths::File::mesh);
    if (!compact && (captured_mesh || mesh_path == frame_mesh))
        write_snapshot_mesh(frame_mesh, mesh, plan.column_fraction);
    const auto field_layout = write_snapshot_field(field_path, mesh, m, captured_field, format, plan.column_fraction);
    std::vector<std::size_t> shared_columns;
    if (compact)
        for (const auto& label : labels)
            if (label.shared_by_type)
                for (int index = label.index; index < label.index + label.size; ++index)
                    shared_columns.push_back(index);
    const bool profiles = !snapshot.profile_indices.empty();
    const auto shared_path = snapshot_paths::path(base, profiles ? snapshot_paths::File::profiles : snapshot_paths::File::defaults);
    const auto rows_per_batch = write_cell_snapshot(cell_path, shared_path, width, shared_columns,
        m, n, nd, snapshot, types, definitions, initial_phenotype, !compact, projection);
    const auto exact_ids = write_snapshot_ids(base, snapshot);
    const auto graph_files = graphs.get();

    const auto manifest_path = snapshot_paths::path(base, snapshot_paths::File::manifest);
    Json_Publication publication(manifest_path);
    auto& output = publication.stream();
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10) << std::boolalpha;
    const auto string = [&](std::string_view value) { write_json_string(output, value); };
    const auto filename = [&](const std::string& path) {
        const auto directory = std::filesystem::absolute(manifest_path).parent_path().lexically_normal();
        string(std::filesystem::absolute(path)
                   .lexically_normal()
                   .lexically_relative(directory)
                   .generic_string());
    };
    output << "{\n  \"schema_version\": " << (projection.selected ? 5 : compact ? 4 : 1)
           << ",\n  \"simulation_time\": " << time << ",\n  \"time_units\": ";
    string(field.time_units);
    output << ",\n  \"program\": {\"name\": \"PhysiCell\", \"version\": ";
    string(PhysiCell_Version);
    output << ", \"citation_doi\": \"10.1371/journal.pcbi.1005991\"},";
    output << "\n  \"mesh\": {";
    if (compact)
        output << std::showpoint << "\"voxel_volume\": " << mesh.dV << ", ";
    else
    {
        output << "\"file\": ";
        filename(captured_mesh ? frame_mesh : mesh_path);
        output << ", ";
    }
    output << "\"units\": ";
    string(mesh.units);
    output << ", \"uniform\": " << mesh.uniform_mesh << ", \"regular\": " << mesh.regular_mesh
           << ", \"bounding_box\": ";
    write_json_numbers(output, mesh.bounding_box);
    output << ", \"x_coordinates\": ";
    write_json_numbers(output, mesh.x_coordinates);
    output << ", \"y_coordinates\": ";
    write_json_numbers(output, mesh.y_coordinates);
    output << ", \"z_coordinates\": ";
    write_json_numbers(output, mesh.z_coordinates);
    output << std::noshowpoint;
    output << "},\n  \"fields\": {\"file\": ";
    filename(field_path);
    if (compact)
    {
        output << ", \"layout\": ";
        string(field_layout);
    }
    output << ", \"domain\": ";
    string(field.name);
    output << ", \"substrates\": [";
    for (int i = 0; i < m; ++i)
    {
        output << (i ? ",\n    " : "\n    ") << "{\"name\": ";
        string(field.density_names[i]);
        output << ", \"units\": ";
        string(field.density_units[i]);
        output << ", \"index\": " << i + 4 << ", \"diffusion_coefficient\": "
               << field.diffusion_coefficients[i] << ", \"decay_rate\": " << field.decay_rates[i] << '}';
    }
    output << "\n  ]},\n";
    if (liquid.volume_ml)
    {
        output << "  \"well_fluid\": {\"volume_ml\": " << liquid.volume_ml << ", \"area_um2\": " << liquid.area_um2
               << ", \"depth_um\": " << liquid.depth_um() << ", \"events_applied\": " << liquid.cursor;
        if (plan.floor.wet_columns)
        {
            output << ", \"cell_columns\": {\"layout\": \"u32-le-v1\", \"file\": ";
            filename(cell_columns);
            output << "}, \"column_fraction\": [";
            for (std::size_t i = 0; i < plan.column_fraction.size(); ++i)
            {
                if (i) output << ',';
                output << plan.column_fraction[i];
            }
            output << ']';
            if (plan.floor.radius)
                output << ", \"disk\": {\"center_um\": [" << plan.floor.center_x << ',' << plan.floor.center_y
                       << "], \"radius_um\": " << plan.floor.radius << '}';
        }
        if (plan.chemistry.enabled())
        {
            output << ", \"chemistry\": {\"layout\": \"plate-then-extent-f64-le-v1\", \"file\": ";
            filename(bath);
            output << ", \"sites\": [";
            for (std::size_t i = 0; i < plan.chemistry.sites.size(); ++i)
            {
                if (i) output << ',';
                string(plan.chemistry.sites[i]);
            }
            output << "], \"channels\": [";
            for (std::size_t i = 0; i < plan.chemistry.channels.size(); ++i)
            {
                if (i) output << ',';
                string(plan.chemistry.channels[i]);
            }
            output << "]}";
        }
        if (!plan.gases.empty())
        {
            output << ", \"gas_net_fmol\": {";
            for (std::size_t i = 0; i < plan.gases.size(); ++i)
            {
                if (i) output << ", ";
                string(field.density_names[plan.gases[i].substrate]);
                output << ": " << (snapshot.gas_net_fmol.empty() ? 0 : snapshot.gas_net_fmol.at(i));
            }
            output << '}';
        }
        output << "},\n";
    }
    if (snapshot.medium_changes_applied)
        output << "  \"medium_changes_applied\": " << snapshot.medium_changes_applied << ",\n";
    if (projection.selected)
    {
        struct Total { double rate{}, extent{}; };
        const auto width = snapshot.chemical_flux_names.size();
        std::vector<Total> sums(width);
        for (std::size_t slot = 0; slot < snapshot.size(); ++slot)
            for (std::size_t i = 0; i < width; ++i)
            {
                const auto& flux = snapshot.chemical_fluxes[slot * width + i];
                sums[i].rate += flux.rate;
                sums[i].extent += flux.extent;
            }
        output << "  \"resident_flux_totals\": {";
        for (std::size_t i = 0; i < width; ++i)
        {
            if (i) output << ", ";
            string(snapshot.chemical_flux_names[i]);
            output << ": {\"rate_fmol_per_min\": " << sums[i].rate
                   << ", \"extent_fmol\": " << sums[i].extent << '}';
        }
        output << "},\n";
    }
    if (!snapshot.chemical_removed.empty())
    {
        output << "  \"removed_chemistry_fmol\": {";
        std::size_t i = 0;
        const auto amount = [&](const std::string& name) {
            if (i > 0)
                output << ", ";
            string(name);
            output << ": " << snapshot.chemical_removed[i++];
        };
        for (const auto& name : snapshot.chemical_pool_names)
            amount("chemical_pool_" + name);
        if (!snapshot.membrane_release.empty())
            for (const auto& name : field.density_names)
                amount("membrane_" + name);
        if (snapshot.tracks_replication)
        {
            amount("dna_nucleotide");
            amount("dna_analog");
        }
        for (const auto& name : snapshot.chemical_flux_names)
            amount("chemical_extent_" + name);
        output << "},\n";
    }
    output << "  \"cells\": {\"file\": ";
    filename(cell_path);
    output << ", \"count\": " << snapshot.size() << ", \"width\": " << width << ", \"scalar_type\": ";
    string(sizeof(real) == 4 ? "f32-le" : "f64-le");
    output << ", \"exact_ids\": {\"ID\": {\"file\": ";
    filename(exact_ids.cells);
    output << ", \"layout\": \"u64-le\", \"count\": " << snapshot.size() << '}';
    if (exact_ids.attack_target_count)
    {
        output << ", \"attack_target\": {\"file\": ";
        filename(exact_ids.attack_targets);
        output << ", \"layout\": \"row-u32-id-u64-le\", \"count\": "
               << exact_ids.attack_target_count << '}';
    }
    output << '}';
    if (compact)
    {
        output << (profiles ? ", \"profiles\": {\"file\": " : ", \"type_defaults\": {\"file\": ");
        filename(shared_path);
        if (profiles)
        {
            output << ", \"count\": " << snapshot.cells.size() << ", \"layout\": ";
            string(sizeof(real) == 4 ? "rows-f32-le-then-indices-u32-le"
                                     : "rows-f64-le-then-indices-u32-le");
        }
        else
            output << ", \"rows_per_batch\": " << rows_per_batch;
        output << ", \"columns\": [";
        for (std::size_t i = 0; i < shared_columns.size(); ++i)
            output << (i ? ", " : "") << shared_columns[i];
        output << "]}";
    }
    if (snapshot.tracks_lineage)
    {
        static_assert(sizeof(lineage_entry) == 3 * sizeof(std::uint64_t));
        const auto path = snapshot_paths::path(base, snapshot_paths::File::lineage);
        Binary_File lineage(path);
        lineage.write(std::span<const lineage_entry>(snapshot.ancestry));
        lineage.finish();
        output << ", \"lineage\": ";
        filename(path);
    }
    output << ", \"types\": [";
    for (int i = 0; i < n; ++i)
    {
        const auto& type = *definitions.ordered[i];
        output << (i ? ", " : "") << "{\"index\": " << i << ", \"id\": " << type.type << ", \"name\": ";
        string(type.name);
        output << '}';
    }
    output << "], \"columns\": [";
    for (std::size_t i = 0; i < labels.size(); ++i)
    {
        const auto& label = labels[i];
        output << (i ? ",\n    " : "\n    ") << "{\"name\": ";
        string(label.name);
        output << ", \"units\": ";
        string(label.units);
        output << ", \"index\": " << label.index << ", \"size\": " << label.size << '}';
    }
    const auto graph_file = [&](const std::string& path) {
        if (path.empty())
            output << "null";
        else
            filename(path);
    };
    output << "\n  ]},\n";
    if (compact)
        output << "  \"graph_layout\": \"csr-slots-u32-le\",\n";
    output << "  \"graphs\": {\"neighbors\": ";
    graph_file(graph_files.neighbors);
    output << ", \"attached\": ";
    graph_file(graph_files.attached);
    output << ", \"springs\": ";
    graph_file(graph_files.springs);
    output << "}\n}\n";
    publication.publish();
}

void Async_Snapshot_Writer::finish()
{
    if (pending.valid())
        available = pending.get();
}

resident_snapshot Async_Snapshot_Writer::begin_capture()
{
    if (pending.valid())
        throw std::logic_error("Finish the previous snapshot before reusing capture buffers");
    resident_snapshot snapshot;
    snapshot.projected = std::move(available.rows);
    snapshot.volumes = std::move(available.volumes);
    snapshot.contacts = std::move(available.contacts);
    return snapshot;
}

void Async_Snapshot_Writer::enqueue(const std::string& base, const std::string& mesh_path,
    const Microenvironment& field, const Cell_Definitions& definitions, double time,
    resident_snapshot snapshot, const std::vector<resident_type>& types, Snapshot_Format format,
    std::vector<Phenotype> initial_defaults, std::vector<real> values)
{
    if (pending.valid())
        throw std::logic_error("Finish the previous snapshot before capturing another");
    std::future<Buffers> preparing;
    if (format == Snapshot_Format::compact && snapshot.imports.size() >= 65536 && snapshot.imports_share_type_defaults())
    {
        const auto fields = static_cast<std::size_t>(field.number_of_voxels()) * field.number_of_densities();
        // Imported initial cells are already on the host. Prepare pages for
        // the next capture while the initial output and simulation proceed.
        preparing = std::async(std::launch::async, [count = snapshot.size(), fields] {
            Buffers buffers;
            if (count <= buffered_projection_rows)
            {
                buffers.rows.reserve(count + count / 4);
                buffers.rows.resize(count);
            }
            buffers.field.resize(fields);
            return buffers;
        });
    }
    pending = std::async(std::launch::async,
        [base, mesh_path, &field, &definitions, time, snapshot = std::move(snapshot), types, format,
         columns = flux_columns, defaults = std::move(initial_defaults), values = std::move(values), preparing = std::move(preparing)]() mutable {
            Initial_Snapshot_Phenotype initial;
            if (!defaults.empty())
                initial = [&](std::size_t slot) { return &defaults[snapshot.cell(slot).type]; };
            save_snapshot(base, mesh_path, field, definitions, time, snapshot, types, format, initial, values, columns);
            if (preparing.valid())
                return preparing.get();
            return Buffers{std::move(snapshot.projected), std::move(snapshot.volumes),
                           std::move(snapshot.contacts), std::move(values)};
        });
}

} // namespace PhysiCell
