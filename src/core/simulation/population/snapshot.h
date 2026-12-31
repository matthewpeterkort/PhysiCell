#pragma once

#include "simulation/intracellular/snapshots.h"

#include "simulation/mechanics/voronoi/parameters.h"

#include "simulation/lineage/records.h"
#include "simulation/population/custom_data_program.h"
#include "simulation/intracellular/protein_synthesis_program.h"

#include "simulation/mechanics/contact/records.h"
#include "simulation/metabolic_columns.h"
#include "simulation/population/metabolic_snapshot.h"
#include "simulation/rule_program.h"
#include "simulation/mechanics/plate/records.h"
#include "simulation/population/snapshot_records.h"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace BioFVM
{
struct resident_snapshot
{
    snapshot_records records;
    snapshot_projection projection;
    snapshot_imported imported;
    snapshot_field field;
    contact_snapshot history;
    spring_snapshot springs;
    attack_snapshot attacks;
    adhesion_snapshot adhesion;
    resident_custom_data_snapshot custom_data;
    internalized_snapshot internalized;
    secretion_snapshot secretion;
    substrate_snapshot substrates;
    metabolism_snapshot metabolism;
    membrane_snapshot intracellular;
    resident_pools_snapshot pools;
    resident_fluxes_snapshot fluxes;
    resident_lesions_snapshot lesions;
    resident_production_variation_snapshot production_variation;
    resident_replication_snapshot replication;
    resident_mitosis_snapshot mitosis;
    resident_dna_damage_snapshot dna_damage;
    resident_checkpoints_snapshot checkpoints;
    resident_apoptosis_snapshot apoptosis;
    resident_membrane_contacts_snapshot membrane_contacts;
    resident_chromatin_snapshot chromatin;
    resident_removal_ledger_snapshot removal_ledger;
    resident_replication_forks_snapshot replication_forks;
    resident_fork_labels_snapshot fork_labels;
    resident_fork_response_snapshot fork_response;
    resident_fork_handoff_snapshot fork_handoff;
    resident_dormant_origins_snapshot dormant_origins;
    resident_fork_recovery_snapshot fork_recovery;
    resident_protein_synthesis_snapshot protein_synthesis;
    atp_snapshot atp_rates;
    buffer_snapshot buffer;
    biosynthesis_snapshot biosynthesis;
    hypoxia_snapshot hypoxia;
    metabolic_readout temporal_adaptation;
    metabolic_readout temporal_twiddle;
    metabolic_readout temporal_memory;
    metabolic_readout temporal_persistence;
    attachment_snapshot plate;
    extrusion_snapshot extrusion;
    footprint_snapshot footprints;
    sheet_snapshot sheet;
    void measure_sheet(const voronoi::parameters& law, const gpu_motion_grid& grid,
                       std::span<const resident_type> types, std::span<const real> affinities);
    resident_lineage_snapshot lineage;
    snapshot_rule_rates rule_state;

    bool imports_share_type_defaults() const
    {
        return !imported.rows.empty() && !sheet.tracked && !plate.tracked && custom_data.values.empty() && rule_state.values.empty() &&
            pools.names.empty() && fluxes.names.empty() && !replication.enabled &&
            lesions.names.empty() &&
            chromatin.names.empty() &&
            production_variation.targets.empty() &&
            !dna_damage.enabled && !checkpoints.enabled && !replication_forks.enabled && !apoptosis.enabled && !membrane_contacts.enabled &&
            !protein_synthesis.tracks.growth && !protein_synthesis.tracks.maintenance;
    }
    std::size_t size() const
    {
        if (projection.size()) return projection.size();
        return imported.rows.empty() ? records.cells.size() : imported.rows.size();
    }
    gpu_cell_id id(std::size_t slot) const
    {
        if (projection.size()) return projection.id(slot);
        if (imported.rows.empty()) return records.cells.at(slot).id;
        return imported.id(slot);
    }
    // Shared observations address a representative directly. Physical slots
    // (IDs, locations and graphs) must never be remapped through this accessor.
    const resident_cell& cell(std::size_t record) const
    {
        return imported.rows.empty() ? records.cells.at(record) : imported.cell(record);
    }
    const real* orientation(std::size_t record) const
    {
        return imported.rows.empty() ? records.cells.at(record).kinematics.orientation :
            imported.rows.orientations.at(record).axes;
    }
};
} // namespace BioFVM
