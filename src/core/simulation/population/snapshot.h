#pragma once

#include "simulation/intracellular/snapshots.h"

#include "simulation/mechanics/voronoi/parameters.h"

#include "simulation/lineage/records.h"
#include "simulation/population/custom_data_program.h"
#include "simulation/intracellular/protein_synthesis_program.h"

#include "simulation/mechanics/contact/records.h"
#include "simulation/metabolic_columns.h"
#include "simulation/rule_program.h"
#include "simulation/mechanics/plate/records.h"
#include "simulation/field/host/well_fluid.h"
#include "simulation/cell/replication/forks/progress.h"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace BioFVM
{
struct resident_snapshot_row
{
    gpu_cell_id id;
    real position[3], type, orientation[3], pressure;
    real death_rates[resident_death_models], radius, motility[3];
};

struct resident_snapshot_volume
{
    real total, nuclear, fluid;
};

struct resident_snapshot
{
    position_frame frame{};
    std::size_t medium_changes_applied{};
    fluid_snapshot fluid;
    std::vector<double> gas_net_fmol;
    extracellular_snapshot extracellular;
    // Projected snapshots store one full record per distinct shared profile.
    // profile_indices maps every dense row to a record in cells.
    std::vector<resident_cell> cells;
    std::vector<resident_snapshot_row> projected;
    std::vector<resident_snapshot_volume> volumes;
    std::vector<gpu_cell_id> streamed_ids;
    bool dense_volume = false;
    std::vector<std::uint32_t> profile_indices;
    resident_imports imports;
    std::vector<resident_cell> seed_types;
    std::vector<gpu_cell_location> locations;
    contact_snapshot history;
    spring_snapshot springs;
    attack_snapshot attacks;
    adhesion_snapshot adhesion;
    resident_custom_data_snapshot custom_data;
    std::vector<real> internalized_substrates;
    std::vector<std::vector<real>> secretion_rates;
    std::vector<metabolic_column> metabolic_columns;
    std::vector<real> metabolic_rates;
    std::vector<real> intracellular_substrates;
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
    std::vector<replication_forks> forks;
    std::vector<fork_recovery_state> fork_recovery;
    std::vector<chemical_profile> fork_profiles;
    bool tracks_forks = false;
    bool tracks_labels = false;
    std::vector<fork_label> labels;
    bool tracks_response = false;
    std::vector<fork_response_state> response;
    bool tracks_handoff = false;
    std::vector<fork_handoff_state> handoff;
    bool tracks_fork_recovery = false, tracks_dormant_origins = false;
    std::vector<real> dormant_origins;
    resident_protein_synthesis_snapshot protein_synthesis;
    std::vector<real> membrane_release;
    std::vector<real> membrane_transfer;
    bool tracks_atp = false;
    std::vector<real> atp_rates;
    bool tracks_buffer = false;
    std::vector<real> buffer_ph;
    bool tracks_biosynthesis = false;
    std::vector<real> biosynthesis_rates;
    bool tracks_hypoxia = false;
    std::vector<real> hypoxia_memory;
    attachment_snapshot plate;
    extrusion_snapshot extrusion;
    footprint_snapshot footprints;
    sheet_snapshot sheet;
    void measure_sheet(const voronoi::parameters& law, const gpu_motion_grid& grid,
                       std::span<const resident_type> types, std::span<const real> affinities);
    resident_lineage_snapshot lineage;
    std::shared_ptr<const std::vector<resident_substrate>> substrate_profiles;
    snapshot_rule_rates rule_state;

    bool imports_share_type_defaults() const
    {
        return !imports.empty() && !sheet.tracked && !plate.tracked && custom_data.values.empty() && rule_state.values.empty() &&
            pools.names.empty() && fluxes.names.empty() && !replication.enabled &&
            lesions.names.empty() &&
            chromatin.names.empty() &&
            production_variation.targets.empty() &&
            !dna_damage.enabled && !checkpoints.enabled && !tracks_forks && !apoptosis.enabled && !membrane_contacts.enabled &&
            !protein_synthesis.tracks.growth && !protein_synthesis.tracks.maintenance;
    }
    std::size_t size() const
    {
        if (!streamed_ids.empty())
            return streamed_ids.size();
        if (!projected.empty())
            return projected.size();
        return imports.empty() ? cells.size() : imports.size();
    }
    gpu_cell_id id(std::size_t slot) const
    {
        if (!streamed_ids.empty())
            return streamed_ids[slot];
        if (!projected.empty())
            return projected[slot].id;
        return imports.empty() ? cells[slot].id : slot;
    }
    const resident_cell& cell(std::size_t record) const
    {
        return imports.empty() ? cells[record] : seed_types[imports.types[record]];
    }
    const real* orientation(std::size_t record) const
    {
        return imports.empty() ? cells[record].kinematics.orientation : imports.orientations[record].axes;
    }
};
} // namespace BioFVM
