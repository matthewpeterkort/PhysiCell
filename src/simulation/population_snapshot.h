#pragma once

#include "population_records.h"
#include "metabolic_columns.h"
#include "rule_program.h"
#include "cell/dna_damage.h"
#include "cell/molecular_checkpoint.h"
#include "cell/replication_forks.h"
#include "cell/intrinsic_apoptosis.h"

#include <memory>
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
    std::vector<gpu_cell_id> contact_ids;
    std::vector<unsigned int> contact_offsets, contacts;
    std::vector<unsigned int> spring_offsets, springs;
    std::vector<resident_attack_state> attacks;
    std::vector<real> custom_values;
    std::vector<real> internalized_substrates;
    std::vector<metabolic_column> metabolic_columns;
    std::vector<real> metabolic_rates;
    std::vector<real> intracellular_substrates;
    std::vector<std::string> chemical_pool_names, chemical_flux_names;
    std::vector<chemical_flux> chemical_fluxes;
    std::vector<real> chemical_amounts, chemical_removed;
    std::vector<replication_state> replication;
    bool tracks_replication = false;
    std::vector<dna_damage_state> dna_damage;
    std::vector<molecular_checkpoint> checkpoints;
    bool tracks_damage = false, gates_entry = false;
    std::vector<replication_forks> forks;
    std::vector<intrinsic_apoptosis> apoptosis;
    std::vector<chemical_profile> fork_profiles;
    bool tracks_forks = false, tracks_apoptosis = false, tracks_contacts = false;
    std::vector<unsigned int> membrane_contacts;
    std::vector<real> membrane_release;
    std::vector<real> membrane_transfer;
    bool tracks_atp = false;
    std::vector<real> atp_rates;
    bool tracks_buffer = false;
    std::vector<real> buffer_ph;
    bool tracks_biosynthesis = false;
    std::vector<real> biosynthesis_rates;
    bool tracks_hypoxia = false, tracks_lineage = false;
    std::vector<real> hypoxia_memory;
    std::vector<lineage_entry> ancestry;
    std::shared_ptr<const std::vector<resident_substrate>> substrate_profiles;
    std::shared_ptr<const std::vector<real>> affinity_profiles;
    snapshot_rule_rates rule_rates;

    bool imports_share_type_defaults() const
    {
        return !imports.empty() && custom_values.empty() && rule_rates.values.empty() &&
            chemical_pool_names.empty() && chemical_flux_names.empty() && !tracks_replication &&
            !tracks_damage && !gates_entry && !tracks_forks && !tracks_apoptosis && !tracks_contacts;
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
        return imports.empty() ? cells[record].orientation : imports.orientations[record].axes;
    }
};
} // namespace BioFVM
