#include "simulation/population/setup/initial_snapshot.h"
#include "simulation/intracellular/state/chromatin.h"
#include "simulation/population/setup_data.h"
#include "simulation/population/lifecycle/seeding/chemical_seed.h"
#include "simulation/population/snapshot.h"
#include "simulation/mechanics/plate/coating.h"
#include "simulation/population/lifecycle/seeding/plate_seed.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>

namespace PhysiCell
{
using namespace BioFVM;

static void project_initial_plate(resident_snapshot& snapshot, const Population_Setup& initial)
{
    const auto needs = plate_requirements::resolve(initial.plate);
    snapshot.plate.tracked = needs.attachment;
    snapshot.plate.vertical = needs.vertical;
    snapshot.footprints.coating = initial.coating;
    snapshot.footprints.tracked = needs.spreading;
    snapshot.extrusion.tracked = needs.extrusion;
    snapshot.extrusion.rows.assign(needs.extrusion ? snapshot.size() : 0, {});
    snapshot.plate.rows.resize(needs.attachment ? snapshot.size() : 0);
    snapshot.footprints.rows.resize(needs.spreading ? snapshot.size() : 0);
    auto next = initial.measurements.begin();
    for (std::size_t row = 0; row < snapshot.plate.rows.size(); ++row)
    {
        const auto& cell = snapshot.cell(row);
        const auto& parameters = initial.plate[cell.type];
        auto& pose = snapshot.plate.rows[row];
        pose = plate_attachment::seed(parameters);
        plate_seed measured;
        while (next != initial.measurements.end() && next->row == row)
            measured.assign(*next++);
        pose.measure(measured.gap, measured.attached);
        if (needs.spreading)
            snapshot.footprints.rows[row] = seed_cell_footprint(parameters.spreading, cell.phenotype.total,
                cell.radius, pose.attached, measured.area, initial.coating, snapshot.frame,
                snapshot.locations[row].position, measured.traction);
    }
}

void project_initial_snapshot_readouts(resident_snapshot& snapshot, Population_Setup& initial)
{
    snapshot.lineage.enabled = initial.track_lineage;
    project_initial_plate(snapshot, initial);
    snapshot.tracks_hypoxia = std::any_of(initial.types.begin(), initial.types.end(),
        [](const auto& type) { return type.hypoxia.threshold > 0; });
    if (!initial.metabolism.membrane.empty() && !initial.types.empty())
    {
        const auto substrates = initial.metabolism.membrane.size() / initial.types.size();
        const auto rows = snapshot.size();
        snapshot.intracellular_substrates.resize(static_cast<std::size_t>(rows) * substrates);
        snapshot.membrane_release.resize(initial.metabolism.membrane.size());
        snapshot.membrane_transfer.resize(initial.metabolism.membrane.size());
        for (std::size_t i = 0; i < snapshot.membrane_release.size(); ++i)
        {
            snapshot.membrane_release[i] = initial.metabolism.membrane[i].release;
            snapshot.membrane_transfer[i] = initial.metabolism.membrane[i].transfer;
        }
        for (std::size_t row = 0; row < rows; ++row)
        {
            const auto& cell = snapshot.cell(row);
            for (unsigned int s = 0; s < substrates; ++s)
            {
                const auto initial_concentration = initial.metabolism.membrane[
                    static_cast<std::size_t>(cell.type) * substrates + s].initial;
                snapshot.intracellular_substrates[static_cast<std::size_t>(row) * substrates + s] =
                    initial_concentration * cell.phenotype.total * real(1e-3);
            }
        }
    }
    if (snapshot.plate.tracked && !initial.metabolism.membrane.empty())
        snapshot.chemical_removed.resize(initial.metabolism.membrane.size() / initial.types.size());
    const auto& chemistry = initial.chemistry;
    if (!chemistry.profiles.empty())
    {
        snapshot.chemical_pool_names = chemistry.pool_names;
        snapshot.chemical_flux_names = chemistry.flux_names();
        snapshot.chemical_fluxes.resize(snapshot.size() * chemistry.flux_names().size());
        snapshot.lesion_columns = chemistry.lesion_columns;
        snapshot.lesion_counts.resize(snapshot.size() * chemistry.lesion_columns.size());
        snapshot.locus_names = chemistry.chromatin.names;
        const resident_chromatin chromatin{chemistry.chromatin, snapshot.chromatin, snapshot.size()};
        snapshot.production_variation_targets = chemistry.variation_targets;
        snapshot.production_variation.resize(snapshot.size() * chemistry.variation_targets.size());
        const auto width = chemistry.pool_names.size();
        snapshot.chemical_amounts.resize(snapshot.size() * width);
        snapshot.tracks_replication = chemistry.replicates;
        snapshot.tracks_mitosis = chemistry.tracks_mitosis;
        if (snapshot.tracks_mitosis) snapshot.mitosis.resize(snapshot.size());
        const auto membrane_width = initial.metabolism.membrane.size() / initial.types.size();
        snapshot.chemical_removed.resize(width + membrane_width + (chemistry.replicates ? 2 : 0) + chemistry.flux_names().size());
        if (snapshot.tracks_replication)
            snapshot.replication.resize(snapshot.size());
        snapshot.tracks_damage = chemistry.tracks_damage;
        snapshot.gates_entry = chemistry.gates_entry;
        snapshot.tracks_forks = chemistry.tracks_forks;
        snapshot.tracks_labels = chemistry.tracks_labels;
        if (snapshot.tracks_labels) snapshot.labels.resize(snapshot.size());
        snapshot.tracks_response = chemistry.tracks_response;
        if (snapshot.tracks_response) snapshot.response.resize(snapshot.size());
        snapshot.tracks_handoff = chemistry.tracks_handoff;
        if (snapshot.tracks_handoff) snapshot.handoff.resize(snapshot.size());
        snapshot.tracks_dormant_origins = chemistry.tracks_dormant_origins;
        if (snapshot.tracks_dormant_origins)
            snapshot.dormant_origins.resize(snapshot.size());
        snapshot.tracks_fork_recovery = chemistry.tracks_fork_recovery;
        if (snapshot.tracks_fork_recovery)
            snapshot.fork_recovery.resize(snapshot.size());
        snapshot.tracks_apoptosis = chemistry.tracks_apoptosis;
        snapshot.tracks_contacts = chemistry.tracks_contacts;
        snapshot.protein_synthesis.resize(protein_synthesis_requirements::resolve(chemistry.profiles), snapshot.size());
        if (snapshot.tracks_contacts)
            snapshot.membrane_contacts.resize(snapshot.size());
        if (snapshot.tracks_forks) snapshot.forks.resize(snapshot.size());
        if (snapshot.tracks_forks || snapshot.tracks_mitosis) snapshot.fork_profiles = chemistry.profiles;
        if (snapshot.tracks_apoptosis)
            snapshot.apoptosis.resize(snapshot.size());
        if (snapshot.tracks_damage)
            snapshot.dna_damage.resize(snapshot.size());
        if (snapshot.gates_entry)
            snapshot.checkpoints.resize(snapshot.size());
        auto measured = initial.measurements.begin();
        for (std::size_t row = 0; row < snapshot.size(); ++row)
        {
            const auto& cell = snapshot.cell(row);
            const auto& profile = chemistry.profiles[cell.type];
            for (auto i = profile.lesion_first; i < profile.lesion_end; ++i)
            {
                const auto& p = chemistry.lesion_classes[i];
                snapshot.lesion_counts[row * chemistry.lesion_columns.size() + p.column].count = p.kinetics.initial;
            }
            chromatin.seed(row, profile);
            for (unsigned int r = 0; !chemistry.variation_targets.empty() && r < profile.reaction_count; ++r)
            {
                const auto& reaction = chemistry.reactions()[profile.reaction_first + r];
                if (reaction.variation.column == no_chemical_index)
                    continue;
                snapshot.production_variation[row * chemistry.variation_targets.size() + reaction.variation.column]
                    .start(reaction.variation, initial.seed, cell.id, 0, false, false, false, 0);
            }
            for (unsigned int i = 0; i < profile.species_count; ++i)
            {
                const auto& species = chemistry.species[profile.species_first + i];
                if (!species.membrane)
                    snapshot.chemical_amounts[row * width + species.column] = species.initial;
            }
            if (snapshot.tracks_mitosis)
                snapshot.mitosis[row] = mitotic_progression::seed(profile.mitosis, cell.phase);
            if (snapshot.tracks_replication)
                snapshot.replication[row] = replication_state::seed(profile.replication, cell.phase);
            if (snapshot.tracks_damage)
                snapshot.dna_damage[row] = {profile.damage.initial};
            if (snapshot.tracks_forks)
                snapshot.forks[row] = replication_forks::seed(profile.forks, profile.replication.phase == cell.phase);
            chemical_seed seed{profile, chemistry.species.data(),
                width ? snapshot.chemical_amounts.data() + row * width : nullptr,
                membrane_width ? snapshot.intracellular_substrates.data() + row * membrane_width : nullptr,
                snapshot.tracks_replication ? snapshot.replication.data() + row : nullptr,
                snapshot.tracks_damage ? snapshot.dna_damage.data() + row : nullptr, chemistry.lesion_classes.data(),
                snapshot.lesion_counts.empty() ? nullptr : snapshot.lesion_counts.data() + row * snapshot.lesion_columns.size(),
                snapshot.tracks_mitosis ? snapshot.mitosis.data() + row : nullptr};
            while (measured != initial.measurements.end() && measured->row == row)
                seed.assign(*measured++);
            seed.finish(cell.phase);
            const auto& gate = profile.checkpoint;
            if (snapshot.gates_entry && gate.phase == cell.phase)
                snapshot.checkpoints[row] = molecular_checkpoint::seed(
                    gate, snapshot.chemical_amounts[row * width + gate.activity_column], cell.phenotype.total, cell.phenotype.nuclear);
        }
    }
    snapshot.tracks_atp = std::any_of(initial.metabolism.atp.begin(), initial.metabolism.atp.end(),
        [](const auto& parameters) { return parameters.p_to_o2 > 0; });
    if (snapshot.tracks_atp)
        snapshot.atp_rates.assign(snapshot.size() * resident_atp_columns, 0);
    snapshot.tracks_buffer = initial.tracks_buffer;
    if (snapshot.tracks_buffer)
        snapshot.buffer_ph.assign(snapshot.size(), initial.buffer_initial_ph);
    snapshot.tracks_biosynthesis = !initial.metabolism.biosynthesis_types.empty();
    if (snapshot.tracks_biosynthesis)
        snapshot.biosynthesis_rates.assign(snapshot.size() * resident_biosynthesis_columns, 0);
    if (snapshot.lineage.enabled)
        for (std::size_t row = 0; row < snapshot.size(); ++row)
            snapshot.lineage.ancestry.push_back({snapshot.id(row), gpu_no_cell, 0});
    if (snapshot.tracks_hypoxia)
        for (std::size_t row = 0; row < snapshot.size(); ++row)
            snapshot.hypoxia_memory.push_back(initial.types[snapshot.cell(row).type].hypoxia.initial);

    if (!initial.initial_rates.empty())
    {
        snapshot.rule_state.layout = std::make_shared<const rule_rate_layout>(initial.rule_program.rates);
        snapshot.rule_state.width = initial.rule_program.rate_width;
        snapshot.rule_state.values.swap(initial.initial_rates);
    }
    snapshot.measure_sheet(initial.sheet, initial.motion.mechanics_grid, initial.types, initial.affinities);
}

resident_snapshot take_imported_initial_snapshot(Population_Setup& initial)
{
    resident_snapshot snapshot;
    snapshot.frame = initial.motion.diffusion_grid.frame;
    snapshot.imports = std::move(initial.imports);
    snapshot.metabolic_columns = std::move(initial.metabolism.columns);
    snapshot.seed_types.swap(initial.seed_types);
    snapshot.locations.swap(initial.locations);
    snapshot.custom_data.values.swap(initial.custom_values);
    project_initial_snapshot_readouts(snapshot, initial);
    return snapshot;
}
} // namespace PhysiCell
