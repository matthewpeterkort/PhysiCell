#pragma once

#include "simulation/cell/metabolism/parameters.h"
#include "simulation/metabolic_columns.h"
#include "simulation/intracellular/storage/chemistry.h"
#include "simulation/intracellular/storage/replication_forks.h"
#include "simulation/intracellular/storage/workspace.h"
#include "simulation/population/storage/execution.h"
#include "simulation/population/projection_range.h"
#include "simulation/population/storage/spatial.h"

#include "simulation/population/storage/lineage.h"
#include "simulation/mechanics/population/relationships.h"
#include "simulation/mechanics/population/contacts/history.h"
#include "simulation/population/phenotype/metabolism/atp.h"
#include "simulation/population/phenotype/metabolism/biosynthesis.h"
#include "simulation/population/phenotype/metabolism/buffer.h"
#include "simulation/population/storage/carbon_entry.h"
#include "simulation/intracellular/storage/chromatin.h"
#include "simulation/population/storage/transport_workspace.h"
#include "simulation/population/storage/metabolism.h"
#include "simulation/population/phenotype/cycle/profile_transition.h"
#include "simulation/population/storage/rules.h"
#include "simulation/population/storage/custom_data.h"
#include "simulation/population/api.h"
#include "simulation/mechanics/contact/forces.h"
#include "simulation/field/device/storage.h"
#include "storage/column_storage.h"
#include "storage/control.h"
#include "simulation/intracellular/state/membrane.h"
#include "simulation/population/storage/exchange.h"
#include "simulation/intracellular/state/resident.h"
#include "simulation/mechanics/state/plate.h"
#include "simulation/mechanics/storage/plate_environment.h"
#include "simulation/mechanics/contact/axial_extent.h"
#include "simulation/mechanics/voronoi/workspace.h"
#include "simulation/population/storage/volume.h"
#include "simulation/population/storage/kinematics.h"
#include "simulation/population/storage/cycle.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace BioFVM
{

static constexpr unsigned int division_event = 1u;
static constexpr unsigned int removal_event = 2u;
static constexpr unsigned int stop_attack_event = 4u;

struct resident_view
{
    resident_cell_rows cells;
    resident_volume volume;
    resident_kinematics kinematics;
    gpu_cell_location* locations;
    resident_spatial_membership spatial;
    resident_runtime runtime;
    resident_spring_graph springs;
    resident_attack_graph attacks;
    resident_custom_data custom_data;
    resident_cycle cycle;
    resident_substrates substrates;
    resident_secretion_rates secretion;
    resident_adhesion adhesion;
    resident_attachment_limits attachment_limits;
    resident_internalized internalized;
    resident_intracellular_pools intracellular;
    resident_chemistry chemistry;
    resident_metabolic_fluxes metabolism;
    resident_atp_fluxes atp_rates;
    resident_buffer_readout buffer;
    resident_biosynthesis_view biosynthesis;
    resident_oxidation_view oxidation;
    resident_carbon_entry_view carbon_entry;
    resident_hypoxia_memory hypoxia;
    resident_plate_environment environment{};
    resident_plate_attachment plate{};
    resident_extrusion extrusion{};
    resident_footprints footprints{};
    resident_lineage lineage;
    resident_interaction_rates interaction_rates;
    resident_rule_program_view rule_program;
    resident_rule_state rule_state;
    resident_cell_damage cell_damage;
    resident_rates rates{};

    KOKKOS_FUNCTION axial_extent axial(cell_slot slot) const
    {
        const auto& cell = cells[slot];
        return axial_extent::from_plate(plate.at(slot).gap_um, cell.volume.total_volume, cell.volume.radius,
                                        footprints.area(slot));
    }

    KOKKOS_FUNCTION real mechanical_radius(cell_slot slot) const
    {
        return footprints.radius(slot, cells[slot].volume.radius);
    }

    KOKKOS_FUNCTION void adjust_footprint(cell_slot slot) const
    {
        footprints.adjust(slot, cells[slot], environment.types, plate.attached(slot));
    }

    KOKKOS_FUNCTION real rule_value(cell_slot slot, resident_behavior behavior, unsigned int index, real base) const
    {
        const auto& cache = rule_program.rates;
        return cache.offsets ? cache.resolve(cells[slot].type, {behavior, index}, rule_state.rates_at(slot), base) : base;
    }

    KOKKOS_FUNCTION unsigned int attachment_limit(cell_slot slot) const
    {
        const auto base = this->attachment_limits.base(slot, cycle.types[cells[slot].type].attachment_limit);
        const auto& cache = rule_program.rates;
        return cache.offsets ? cache.resolve(cells[slot].type, {resident_behavior::max_attachments, 0},
                                             rule_state.rates_at(slot), base) : base;
    }
};

// A word may receive proposals from several devices in the same phase.
// Device-scope atomics suffice when all proposals run on one GPU.
static KOKKOS_FUNCTION void resident_set_bits(unsigned int* word, unsigned int bits, bool distributed)
{
    set_bits(word, bits, distributed);
}

static KOKKOS_FUNCTION resident_pair_cell resident_force_input(const resident_view& view, cell_slot slot)
{
    const auto& cell = view.cells[slot];
    return {view.mechanical_radius(slot), cell.type,
            cell.movable && !cell.outside, view.cycle.types[cell.type].wall};
}

static_assert(sizeof(resident_pair_cell) == (sizeof(real) == 4 ? 8 : 16));
using resident_pair_view = pair_geometry<resident_pair_cell>;

static_assert(sizeof(resident_direction) == 3 * sizeof(real));

struct gpu_resident_cells
{
    explicit gpu_resident_cells(gpu_field& source);
    ~gpu_resident_cells();

    population_execution execution;
    population_clocks clocks;
    spatial_storage spatial;
    spatial_workspace_storage keys;
    resident_view view{};
    bool diffusion_emits_events{};

    volume_storage volume;
    kinematics_storage kinematics;
    cycle_storage cycle;
    environment_storage environment;
    substrates_storage<> substrates;
    secretion_storage<> secretion;
    metabolism_storage<> metabolism;
    intracellular_storage<> intracellular;
    reaction_tables_storage<> reaction_tables;
    replication_forks_storage replication_forks;
    lesions_storage<> lesions;
    pools_storage pools;
    fluxes_storage fluxes;
    production_variation_storage production_variation;
    removal_ledger_storage<> removal_ledger;
    chemistry_workspace_storage<> chemistry_workspace;
    chromatin_storage<> chromatin;
    carbon_entry_storage<> carbon_entry;
    atp_rates_storage<> atp_rates;
    biosynthesis_storage<> biosynthesis;
    oxidation_storage<> oxidation;
    buffer_storage<> buffer;
    transport_workspace_storage<> transport_workspace;
    transport_diagnostics_storage<> diagnostics;
    bool support_footprint = false;
    bool membrane_lysis_release = false;
    lineage_event_storage<> lineage_events;
    adhesion_storage adhesion;
    interaction_rates_storage interaction_rates;
    arbitration_storage arbitration;
    rule_program_storage<> rule_program;
    rule_state_storage<> rule_state;
    sheet_workspace sheet;
    history_storage<> history;
    bool sample_clearance = false;
    bool generic_spring_forces = false;
    bool compact_snapshots = false;
    bool independent_events = false, can_divide = false;
    projection_range projection;
    bool report_phase_times = false;
    bool report_shared_counters = false;
    springs_storage springs;
    attacks_storage attacks;
    custom_data_storage<> custom_data;
};

} // namespace BioFVM
