#include "io/snapshot/observations.h"
#include "io/snapshot/observations/sinks.h"
#include "io/snapshot/snapshot_cells.h"
#include "simulation/population/snapshot.h"
#include "io/snapshot/snapshot_projection.h"

#include <array>
#include <gtest/gtest.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

TEST(SnapshotIds, TypedPayloadPreservesIdsBeyondFloatingPointPrecision)
{
    using namespace BioFVM;
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = std::filesystem::temp_directory_path() /
        ("physicell_snapshot_ids_" + std::to_string(suffix));
    std::filesystem::create_directories(directory);
    const auto base = (directory / "frame").string();

    resident_snapshot snapshot;
    resident_cell first{};
    resident_cell second{};
    resident_cell third{};
    first.id = 7;
    constexpr auto max_exact_id = std::uint64_t{1} << std::numeric_limits<real>::digits;
    second.id = max_exact_id + 1;
    third.id = (std::uint64_t{1} << 63) + 99;
    EXPECT_TRUE(PhysiCell::snapshot_id_matrix_value(max_exact_id) == static_cast<real>(max_exact_id));
    EXPECT_TRUE(std::isnan(PhysiCell::snapshot_id_matrix_value(second.id)));
    snapshot.cells = {first, second, third};
    snapshot.attacks = {{.target = 1}, {.target = 0}, {.target = gpu_no_contact}};

    const auto files = PhysiCell::write_snapshot_ids(base, snapshot);
    EXPECT_TRUE(files.cells == base + "_ids.bin");
    EXPECT_TRUE(files.attack_targets == base + "_attack_target_ids.bin");
    EXPECT_TRUE(files.attack_target_count == 1);

    std::array<gpu_cell_id, 3> ids{};
    std::ifstream id_input(files.cells, std::ios::binary);
    id_input.read(reinterpret_cast<char*>(ids.data()), sizeof(ids));
    EXPECT_TRUE(id_input && (ids == std::array<gpu_cell_id, 3>{7, second.id, third.id}));

    std::array<std::uint32_t, 3> target{};
    std::ifstream target_input(files.attack_targets, std::ios::binary);
    target_input.read(reinterpret_cast<char*>(target.data()), sizeof(target));
    EXPECT_TRUE(target_input && (target == std::array<std::uint32_t, 3>{0, static_cast<std::uint32_t>(second.id),
                                                                   static_cast<std::uint32_t>(second.id >> 32)}));

    resident_snapshot small;
    resident_cell cell{};
    cell.id = 42;
    small.cells.push_back(cell);
    small.attacks.push_back({.target = gpu_no_contact});
    const auto small_files = PhysiCell::write_snapshot_ids((directory / "small").string(), small);
    EXPECT_TRUE(small_files.attack_targets.empty() && small_files.attack_target_count == 0);

    std::filesystem::remove_all(directory);
}

namespace
{
using namespace BioFVM;
using namespace PhysiCell;
struct ExpectedColumn
{
    std::string label, units;
    std::vector<real> first, second;
    Sharing policy = Sharing::projected;

    ExpectedColumn(std::string name, std::string unit, real a, real b)
        : label(std::move(name)), units(std::move(unit)), first{a}, second{b} {}
    ExpectedColumn(std::string name, std::string unit, std::vector<real> a, std::vector<real> b, Sharing sharing)
        : label(std::move(name)), units(std::move(unit)), first(std::move(a)), second(std::move(b)), policy(sharing) {}
};

template<class Family> struct Sentinels;
template<> struct Sentinels<chemical_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.pools = {{"A", "B"}, {1, 2, 3, 4}};
        s.fluxes = {{"X", "Y"}, {{5, 6}, {7, 8}, {9, 10}, {11, 12}}};
        s.lesions = {{"breaks", "repair_carrier_X"}, {{13}, {14}, {15}, {16}}};
        return {{"chemical_pool_A", "fmol", 1, 3}, {"chemical_pool_B", "fmol", 2, 4},
                {"chemical_rate_X", "fmol/min", 5, 9}, {"chemical_extent_X", "fmol", 6, 10},
                {"chemical_rate_Y", "fmol/min", 7, 11}, {"chemical_extent_Y", "fmol", 8, 12},
                {"breaks", "lesions", 13, 15}, {"repair_carrier_X", "fmol", 14, 16}};
    }
};

template<> struct Sentinels<production_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.pools = {{"A"}, {real(7 / molecules_per_fmol), real(19 / molecules_per_fmol)}};
        auto& v = s.production_variation;
        v.targets = {{"A", 0}, {"B"}};
        v.values.resize(4);
        for (unsigned i = 0; i < 3; ++i)
        {
            auto& state = v.values[i];
            state.initialized = true;
            state.activity.total_active_min = i + 1;
            state.requested_fmol = i + 5;
            state.activity.active = i == 0;
            state.capacity.multiplier = 8;
        }
        return {{"transcription_active_time_A_min", "min", 1, 3}, {"transcription_requested_A_fmol", "fmol", 5, 7},
                {"promoter_on_A", "none", 1, 0}, {"transcript_molecules_A", "molecules", 7, 19},
                {"translation_active_time_B_min", "min", 2, 0}, {"translation_requested_B_fmol", "fmol", 6, 0},
                {"expression_capacity_B", "none", 8, 1}};
    }
};

template<> struct Sentinels<genome_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.replication_forks.profiles.resize(1);
        s.replication_forks.profiles[0].mitosis.reference_units = 4;
        s.replication_forks.profiles[0].replication.target = 8;
        s.replication = {true, {{1, 2, 3, 4}, {5, 6, 7, 8, 0, true}}};
        s.mitosis = {true, {{5, 1, 2, 3, 0, mitotic_outcome::equal}, {6, 4, 5, 6, 0, mitotic_outcome::slippage}}};
        s.dna_damage = {true, {{9}, {12}}};
        s.checkpoints = {true, {{true}, {false}}};
        return {{"replication_progress", "fmol", 3, 7}, {"dna_nucleotide", "fmol", 1, 5},
                {"dna_analog", "fmol", 2, 6}, {"replication_stress", "none", 4, 8},
                {"replication_arrested", "none", 0, 1}, {"chromosome_units", "groups", 5, 6},
                {"unattached_units", "groups", 1, 4}, {"merotelic_units", "groups", 2, 5},
                {"missegregated_units", "groups", 3, 6}, {"chromosome_imbalance", "groups", 1, 2},
                {"mitotic_outcome", "none", 1, 4}, {"replication_target", "fmol", 10, 12},
                {"dna_lesions", "lesions", 9, 12}, {"quiescent", "none", 1, 0}};
    }
};

template<> struct Sentinels<fork_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        auto& sites = s.replication_forks;
        auto& repair = s.fork_recovery;
        sites.resize(true, 2);
        sites.profiles.resize(2);
        s.cells[1].type = 1;
        s.replication.enabled = true;
        s.replication.values.resize(2);
        s.mitosis.enabled = true;
        s.mitosis.values.resize(2);
        s.pools.names = {"A", "B", "C"};
        s.fork_labels.resize(true, 2);
        s.fork_response.resize(true, 2);
        s.fork_handoff.resize(true, 2);
        s.dormant_origins.resize(true, 2);
        repair.resize(true, 2);
        for (unsigned slot = 0; slot < 2; ++slot)
        {
            auto& profile = sites.profiles[slot];
            profile.mitosis.reference_units = 2;
            profile.replication.target = 40;
            s.mitosis.values[slot].units = 3;
            s.replication.values[slot].progress = 2 + slot;
            auto& f = profile.forks;
            f.entry = 1;
            f.fmol_per_bp = 0.5;
            f.bp_per_collapse = 2;
            const real base = slot * 100;
            sites.values[slot].phosphorylated = base + 1;
            sites.values[slot].fired = base + 2;
            sites.values[slot].active = base + 3;
            sites.values[slot].stalled = base + 4;
            sites.values[slot].restarted = base + 5;
            sites.values[slot].collapsed = base + 6;
            sites.values[slot].completed = base + 7;
            sites.values[slot].unresolved_bp = base + 9;
            sites.values[slot].inherited_bp = base + 10;
            sites.values[slot].repaired_bp = base + 11;
            sites.values[slot].firing_time = base + 13;
            sites.values[slot].synthesis_time = base + 14;
            s.fork_labels.values[slot].labeled = base + 15;
            s.fork_labels.values[slot].first_stops = base + 16;
            s.fork_labels.values[slot].first_resumed = base + 17;
            s.fork_labels.values[slot].repeat_stops = base + 18;
            s.fork_labels.values[slot].lost = base + 19;
            s.fork_labels.values[slot].closed = base + 20;
            s.fork_labels.values[slot].new_origins = base + 21;
            s.fork_response.values[slot].engaged = base + 22;
            s.fork_response.values[slot].recruited = base + 23;
            s.fork_response.values[slot].bypasses = base + 24;
            s.fork_response.values[slot].aborts = base + 25;
            s.fork_response.values[slot].bypass_bp = base + 26;
            s.fork_response.values[slot].reprimed = base + 27;
            s.fork_response.values[slot].gaps = base + 28;
            s.fork_response.values[slot].inherited = base + 29;
            s.fork_response.values[slot].filled = base + 30;
            s.fork_response.values[slot].resynthesized = base + 31;
            s.fork_response.values[slot].resected = base + 32;
            s.fork_response.values[slot].reversed = base + 33;
            s.fork_response.values[slot].protected_count = base + 34;
            s.fork_response.values[slot].restored = base + 35;
            s.fork_response.values[slot].degraded = base + 36;
            s.fork_response.values[slot].accessible = base + 37;
            s.fork_response.values[slot].nascent = base + 38;
            s.fork_response.values[slot].nascent_analog = base + 39;
            s.fork_response.values[slot].released_analog = base + 40;
            s.fork_response.values[slot].ordinary_bp = base + 41;
            s.fork_response.values[slot].cleared = base + 42;
            s.fork_response.values[slot].cleaved = base + 43;
            s.fork_response.values[slot].pending = base + 44;
            s.fork_response.values[slot].masked = base + 45;
            s.fork_response.values[slot].terminal_repairs = base + 46;
            s.fork_response.values[slot].progress_low = base + 47;
            s.fork_handoff.values[slot].waiting = base + 48;
            s.fork_handoff.values[slot].returned = base + 49;
            s.dormant_origins.values[slot] = base + 50;
            repair.values[slot].shortage = base + 51;
            repair.values[slot].analog_blocked = base + 52;
            repair.values[slot].residual.nucleotide = base + 53;
            repair.values[slot].residual.product = base + 54;
            repair.values[slot].residual.incorporated = base + 55;
            repair.values[slot].residual.analog = base + 56;
            for (unsigned i = 0; i < fork_parameters::auxiliary_count; ++i)
            {
                if (slot) f.auxiliary[i] = 10 + i;
                s.fork_response.values[slot].residual[i] = base + 70 + i;
            }
        }
        sites.profiles[0].forks.recovery.product_column = 1;
        sites.profiles[1].forks.recovery.free_column = 2;
        sites.profiles[1].forks.recovery.membrane_free = true;
        return {
            {"mcm_phosphorylated_fraction", "none", 1, 101},
            {"fired_origins", "origins", 2, 102},
            {"active_forks", "forks", 3, 103},
            {"stalled_forks", "forks", 4, 104},
            {"restarted_forks", "forks", 5, 105},
            {"collapsed_forks", "forks", 6, 106},
            {"completed_forks", "forks", 7, 107},
            {"remaining_template_bp", "bp", 116, 114},
            {"unresolved_bp", "bp", 9, 109},
            {"inherited_bp", "bp", 10, 110},
            {"gap_filled_bp", "bp", 11, 111},
            {"inherited_loci", "loci", 5, 55},
            {"origin_firing_time", "min", 13, 113},
            {"synthesis_onset_time", "min", 14, 114},
            {"pulse_labeled", "forks", 15, 115},
            {"pulse_first_stops", "forks", 16, 116},
            {"pulse_first_resumed", "forks", 17, 117},
            {"pulse_repeat_stops", "forks", 18, 118},
            {"pulse_lost", "forks", 19, 119},
            {"pulse_closed", "forks", 20, 120},
            {"pulse_new_origins", "origins", 21, 121},
            {"fork_engaged", "forks", 22, 122},
            {"fork_recruited", "forks", 23, 123},
            {"fork_bypasses", "forks", 24, 124},
            {"fork_aborts", "forks", 25, 125},
            {"fork_bypass_bp", "bp", 26, 126},
            {"fork_reprimed", "forks", 27, 127},
            {"fork_gaps", "bp", 28, 128},
            {"fork_inherited", "bp", 29, 129},
            {"fork_filled", "bp", 30, 130},
            {"fork_resynthesized", "bp", 31, 131},
            {"fork_resected", "bp", 32, 132},
            {"fork_reversed", "forks", 33, 133},
            {"fork_protected_count", "forks", 34, 134},
            {"fork_restored", "forks", 35, 135},
            {"fork_degraded", "bp", 36, 136},
            {"fork_accessible", "bp", 37, 137},
            {"fork_nascent", "fmol", 38, 138},
            {"fork_nascent_analog", "fmol", 39, 139},
            {"fork_released_analog", "fmol", 40, 140},
            {"fork_ordinary_bp", "bp", 41, 141},
            {"fork_cleared", "forks", 42, 142},
            {"fork_cleaved", "forks", 43, 143},
            {"fork_pending_extension", "forks", 44, 144},
            {"fork_masked_total", "forks", 45, 145},
            {"fork_terminal_repairs", "forks", 46, 146},
            {"fork_progress_remainder", "fmol", 47, 147},
            {"fork_aux_index_0", "none", -1, 10},
            {"fork_aux_remainder_0", "fmol", 70, 170},
            {"fork_aux_index_1", "none", -1, 11},
            {"fork_aux_remainder_1", "fmol", 71, 171},
            {"fork_aux_index_2", "none", -1, 12},
            {"fork_aux_remainder_2", "fmol", 72, 172},
            {"fork_aux_index_3", "none", -1, 13},
            {"fork_aux_remainder_3", "fmol", 73, 173},
            {"fork_aux_index_4", "none", -1, 14},
            {"fork_aux_remainder_4", "fmol", 74, 174},
            {"fork_handoff_waiting", "forks", 48, 148},
            {"fork_handoff_returned", "forks", 49, 149},
            {"fired_dormant_origins", "origins", 50, 150},
            {"nucleotide_starved_forks", "forks", 51, 151},
            {"analog_blocked_forks", "forks", 52, 152},
            {"repair_free_remainder", "fmol", 53, 153},
            {"repair_product_remainder", "fmol", 54, 154},
            {"repair_natural_remainder", "fmol", 55, 155},
            {"repair_analog_remainder", "fmol", 56, 156},
            {"repair_free_index", "none", -1, 5},
            {"repair_product_index", "none", 1, -1}
        };
    }
};

template<> struct Sentinels<lifetime_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.apoptosis = {true, {{std::log(2.), 0, 3}, {std::log(4.), 0, 5, true}}};
        s.membrane_contacts = {true, {4, 6}};
        return {{"cleaved_target_fraction", "none", .5, .75}, {"apoptosis_commitment_time", "min", 3, 5},
                {"apoptosis_pending", "none", 1, 0}, {"membrane_contacts", "cells", 4, 6}};
    }
};

TEST(SnapshotObservations, SelectedFluxesUseSourceOrderAndLeaveTotalsIntact)
{
    resident_snapshot s{};
    Custom_Cell_Data custom;
    Sentinels<chemical_observations>::setup(s, custom);
    for (const std::vector<std::string>& selection : std::vector<std::vector<std::string>>{
             {}, {"chemical_rate_Y", "chemical_extent_X"}})
    {
        const Flux_Projection flux(s.fluxes.names, selection);
        const Snapshot_Schema frame{s, custom, {}, Snapshot_Format::compact, flux};
        std::vector<real> row;
        Snapshot_Observations{frame}.visit<observation_group::chemicals>(
            Row_Sink{Snapshot_Row{frame, 1, custom}, [&](real component) { row.push_back(component); }});
        EXPECT_EQ(row, selection.empty() ? (std::vector<real>{3, 4, 15, 16}) :
                                          (std::vector<real>{3, 4, 10, 11, 15, 16}));
        EXPECT_EQ(s.fluxes.values.size(), 4u);
    }
}


template<> struct Sentinels<exchange_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data&)
    {
        snapshot.cells[0].death = -1;
        snapshot.cells[1].type = 1;
        snapshot.secretion.columns = {{}, {7, 8}, {}};
        snapshot.internalized.amounts = {13, 14, 15, 16, 17, 18};
        snapshot.intracellular.release = {19, 20, 21, 22, 23, 24};
        snapshot.intracellular.transfer = {25, 26, 27, 28, 29, 30};
        snapshot.intracellular.amounts.resize(6);
        snapshot.substrates.indices = {0, 1};
        snapshot.substrates.profiles = std::make_shared<std::vector<resident_substrate>>(
            std::initializer_list<resident_substrate>{{140, 31, 5}, {150, 32, 6}, {160, 33, 7}});
        return {{"secretion_rates", "1/min", {1, 7, 3}, {0, 8, 0}, Sharing::projected},
                {"uptake_rates", "1/min", {4, 5, 6}, {14, 15, 16}, Sharing::projected},
                {"saturation_densities", "stuff/cubic micron", {7, 8, 9}, {31, 32, 33}, Sharing::shareable},
                {"net_export_rates", "stuff/min", {10, 11, 12}, {0, 0, 0}, Sharing::projected},
                {"internalized_total_substrates", "stuff", {13, 14, 15}, {16, 17, 18}, Sharing::shareable},
                {"fraction_released_at_death", "none", {19, 20, 21}, {22, 23, 24}, Sharing::shareable},
                {"fraction_transferred_when_ingested", "none", {25, 26, 27}, {28, 29, 30}, Sharing::shareable}};
    }
};

template<> struct Sentinels<concentrations_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data&)
    {
        snapshot.metabolism.columns = {{2, 1, metabolic_direction::consumption}, {0, 1, metabolic_direction::uptake}};
        snapshot.intracellular.release.resize(3);
        snapshot.intracellular.transfer.resize(3);
        snapshot.intracellular.amounts = {10, 11, 12, 13, 14, 15};
        snapshot.cells[0].phenotype.total = 2000;
        snapshot.cells[1].phenotype.total = 1000;
        return {{"intracellular_C", "mM", 6, 15}};
    }
};

template<> struct Sentinels<energy_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data&)
    {
        snapshot.atp_rates.enabled = snapshot.buffer.enabled = snapshot.biosynthesis.enabled = true;
        snapshot.atp_rates.values = {1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16};
        snapshot.buffer.values = {7, 17};
        snapshot.biosynthesis.values = {8, 9, 10, 18, 19, 20};
        return {{"atp_oxidative", "fmol/min", 1, 11}, {"atp_glycolytic", "fmol/min", 2, 12},
                {"atp_total", "fmol/min", 3, 13}, {"oxygen_atp_linked", "fmol/min", 4, 14},
                {"oxygen_leak", "fmol/min", 5, 15}, {"oxygen_unassigned", "fmol/min", 6, 16},
                {"extracellular_ph", "none", 7, 17}, {"biomass_produced", "fmol/min", 8, 18},
                {"biomass_maintenance_satisfied", "none", 9, 19},
                {"biomass_maintenance_shortfall", "fmol/min", 10, 20}};
    }
};

template<> struct Sentinels<PhysiCell::metabolic_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data&)
    {
        snapshot.metabolism.columns = {{1, 1, metabolic_direction::release}, {0, 1, metabolic_direction::uptake},
                                      {2, 1, metabolic_direction::consumption}};
        snapshot.metabolism.values = {1, 2, 3, 4, 5, 6};
        return {{"metabolic_release_B", "fmol/min", 1, 4}, {"metabolic_uptake_A", "fmol/min", 2, 5},
                {"metabolic_consumption_C", "fmol/min", 3, 6}};
    }
};

template<> struct Sentinels<PhysiCell::chromatin_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data&)
    {
        snapshot.chromatin.names = {"X", "Y"};
        snapshot.chromatin.values = {{.25, .125}, {.0625, .5}, {.375, .5}, {.125, .25}};
        return {{"chromatin_accessible_X", "none", .625, .125}, {"chromatin_reversible_X", "none", .25, .375},
                {"chromatin_persistent_X", "none", .125, .5}, {"chromatin_accessible_Y", "none", .4375, .625},
                {"chromatin_reversible_Y", "none", .0625, .125}, {"chromatin_persistent_Y", "none", .5, .25}};
    }
};

template<> struct Sentinels<PhysiCell::hypoxia_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data&)
    {
        snapshot.hypoxia.enabled = true;
        snapshot.hypoxia.values = {.25, .75};
        return {{"hypoxia_memory", "none", .25, .75}};
    }
};

template<> struct Sentinels<orientation_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data&)
    {
        for (int i = 0; i < 6; ++i) snapshot.cells[i / 3].orientation[i % 3] = i + 1;
        return {{"orientation", "none", {1, 2, 3}, {4, 5, 6}, Sharing::dense}};
    }
};

template<> struct Sentinels<protein_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data&)
    {
        snapshot.protein_synthesis = {{true, true}, {8, 4}, {.375, .5}};
        return {{"pending_protein_solid", "um^3", 8, 4}, {"maintenance_shortfall_history", "none", .375, .5}};
    }
};

template<> struct Sentinels<custom_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data& custom)
    {
        custom.add_variable("score", "points", 10);
        custom.add_vector_variable("pair", "um", {11, 12});
        snapshot.custom_data.values = {1, 2, 3, 4, 5, 6};
        return {{"score", "points", 1, 4}, {"pair", "um", {2, 3}, {5, 6}, Sharing::projected}};
    }
};

TEST(SnapshotObservations, MembraneMetadataSurvivesEmptyFramesAndRequiresCompleteRows)
{
    resident_snapshot snapshot;
    snapshot.metabolism.columns = {{0, 1, metabolic_direction::consumption}};
    snapshot.intracellular.release = {0};
    snapshot.intracellular.transfer = {0};
    Custom_Cell_Data custom;
    const Flux_Projection flux({}, {});
    const std::vector<std::string> fields{"A"};
    const Snapshot_Schema empty{snapshot, custom, fields, Snapshot_Format::compact, flux};
    unsigned labels = 0;
    Snapshot_Observations{empty}.visit<observation_group::concentrations>(
        [&](auto name, auto units, auto width, auto, auto) {
            ++labels;
            EXPECT_EQ(name(fields), "intracellular_A");
            EXPECT_EQ(units, "mM");
            EXPECT_EQ(width, 1u);
        });
    EXPECT_EQ(labels, 1u);
    snapshot.cells.resize(1);
    EXPECT_THROW((void)(Snapshot_Schema{snapshot, custom, fields, Snapshot_Format::compact, flux}), std::logic_error);
    snapshot.intracellular.amounts = {1};
    const Snapshot_Schema frame{snapshot, custom, fields, Snapshot_Format::compact, flux};
    Snapshot_Observations{frame}.visit<observation_group::concentrations>(
        Row_Sink{Snapshot_Row{frame, 0, custom}, [](real value) { EXPECT_EQ(value, 0); }});
}

template<observation_group Group> void check_columns()
{
    resident_snapshot snapshot{};
    Custom_Cell_Data custom;
    const Flux_Projection flux({}, {});
    const std::vector<std::string> fields{"A", "B", "C"};
    const Snapshot_Schema empty{snapshot, custom, fields, Snapshot_Format::compact, flux};
    unsigned mandatory = 0;
    Snapshot_Observations{empty}.visit<Group>([&](auto...) { ++mandatory; });
    EXPECT_EQ(mandatory, Group == observation_group::orientation ? 1u : Group == observation_group::exchange ? 7u : 0u);
    snapshot.cells.resize(2);
    std::vector<ExpectedColumn> expected;
    Snapshot_Observations::each<Group>([&]<class Family> {
        auto columns = Sentinels<Family>::setup(snapshot, custom);
        ASSERT_FALSE(columns.empty());
        expected.insert(expected.end(), columns.begin(), columns.end());
    });
    ASSERT_FALSE(expected.empty());
    const Secretion secretion{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12}};
    const auto check = [&] {
        const Snapshot_Schema frame{snapshot, custom, fields, Snapshot_Format::compact, flux};
        const Snapshot_Observations observations{frame};
        std::size_t labels = 0;
        observations.visit<Group>([&](auto name, std::string_view units, std::size_t width, Sharing policy, auto) {
            const auto& column = expected.at(labels++);
            EXPECT_EQ(column.label, name(fields));
            EXPECT_EQ(column.units, units);
            EXPECT_EQ(column.first.size(), width);
            EXPECT_EQ(column.policy, policy);
        });
        EXPECT_EQ(labels, expected.size());
        for (std::size_t record = 0; record < 2; ++record)
        {
            std::vector<real> actual, wanted;
            for (const auto& column : expected)
            {
                const auto& components = record ? column.second : column.first;
                wanted.insert(wanted.end(), components.begin(), components.end());
            }
            observations.visit<Group>(Row_Sink{Snapshot_Row{frame, record, custom, &secretion},
                [&](real component) { actual.push_back(component); }});
            EXPECT_EQ(actual, wanted);
        }
    };
    check();
    snapshot.projected.resize(3);
    snapshot.profile_indices = {0, 1, 0};
    check();
    snapshot.projected.clear();
    snapshot.profile_indices.clear();
    snapshot.imports.types = {1, 0};
    snapshot.imports.orientations = {{{1, 2, 3}}, {{4, 5, 6}}};
    snapshot.seed_types = {snapshot.cells[1], snapshot.cells[0]};
    check();
    if constexpr (Group == observation_group::metabolism || Group == observation_group::energy)
    {
        snapshot.metabolism.values.clear();
        snapshot.atp_rates.values.clear();
        snapshot.buffer.values.clear();
        snapshot.biosynthesis.values.clear();
        const Snapshot_Schema frame{snapshot, custom, fields, Snapshot_Format::compact, flux};
        Snapshot_Observations{frame}.visit<Group>(Row_Sink{Snapshot_Row{frame, 1, custom},
            [](real component) { EXPECT_EQ(component, 0); }});
    }
}
}

TEST(SnapshotObservations, EveryGroupHasIndependentLabelsUnitsAndRows)
{
    []<std::size_t... I>(std::index_sequence<I...>) {
        (check_columns<static_cast<observation_group>(I)>(), ...);
    }(std::make_index_sequence<static_cast<unsigned>(observation_group::count)>{});
}

TEST(SnapshotObservations, EmptySchemaAndImportedDefaults)
{
    using namespace PhysiCell;
    using namespace BioFVM;
    resident_snapshot snapshot{};
    Custom_Cell_Data custom;
    custom.add_variable("scalar", "units", 7);
    custom.add_vector_variable("vector", "um", {1, 2, 3, 4});
    const Flux_Projection flux({}, {});
    const Snapshot_Schema empty{snapshot, custom, {}, Snapshot_Format::compact, flux};
    EXPECT_EQ(empty.layout.width, 5u);
    snapshot.imports.types = {0, 0};
    snapshot.seed_types.resize(1);
    snapshot.locations.resize(2);
    snapshot.imports.orientations = {{{1, 2, 3}}, {{4, 5, 6}}};
    const Snapshot_Schema frame{snapshot, custom, {}, Snapshot_Format::compact, flux};
    ASSERT_TRUE(frame.imported);
    std::vector<Snapshot_Label> labels;
    int width = 0;
    const Label_Buffer add{labels, width, frame.projected};
    const Schema_Sink label{frame, add};
    const Snapshot_Observations plan{frame};
    plan.visit<observation_group::orientation>(label);
    plan.visit<observation_group::custom>(label);
    ASSERT_EQ(labels.size(), 3u);
    EXPECT_EQ(width, 8);
    EXPECT_EQ(labels[0].size, 3);
    EXPECT_FALSE(labels[0].shared_by_type);
    EXPECT_EQ(labels[1].index, 3);
    EXPECT_TRUE(labels[1].shared_by_type);
    EXPECT_EQ(labels[2].index, 4);
    EXPECT_EQ(labels[2].size, 4);
    EXPECT_TRUE(labels[2].shared_by_type);
    std::array<real, 8> output{};
    std::size_t index = 0;
    const Row_Buffer buffer{output, labels, index};
    EXPECT_THROW(buffer.legacy_array(snapshot.orientation(0), 3), std::runtime_error);
    const Row_Sink emit{Snapshot_Row{frame, 1, custom}, buffer};
    plan.visit<observation_group::orientation>(emit);
    plan.visit<observation_group::custom>(emit);
    EXPECT_EQ(output, (std::array<real, 8>{4, 5, 6, 7, 1, 2, 3, 4}));
    EXPECT_EQ(index, output.size());
    EXPECT_FALSE(frame.shared(Sharing::dense));
    EXPECT_TRUE(frame.shared(Sharing::shareable));
    EXPECT_TRUE(frame.shared(Sharing::imported));
    EXPECT_TRUE(frame.shared(Sharing::shared_volume));
    const auto dense = imported_row(snapshot, 1, 9);
    EXPECT_EQ(dense, (Imported_Row{1, 0, 0, 0, 9, 4, 5, 6, 0}));
    auto defaults = custom;
    defaults[0] = 8;
    defaults.vector_value(0)[3] = 10;
    const Snapshot_Observations observations{frame};
    std::vector<real> values;
    const Row_Sink sink{Snapshot_Row{frame, 1, defaults}, [&](real v) { values.push_back(v); }};
    observations.visit<observation_group::custom>(sink);
    EXPECT_EQ(values, (std::vector<real>{8, 1, 2, 3, 10}));
    defaults.vector_value(0).pop_back();
    EXPECT_THROW(observations.visit<observation_group::custom>(sink), std::logic_error);
    snapshot.custom_data.values = {1, 2};
    EXPECT_THROW((void)(Snapshot_Schema{snapshot, custom, {}, Snapshot_Format::compact, flux}), std::logic_error);
}

TEST(SnapshotObservations, ProjectedDenseBytesUsePhysicalSlots)
{
    using namespace PhysiCell;
    using namespace BioFVM;
    resident_snapshot snapshot{};
    snapshot.cells.resize(1);
    snapshot.projected.resize(2);
    snapshot.profile_indices = {0, 0};
    snapshot.projected[0].orientation[1] = 3;
    snapshot.projected[1].orientation[2] = 7;
    const Custom_Cell_Data custom;
    const Flux_Projection flux({}, {});
    const auto path = std::filesystem::temp_directory_path() /
        ("physicell_dense_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    for (bool volumes : {false, true})
    {
        snapshot.dense_volume = volumes;
        const Snapshot_Schema frame{snapshot, custom, {}, Snapshot_Format::compact, flux};
        EXPECT_FALSE(frame.shared(Sharing::imported));
        EXPECT_TRUE(frame.shared(Sharing::projected));
        EXPECT_EQ(frame.shared(Sharing::shared_volume), !volumes);
        if (volumes) snapshot.volumes.resize(2, {10, 5, 1});
        Binary_File file(path.string());
        write_projected_rows(file, snapshot.projected, snapshot.volumes);
        file.finish();
        const auto width = volumes ? Volume_Row{}.size() : Projected_Row{}.size();
        const auto start = volumes ? 9 : 5;
        std::vector<real> data(2 * width);
        ASSERT_EQ(std::filesystem::file_size(path), data.size() * sizeof(real));
        std::ifstream input(path, std::ios::binary);
        input.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(real));
        EXPECT_EQ(data[start + 1], 3);
        EXPECT_EQ(data[width + start + 2], 7);
    }
    std::filesystem::remove(path);
}
