#include "simulation/population/projection_range.h"
#include "simulation/population/setup/initial_snapshot.h"
#include "simulation/population/setup_data.h"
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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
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
    snapshot.records.cells = {first, second, third};
    snapshot.attacks.records = {{.target = 1}, {.target = 0}, {.target = gpu_no_contact}};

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
    small.records.cells.push_back(cell);
    small.attacks.records.push_back({.target = gpu_no_contact});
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

template<> struct Sentinels<identity_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.records.cells[1].id = 1;
        return {{"ID", "none", {0}, {1}, Sharing::dense}};
    }
};

template<> struct Sentinels<cycle_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.records.cells[0].death = -1;
        s.records.cells[0].phase = 5;
        s.records.cells[1].death = 0;
        s.records.cells[1].phase = 7;
        s.records.cells[0].elapsed = 11;
        s.records.cells[1].elapsed = 23;
        return {{"cell_type", "none", {42}, {43}, Sharing::dense}, {"cycle_model", "none", 8, 9},
                {"current_phase", "none", 60, 61}, {"elapsed_time_in_phase", "min", 11, 23}};
    }
};

template<> struct Sentinels<death_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data& custom)
    {
        Sentinels<cycle_observations>::setup(s, custom);
        s.records.cells[0].death_rates[0] = 1;
        s.records.cells[0].death_rates[1] = 2;
        s.records.cells[1].death_rates[0] = 3;
        s.records.cells[1].death_rates[1] = 4;
        return {{"current_cycle_phase_exit_rate", "1/min", 12, 13}, {"dead", "none", 0, 1},
                {"current_death_model", "none", 1, 0}, {"death_rates", "1/min", {1, 2}, {3, 4}, Sharing::imported}};
    }
};

template<> struct Sentinels<total_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.records.cells[0].phenotype.total = 64;
        s.records.cells[1].phenotype.total = 128;
        return {{"total_volume", "cubic microns", {64}, {128}, Sharing::shared_volume}};
    }
};

template<> struct Sentinels<components_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        for (int i = 0; i < 2; ++i)
        {
            auto& p = s.records.cells[i].phenotype;
            p.total = 64 + i * 64;
            p.nuclear = 8 + i * 8;
            p.fluid = 16 + i * 48;
            p.calcified = .25 + .5 * i;
        }
        return {{"nuclear_volume", "cubic microns", {8}, {16}, Sharing::shared_volume},
                {"cytoplasmic_volume", "cubic microns", {56}, {112}, Sharing::shared_volume},
                {"fluid_fraction", "none", {.25}, {.5}, Sharing::shared_volume},
                {"calcified_fraction", "none", .25, .75}};
    }
};

template<> struct Sentinels<motion_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.records.cells[0].volume.geometry_type = 1;
        s.records.cells[0].kinematics.pressure = 9;
        s.records.cells[1].kinematics.pressure = 19;
        return {{"polarity", "none", {21}, {11}, Sharing::shareable},
                {"velocity", "micron/min", {0, 0, 0}, {0, 0, 0}, Sharing::shareable},
                {"pressure", "none", {9}, {19}, Sharing::imported}};
    }
};

template<> struct Sentinels<nuclei_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.records.cells[0].volume.nuclei = 2;
        s.records.cells[1].volume.nuclei = 5;
        return {{"number_of_nuclei", "none", 2, 5}};
    }
};

template<> struct Sentinels<geometry_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        for (int i = 0; i < 2; ++i)
        {
            auto& p = s.records.cells[i].phenotype;
            p.cytoplasmic_rate = 1 + i * 10;
            p.nuclear_rate = 2 + i * 10;
            p.fluid_rate = 3 + i * 10;
            p.calcification_rate = 4 + i * 10;
            s.records.cells[i].volume.cytoplasmic_target = 5 + i * 10;
            p.target_nuclear = 6 + i * 10;
            p.target_fluid = 7 + i * 10;
            s.records.cells[i].volume.radius = 8 + i * 10;
            p.nuclear = 8 + i * 8;
            p.total = 64 + i * 64;
        }
        return {{"cytoplasmic_biomass_change_rate", "1/min", 1, 11},
                {"nuclear_biomass_change_rate", "1/min", 2, 12},
                {"fluid_change_rate", "1/min", 3, 13},
                {"calcification_rate", "1/min", 4, 14},
                {"target_solid_cytoplasmic", "cubic microns", 5, 15},
                {"target_solid_nuclear", "cubic microns", 6, 16},
                {"target_fluid_fraction", "none", 7, 17},
                {"radius", "microns", {8}, {18}, Sharing::dense},
                {"nuclear_radius", "microns", {real(radius_from_volume(8))}, {real(radius_from_volume(16))}, Sharing::shared_volume},
                {"surface_area", "square microns", {real(64 / radius_from_volume(64) * 3)},
                 {real(128 / radius_from_volume(128) * 3)}, Sharing::shared_volume}};
    }
};

template<> struct Sentinels<motility_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        for (int i = 0; i < 2; ++i)
        {
            s.records.cells[i].death = i - 1;
            auto& k = s.records.cells[i].kinematics;
            k.speed = 2 + i * 100;
            for (int a = 0; a < 3; ++a)
            {
                k.bias_direction[a] = 3 + a + i * 100;
                k.motility[a] = 7 + a + i * 100;
            }
        }
        return {{"is_motile", "none", 1, 0},
                {"persistence_time", "min", {1}, {101}, Sharing::shareable},
                {"migration_speed", "micron/min", 2, 102},
                {"migration_bias_direction", "none", {3, 4, 5}, {103, 104, 105}, Sharing::projected},
                {"migration_bias", "none", {6}, {106}, Sharing::shareable},
                {"motility_vector", "micron/min", {7, 8, 9}, {107, 108, 109}, Sharing::imported},
                {"chemotaxis_index", "none", {0}, {2}, Sharing::shareable},
                {"chemotaxis_direction", "none", {1}, {-1}, Sharing::shareable},
                {"chemotactic_sensitivities", "none", {10, 11, 12}, {110, 111, 112}, Sharing::shareable}};
    }
};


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
        s.records.cells[1].type = 1;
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
        chemical_observations::describe(frame,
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
        snapshot.records.cells[0].death = -1;
        snapshot.records.cells[1].type = 1;
        snapshot.secretion.columns = {{}, {7, 8}, {}};
        snapshot.internalized.amounts = {13, 14, 15, 16, 17, 18};
        snapshot.intracellular.release = {19, 20, 21, 22, 23, 24};
        snapshot.intracellular.transfer = {25, 26, 27, 28, 29, 30};
        snapshot.intracellular.amounts.resize(6);
        snapshot.records.cells[1].substrate_profile = 1;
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
        snapshot.records.cells[0].phenotype.total = 2000;
        snapshot.records.cells[1].phenotype.total = 1000;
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

template<> struct Sentinels<position_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.records.locations.resize(2);
        s.records.frame.origin[0] = 10;
        for (int i = 0; i < 6; ++i) s.records.locations[i / 3].position[i % 3] = coordinate(i + 1);
        return {{"position", "microns", {11, 2, 3}, {14, 5, 6}, Sharing::dense}};
    }
};

template<> struct Sentinels<plate_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.plate.tracked = s.plate.vertical = s.extrusion.tracked = s.footprints.tracked = true;
        s.plate.rows = {{0, true}, {2, false}};
        s.extrusion.rows = {{3}, {4}};
        s.footprints.rows = {{8, 5}, {16, 6}};
        s.records.cells[0].phenotype.total = 64;
        s.records.cells[1].phenotype.total = 192;
        s.records.locations.resize(2);
        s.records.locations[1].position[0] = coordinate(20);
        s.footprints.coating = {0, 0, 10, .25};
        return {{"plate_gap_um", "micron", 0, 2}, {"plate_attached", "none", 1, 0},
                {"plate_floor_contact", "none", 1, 0}, {"plate_half_height_um", "micron", 6, 9},
                {"extrusion_remaining_um", "micron", 3, 4}, {"plate_area_um2", "micron^2", 8, 16},
                {"plate_height_um", "micron", 8, 12},
                {"mechanical_radius_um", "micron", std::sqrt(8 / cell_footprint::pi), std::sqrt(16 / cell_footprint::pi)},
                {"plate_traction_pN", "pN", 5, 6}, {"plate_coated_fraction", "none", 1, .25}};
    }
};

template<> struct Sentinels<sheet_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.sheet.tracked = s.sheet.basal_fibers = s.sheet.anchorage = true;
        s.sheet.rows = {
            {{1, 2, 3, 4}, {5, 6}, {7, 8}, {11, 12, {13, 14}, 15, 16}, 19, 20, {17, 18}},
            {{21, 22, 23, 24}, {25, 26}, {27, 28}, {31, 32, {33, 34}, 35, 36}, 39, 40, {37, 38}}};
        for (int i = 0; i < 2; ++i)
        {
            s.records.cells[i].kinematics.previous_velocity[0] = 9 + 20 * i;
            s.records.cells[i].kinematics.previous_velocity[1] = 10 + 20 * i;
        }
        return {{"sheet_area_um2", "micron^2", 1, 21}, {"sheet_perimeter_um", "micron", 2, 22},
                {"sheet_free_edge_um", "micron", 3, 23}, {"sheet_neighbors", "cells", 4, 24},
                {"sheet_elastic_force_pN", "pN", {5, 6}, {25, 26}, Sharing::projected},
                {"sheet_edge_drive_pN", "pN", {7, 8}, {27, 28}, Sharing::projected},
                {"sheet_step_velocity_um_min", "micron/min", {9, 10}, {29, 30}, Sharing::projected},
                {"sheet_fiber_recruitment", "none", 11, 31}, {"sheet_edge_load_pN", "pN", 12, 32},
                {"sheet_crawl_force_pN", "pN", {13, 14}, {33, 34}, Sharing::projected},
                {"sheet_aligned_load_pN", "pN", 15, 35}, {"sheet_isotropic_load_pN", "pN", 16, 36},
                {"sheet_substrate_reaction_pN", "pN", {17, 18}, {37, 38}, Sharing::projected},
                {"sheet_local_area_um2", "micron^2", 19, 39}, {"sheet_drag_pN_min_per_um", "pN min/micron", 20, 40}};
    }
};

template<> struct Sentinels<orientation_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& snapshot, Custom_Cell_Data&)
    {
        for (int i = 0; i < 6; ++i) snapshot.records.cells[i / 3].kinematics.orientation[i % 3] = i + 1;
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

template<> struct Sentinels<contact_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.attacks.records = {{13, 14, 1}, {23, 24, gpu_no_contact}};
        return {{"total_attack_time", "min", 13, 23},
                {"contact_with_basement_membrane", "none", {0}, {0}, Sharing::shareable}};
    }
};

template<> struct Sentinels<mechanics_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.records.cells[0].adhesion = {1, 8};
        s.records.cells[1].adhesion = {0, 108};
        s.adhesion.profiles = std::make_shared<const std::vector<real>>(std::initializer_list<real>{5, 6});
        return {
            {"cell_cell_adhesion_strength", "micron/min", {1}, {101}, Sharing::shareable},
            {"cell_BM_adhesion_strength", "micron/min", {2}, {102}, Sharing::shareable},
            {"cell_cell_repulsion_strength", "micron/min", {3}, {103}, Sharing::shareable},
            {"cell_BM_repulsion_strength", "micron/min", {4}, {104}, Sharing::shareable},
            {"cell_adhesion_affinities", "none", {5, 6}, {105, 106}, Sharing::shareable},
            {"relative_maximum_adhesion_distance", "none", {7}, {107}, Sharing::shareable},
            {"maximum_number_of_attachments", "none", {8}, {108}, Sharing::shareable},
            {"attachment_elastic_constant", "1/min", {9}, {109}, Sharing::shareable},
            {"attachment_rate", "1/min", {10}, {110}, Sharing::shareable},
            {"detachment_rate", "1/min", {11}, {111}, Sharing::shareable}};
    }
};

template<> struct Sentinels<interactions_observations>
{
    static std::vector<ExpectedColumn> setup(resident_snapshot& s, Custom_Cell_Data&)
    {
        s.attacks.records = {{13, 14, 1}, {23, 24, gpu_no_contact}};
        s.records.cells[1].id = 1;
        for (unsigned int i = 0; i < 2; ++i)
        {
            s.records.cells[i].phenotype.damage = 41 + i * 100;
            s.records.cells[i].phenotype.damage_rate = 42 + i * 100;
            s.records.cells[i].phenotype.repair_rate = 43 + i * 100;
        }
        return {
            {"apoptotic_phagocytosis_rate", "1/min", {21}, {121}, Sharing::shareable},
            {"necrotic_phagocytosis_rate", "1/min", {22}, {122}, Sharing::shareable},
            {"other_dead_phagocytosis_rate", "1/min", {23}, {123}, Sharing::shareable},
            {"live_phagocytosis_rates", "1/min", {24, 25}, {124, 125}, Sharing::shareable},
            {"attack_rates", "1/min", {26, 27}, {126, 127}, Sharing::shareable},
            {"immunogenicities", "none", {28, 29}, {128, 129}, Sharing::shareable},
            {"attack_target", "none", 1, -1},
            {"attack_damage_rate", "1/min", {30}, {130}, Sharing::shareable},
            {"attack_duration", "min", {31}, {131}, Sharing::shareable},
            {"attack_total_damage_delivered", "none", 14, 24},
            {"fusion_rates", "1/min", {32, 33}, {132, 133}, Sharing::shareable},
            {"transformation_rates", "1/min", {34, 35}, {134, 135}, Sharing::shareable},
            {"asymmetric_division_probabilities", "none", {36, 37}, {136, 137}, Sharing::shareable},
            {"damage", "none", 41, 141},
            {"damage_rate", "1/min", {42}, {142}, Sharing::shareable},
            {"damage_repair_rate", "1/min", {43}, {143}, Sharing::shareable}};
    }
};

void set_parameters(Phenotype& phenotype, double offset)
{
    auto& motion = phenotype.motility;
    motion.is_motile = true;
    motion.persistence_time = offset + 1;
    motion.migration_bias = offset + 6;
    motion.chemotaxis_index = offset ? 2 : 0;
    motion.chemotaxis_direction = offset ? -1 : 1;
    motion.chemotactic_sensitivities = {offset + 10, offset + 11, offset + 12};
    auto& m = phenotype.mechanics;
    m.cell_cell_adhesion_strength = offset + 1;
    m.cell_BM_adhesion_strength = offset + 2;
    m.cell_cell_repulsion_strength = offset + 3;
    m.cell_BM_repulsion_strength = offset + 4;
    m.cell_adhesion_affinities = {offset ? 105.0 : 55.0, offset ? 106.0 : 56.0};
    m.relative_maximum_adhesion_distance = offset + 7;
    m.maximum_number_of_attachments = 58;
    m.attachment_elastic_constant = offset + 9;
    m.attachment_rate = offset + 10;
    m.detachment_rate = offset + 11;
    auto& i = phenotype.cell_interactions;
    i.apoptotic_phagocytosis_rate = offset + 21;
    i.necrotic_phagocytosis_rate = offset + 22;
    i.other_dead_phagocytosis_rate = offset + 23;
    i.live_phagocytosis_rates = {offset + 24, offset + 25};
    i.attack_rates = {offset + 26, offset + 27};
    i.immunogenicities = {offset + 28, offset + 29};
    i.attack_damage_rate = offset + 30;
    i.attack_duration = offset + 31;
    i.total_damage_delivered = offset + 50;
    i.fusion_rates = {offset + 32, offset + 33};
    phenotype.cell_transformations.transformation_rates = {offset + 34, offset + 35};
    phenotype.cycle.asymmetric_division.asymmetric_division_probabilities = {offset + 36, offset + 37};
}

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
    concentrations_observations::describe(empty,
        [&](auto name, auto units, auto width, auto, auto) {
            ++labels;
            EXPECT_EQ(name(fields), "intracellular_A");
            EXPECT_EQ(units, "mM");
            EXPECT_EQ(width, 1u);
        });
    EXPECT_EQ(labels, 1u);
    snapshot.records.cells.resize(1);
    EXPECT_THROW((void)(Snapshot_Schema{snapshot, custom, fields, Snapshot_Format::compact, flux}), std::logic_error);
    snapshot.intracellular.amounts = {1};
    const Snapshot_Schema frame{snapshot, custom, fields, Snapshot_Format::compact, flux};
    concentrations_observations::describe(frame,
        Row_Sink{Snapshot_Row{frame, 0, custom}, [](real value) { EXPECT_EQ(value, 0); }});
}

template<class Family> void check_columns()
{
    resident_snapshot snapshot{};
    Custom_Cell_Data custom;
    const Flux_Projection flux({}, {});
    const std::vector<std::string> fields{"A", "B", "C"};
    const Snapshot_Schema empty{snapshot, custom, fields, Snapshot_Format::compact, flux, 2};
    unsigned mandatory = 0;
    Family::describe(empty, [&](auto...) { ++mandatory; });
    std::array<resident_type, 2> types{};
    types[0].polarity = 11;
    types[1].polarity = 21;
    constexpr unsigned required =
        std::same_as<Family, exchange_observations> ? 7 :
        std::same_as<Family, identity_observations> ? 1 :
        std::same_as<Family, cycle_observations> || std::same_as<Family, death_observations> ? 4 :
        std::same_as<Family, total_observations> || std::same_as<Family, nuclei_observations> ? 1 :
        std::same_as<Family, components_observations> ? 4 : std::same_as<Family, geometry_observations> ? 10 :
        std::same_as<Family, motion_observations> ? 3 : std::same_as<Family, motility_observations> ? 9 :
        std::same_as<Family, contact_observations> ? 2 :
        std::same_as<Family, mechanics_observations> ? 10 : std::same_as<Family, interactions_observations> ? 16 :
        std::same_as<Family, position_observations> || std::same_as<Family, orientation_observations> ? 1 : 0;
    EXPECT_EQ(mandatory, required);
    std::array<Phenotype, 2> phenotypes;
    set_parameters(phenotypes[0], 0);
    set_parameters(phenotypes[1], 100);
    Cycle_Model live, dead;
    live.code = 8;
    dead.code = 9;
    live.add_phase(60, "live");
    dead.add_phase(61, "dead");
    live.add_phase_link(0, 0);
    dead.add_phase_link(0, 0);
    live.transition_rate(0, 0) = 12;
    dead.transition_rate(0, 0) = 13;
    phenotypes[0].cycle.sync_to_cycle_model(live);
    phenotypes[0].death.current_death_model_index = 1;
    phenotypes[1].death.add_death_model(0, &dead);
    types[0].live_phase = 5;
    types[0].deaths[0].first_phase = 7;
    snapshot.records.cells.resize(2);
    std::vector<ExpectedColumn> expected;
    {
        auto columns = Sentinels<Family>::setup(snapshot, custom);
        ASSERT_FALSE(columns.empty());
        expected.insert(expected.end(), columns.begin(), columns.end());
    }
    ASSERT_FALSE(expected.empty());
    const Secretion secretion{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12}};
    for (auto& phenotype : phenotypes) phenotype.secretion = secretion;
    const auto check = [&] {
        const Snapshot_Schema frame{snapshot, custom, fields, Snapshot_Format::compact, flux, 2, 2};
        std::size_t labels = 0;
        Family::describe(frame, [&](auto name, std::string_view units, std::size_t width, Sharing policy, auto) {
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
            Family::describe(frame, Row_Sink{Snapshot_Row{frame, record, custom, &phenotypes[record], false, types, 42 + static_cast<int>(record)},
                [&](real component) { actual.push_back(component); }});
            EXPECT_EQ(actual, wanted);
        }
    };
    check();
    snapshot.projection.rows.resize(3);
    snapshot.projection.rows[1].id = 1;
    snapshot.projection.profile_indices = {0, 1, 0};
    check();
    snapshot.projection.rows.clear();
    snapshot.projection.profile_indices.clear();
    snapshot.imported.rows.types = {1, 0};
    snapshot.imported.rows.orientations = {{{1, 2, 3}}, {{4, 5, 6}}};
    snapshot.imported.seed_types = {snapshot.records.cells[1], snapshot.records.cells[0]};
    check();
    if constexpr (std::same_as<Family, metabolic_observations> || std::same_as<Family, energy_observations>)
    {
        snapshot.metabolism.values.clear();
        snapshot.atp_rates.values.clear();
        snapshot.buffer.values.clear();
        snapshot.biosynthesis.values.clear();
        const Snapshot_Schema frame{snapshot, custom, fields, Snapshot_Format::compact, flux};
        Family::describe(frame, Row_Sink{Snapshot_Row{frame, 1, custom},
            [](real component) { EXPECT_EQ(component, 0); }});
    }
}
}

TEST(SnapshotObservations, EveryFamilyHasIndependentLabelsUnitsAndRows)
{
    Snapshot_Observations::each([]<class Family> {
        check_columns<Family>();
    });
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
    snapshot.imported.rows.types = {0, 0};
    snapshot.imported.seed_types.resize(1);
    snapshot.records.locations.resize(2);
    snapshot.imported.rows.orientations = {{{1, 2, 3}}, {{4, 5, 6}}};
    const Snapshot_Schema frame{snapshot, custom, {}, Snapshot_Format::compact, flux};
    ASSERT_TRUE(frame.imported);
    std::vector<Snapshot_Label> labels;
    int width = 0;
    const Label_Buffer add{labels, width};
    const Schema_Sink label{frame, add};
    orientation_observations::describe(frame, label);
    custom_observations::describe(frame, label);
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
    const Row_Buffer buffer{output, index};
    const Row_Sink emit{Snapshot_Row{frame, 1, custom}, buffer};
    orientation_observations::describe(frame, emit);
    custom_observations::describe(frame, emit);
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
    std::vector<real> values;
    const Row_Sink sink{Snapshot_Row{frame, 1, defaults}, [&](real v) { values.push_back(v); }};
    custom_observations::describe(frame, sink);
    EXPECT_EQ(values, (std::vector<real>{8, 1, 2, 3, 10}));
    defaults.vector_value(0).pop_back();
    EXPECT_THROW(custom_observations::describe(frame, sink), std::logic_error);
    snapshot.custom_data.values = {1, 2};
    EXPECT_THROW((void)(Snapshot_Schema{snapshot, custom, {}, Snapshot_Format::compact, flux}), std::logic_error);
}

TEST(SnapshotObservations, ProjectedDenseBytesUsePhysicalSlots)
{
    using namespace PhysiCell;
    using namespace BioFVM;
    resident_snapshot snapshot{};
    snapshot.records.cells.resize(1);
    snapshot.projection.rows.resize(2);
    snapshot.projection.profile_indices = {0, 0};
    snapshot.projection.rows[0].id = max_exact_snapshot_id + 1;
    snapshot.projection.rows[1].id = 27;
    snapshot.projection.rows[1].pressure = -real(0);
    snapshot.projection.rows[0].position[2] = 11;
    snapshot.projection.rows[1].position[2] = 13;
    snapshot.projection.rows[0].orientation[1] = 3;
    snapshot.projection.rows[1].orientation[2] = 7;
    const Custom_Cell_Data custom;
    const Flux_Projection flux({}, {});
    const auto path = std::filesystem::temp_directory_path() /
        ("physicell_dense_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    for (bool volumes : {false, true})
    {
        snapshot.projection.dense_volume = volumes;
        const Snapshot_Schema frame{snapshot, custom, {}, Snapshot_Format::compact, flux};
        EXPECT_FALSE(frame.shared(Sharing::imported));
        EXPECT_TRUE(frame.shared(Sharing::projected));
        EXPECT_EQ(frame.shared(Sharing::shared_volume), !volumes);
        if (volumes) snapshot.projection.volumes.resize(2, {10, 5, 1});
        Binary_File file(path.string());
        write_projected_rows(file, snapshot.projection.rows, snapshot.projection.volumes);
        file.finish();
        const auto width = volumes ? Volume_Row{}.size() : Projected_Row{}.size();
        const auto start = volumes ? 9 : 5;
        std::vector<real> data(2 * width);
        ASSERT_EQ(std::filesystem::file_size(path), data.size() * sizeof(real));
        std::ifstream input(path, std::ios::binary);
        input.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(real));
        EXPECT_EQ(data[3], 11);
        EXPECT_EQ(data[width + 3], 13);
        EXPECT_EQ(data[start + 1], 3);
        EXPECT_EQ(data[width + start + 2], 7);
        input.close();

        const auto& projection = snapshot.projection;
        Binary_File streamed(path.string());
        std::array<gpu_cell_id, 2> ids{};
        for (std::size_t slot = 0; slot < ids.size(); ++slot)
            write_streamed_batch(streamed, std::span{ids}.subspan(slot, 1),
                std::span{projection.rows}.subspan(slot, 1),
                volumes ? std::span{projection.volumes}.subspan(slot, 1) : std::span<const resident_snapshot_volume>{});
        streamed.finish();
        EXPECT_EQ(ids[0], max_exact_snapshot_id + 1);
        EXPECT_EQ(ids[1], 27u);
        ASSERT_EQ(std::filesystem::file_size(path), data.size() * sizeof(real));
        std::ifstream stream_input(path, std::ios::binary);
        std::vector<real> streamed_data(data.size());
        stream_input.read(reinterpret_cast<char*>(streamed_data.data()), data.size() * sizeof(real));
        EXPECT_EQ(std::memcmp(data.data(), streamed_data.data(), data.size() * sizeof(real)), 0);
    }
    std::filesystem::remove(path);
}

TEST(SnapshotObservations, AxialPositionAndCoatingEligibility)
{
    using namespace BioFVM;
    using namespace PhysiCell;
    resident_snapshot s{};
    s.records.cells.resize(2);
    Custom_Cell_Data custom;
    Sentinels<plate_observations>::setup(s, custom);
    const Flux_Projection flux({}, {});
    const Snapshot_Schema frame{s, custom, {}, Snapshot_Format::legacy, flux};
    s.records.frame.origin[2] = 100;
    for (std::size_t i = 0; i < 2; ++i)
    {
        std::vector<real> position;
        position_observations::describe(frame, Row_Sink{Snapshot_Row{frame, i, custom},
            [&](real component) { position.push_back(component); }});
        ASSERT_EQ(position.size(), 3u);
        EXPECT_EQ(position[2], i ? 11 : 6);
    }
    const auto coated = [&] {
        bool found = false;
        plate_observations::describe(frame, [&](auto name, auto, auto, auto, auto) {
            found |= std::string_view(name(frame.fields)) == "plate_coated_fraction";
        });
        return found;
    };
    EXPECT_TRUE(coated());
    s.footprints.coating.radius_um = 0;
    EXPECT_FALSE(coated());
    s.footprints.coating.radius_um = 10;
    s.footprints.tracked = false;
    EXPECT_FALSE(coated());
    s.records.cells[1].volume.radius = 4;
    const Snapshot_Row sphere{frame, 1, custom};
    EXPECT_EQ(sphere.axial.center, 6);
    EXPECT_EQ(sphere.axial.half_height, 4);
}

TEST(SnapshotObservations, ImportedMeasurementsPrecedeCoatingAndSheetReconstruction)
{
    using namespace BioFVM;
    Population_Setup initial{};
    initial.imports.types = {0, 0, 0};
    initial.seed_types.resize(1);
    initial.seed_types[0].phenotype.total = 256;
    initial.seed_types[0].volume.radius = 4;
    initial.locations.resize(3);
    initial.locations[1].position[0] = coordinate(30);
    initial.locations[2].position[0] = coordinate(60);
    initial.plate.resize(1);
    auto& p = initial.plate.front();
    p.initial_gap_um = 1;
    p.spreading = {.initial_area = 32, .target_area = 64, .relaxation_min = 1, .minimum_height = 1,
                   .maximum_height = 16, .traction_min = 1, .initial_traction = initial_traction_mode::equilibrium,
                   .traction_pN_per_um2 = 2};
    initial.coating = {0, 0, 10, .25};
    initial.measurements = {{0, measured_quantity::plate_traction, 0, 17},
                            {0, measured_quantity::plate_area, 0, 48},
                            {0, measured_quantity::plate_gap, 0, 0},
                            {0, measured_quantity::plate_attached, 0, 1},
                            {1, measured_quantity::plate_attached, 0, 1},
                            {1, measured_quantity::plate_gap, 0, 0},
                            {1, measured_quantity::plate_area, 0, 40}};
    initial.sheet.radius_um = 10;
    initial.sheet.preferred_height_um = 4;
    initial.sheet.drag_pN_min_per_um = 1;
    const auto s = PhysiCell::take_imported_initial_snapshot(initial);
    EXPECT_FALSE(s.imports_share_type_defaults());
    EXPECT_FALSE(s.extrusion.tracked);
    EXPECT_EQ(s.footprints.rows[0].area, 48);
    EXPECT_EQ(s.footprints.rows[0].traction, 17);
    EXPECT_EQ(s.footprints.rows[1].traction, 20);
    EXPECT_EQ(s.footprints.rows[2].traction, 0);
    EXPECT_EQ(s.plate.rows[2].gap_um, 1);
    ASSERT_EQ(s.sheet.rows.size(), 3u);
    EXPECT_NEAR(s.sheet.rows[0].boundary.area, 100 * std::numbers::pi, 1e-4);
    EXPECT_NEAR(s.sheet.rows[1].boundary.area, 100 * std::numbers::pi, 1e-4);
    EXPECT_EQ(s.sheet.rows[2].boundary.area, 0);
}

TEST(SnapshotIds, GraphSidecarsRemapHistoryByStableId)
{
    using namespace BioFVM;
    using namespace PhysiCell;
    resident_snapshot snapshot{};
    snapshot.records.cells.resize(3);
    snapshot.records.cells[0].id = 32;
    snapshot.records.cells[1].id = 10;
    snapshot.records.cells[2].id = 44;
    // 21 was removed and 44 was born since mechanics ran.
    snapshot.history = {{10, 21, 32}, {0, 2, 4, 6}, {1, 2, 0, 2, 1, 0}};
    snapshot.springs = {{0, 2, 3, 4}, {2, 1, 0, 0}};
    const auto directory = std::filesystem::temp_directory_path() /
        ("physicell_graphs_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory);
    const auto base = (directory / "frame").string();
    const auto read = [](const auto& path) {
        std::ifstream input(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(input), {});
    };
    const auto csr = [](std::vector<unsigned int> words) {
        return std::string(reinterpret_cast<const char*>(words.data()), words.size() * sizeof(unsigned int));
    };
    const auto compact = write_snapshot_graphs(snapshot, base, Snapshot_Format::compact);
    EXPECT_EQ(compact.neighbors, base + "_neighbors.bin");
    EXPECT_EQ(compact.springs, base + "_springs.bin");
    EXPECT_EQ(read(compact.neighbors), csr({0, 1, 2, 2, 1, 0}));
    EXPECT_EQ(read(compact.springs), csr({0, 2, 3, 4, 2, 1, 0, 0}));
    const auto legacy = write_snapshot_graphs(snapshot, base, Snapshot_Format::legacy);
    EXPECT_EQ(read(legacy.neighbors), "32: 10\n10: 32\n44: ");
    EXPECT_EQ(read(legacy.attached), "32: \n10: \n44: ");
    EXPECT_EQ(read(legacy.springs), "32: 44,10\n10: 32\n44: 32");
    snapshot.history.ids = {32, 10, 44};
    write_snapshot_graphs(snapshot, base, Snapshot_Format::compact);
    EXPECT_EQ(read(compact.neighbors), csr({0, 2, 4, 6, 1, 2, 0, 2, 1, 0}));
    std::filesystem::remove_all(directory);
}

TEST(SnapshotObservations, InitialMechanicsRuleOverridesAndAttackFallbacks)
{
    using namespace BioFVM;
    using namespace PhysiCell;
    resident_snapshot snapshot{};
    snapshot.records.cells.resize(2);
    snapshot.records.cells[0].adhesion = {1, 12};
    snapshot.records.cells[1].id = max_exact_snapshot_id + 1;
    Phenotype phenotype;
    set_parameters(phenotype, 0);
    Custom_Cell_Data custom;
    const Flux_Projection flux({}, {});
    const Snapshot_Schema schema{snapshot, custom, {}, Snapshot_Format::compact, flux, 2};
    Snapshot_Row row{schema, 0, custom, &phenotype, true};
    std::vector<double> values;
    const auto emit = [&](double v) { values.push_back(v); };
    mechanics_observations::describe(schema, Row_Sink{row, emit});
    EXPECT_EQ(values, (std::vector<double>{1, 2, 3, 4, 55, 56, 7, 58, 9, 10, 11}));
    EXPECT_EQ(captured_attack(row).time, 0);
    EXPECT_EQ(captured_attack(row).delivered, 50);
    EXPECT_EQ(captured_attack(row).target, gpu_no_contact);
    row.initial = false;
    snapshot.attacks.records = {{1, 2, 1}, {}};
    snapshot.rule_state.layout = std::make_shared<rule_rate_layout>(
        rule_rate_layout{{0, 1}, {{rule_target{resident_behavior::attack, 1}.key(), 0}}});
    snapshot.rule_state.values = {77, 88};
    snapshot.rule_state.width = 1;
    values.clear();
    interactions_observations::describe(schema, Row_Sink{row, emit});
    ASSERT_EQ(values.size(), 22u);
    EXPECT_EQ(values[5], 26);
    EXPECT_EQ(values[6], 77);
    EXPECT_TRUE(std::isnan(values[9]));
}

TEST(SnapshotObservations, OnlyLegacyRepeatsThePhaseTimerAfterExitRate)
{
    using namespace PhysiCell;
    BioFVM::resident_snapshot snapshot;
    Custom_Cell_Data custom;
    const Flux_Projection flux({}, {});
    for (auto format : {Snapshot_Format::legacy, Snapshot_Format::compact})
    {
        const Snapshot_Schema frame{snapshot, custom, {}, format, flux, 1, 2};
        std::vector<Snapshot_Label> labels;
        int width = 0;
        Snapshot_Observations{frame}.visit(Schema_Sink{frame, Label_Buffer{labels, width}});
        ASSERT_GE(labels.size(), 8u);
        EXPECT_EQ(labels[0].name, "ID");
        EXPECT_EQ(labels[1].name, "position");
        EXPECT_EQ(labels[2].name, "total_volume");
        EXPECT_EQ(labels[3].name, "cell_type");
        EXPECT_EQ(labels[6].name, "elapsed_time_in_phase");
        EXPECT_EQ(std::ranges::count(labels, "elapsed_time_in_phase", &Snapshot_Label::name),
                  format == Snapshot_Format::legacy ? 2 : 1);
        const auto exit = std::ranges::find(labels, "current_cycle_phase_exit_rate", &Snapshot_Label::name);
        ASSERT_NE(exit, labels.end());
        ASSERT_NE(exit + 1, labels.end());
        EXPECT_EQ((exit + 1)->name, format == Snapshot_Format::legacy ? "elapsed_time_in_phase" : "dead");
    }
}

TEST(SnapshotObservations, DenseLayoutRejectsEqualWidthSubstitutions)
{
    using namespace PhysiCell;
    using namespace BioFVM;
    const Custom_Cell_Data custom;
    const Flux_Projection flux({}, {});
    for (int mode = 0; mode < 3; ++mode)
    {
        resident_snapshot snapshot{};
        if (mode == 0)
        {
            snapshot.imported.rows.types = {0};
            snapshot.imported.seed_types.resize(1);
        }
        else
        {
            snapshot.records.cells.resize(1);
            snapshot.projection.rows.resize(1);
            snapshot.projection.profile_indices = {0};
            snapshot.projection.dense_volume = mode == 2;
        }
        const Snapshot_Schema schema{snapshot, custom, {}, Snapshot_Format::compact, flux, 1, resident_death_models};
        std::vector<Snapshot_Label> labels;
        int width = 0;
        Snapshot_Observations{schema}.visit(Schema_Sink{schema, Label_Buffer{labels, width}});
        EXPECT_NO_THROW(validate_dense_layout(schema, labels));
        int dense = 0;
        for (const auto& label : labels)
            if (!label.shared_by_type) dense += label.size;
        EXPECT_EQ(dense, 9 + 6 * mode);
        std::swap(labels[0].name, labels[1].name);
        EXPECT_THROW(validate_dense_layout(schema, labels), std::logic_error);
    }
}

TEST(SnapshotObservations, PhysicalSlotsAndRepresentativeBounds)
{
    using namespace BioFVM;
    projection_range range;
    EXPECT_THROW(range.validate(0, 1, 0), std::invalid_argument);
    range.publish(2);
    EXPECT_NO_THROW(range.validate(1, 1, 1));
    EXPECT_THROW(range.validate(1, 2, 0), std::invalid_argument);
    EXPECT_THROW(range.validate(0, 2, 1), std::invalid_argument);
    range.invalidate();
    EXPECT_THROW(range.validate(0, 1, 0), std::invalid_argument);

    resident_snapshot snapshot{};
    snapshot.records.cells.resize(1);
    auto& projection = snapshot.projection;
    projection.streamed_ids = {42, 93};
    projection.profile_indices = {0, 0};
    EXPECT_NO_THROW(projection.validate(1));
    EXPECT_EQ(snapshot.id(1), 93u);
    EXPECT_THROW(snapshot.id(2), std::out_of_range);
    EXPECT_THROW(snapshot.cell(1), std::out_of_range);
    projection.profile_indices.back() = 1;
    EXPECT_THROW(projection.validate(1), std::logic_error);
    projection.reset_selection();
    projection.prepare(1, false);
    EXPECT_EQ(snapshot.size(), 1u);
    EXPECT_TRUE(projection.profile_indices.empty());
}
