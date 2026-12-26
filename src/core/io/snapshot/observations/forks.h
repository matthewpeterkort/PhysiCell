#pragma once

#include "io/snapshot/observations/scalars.h"

namespace PhysiCell
{
struct fork_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& snapshot = schema.snapshot;
        const auto& sites = snapshot.replication_forks;
        const auto& labels = snapshot.fork_labels;
        const auto& repair = snapshot.fork_recovery;
        const auto profile = [&](std::size_t slot) -> const auto& {
            return sites.profiles[snapshot.cell(slot).type];
        };
        const auto field = [&](const auto& rows, const char* name, const char* units, auto member) {
            scalar(visit, [=](const auto&) { return name; }, units,
                   [&](std::size_t slot) { return rows[slot].*member; });
        };
        const auto index = [](unsigned column, std::size_t offset = 0) {
            return column == BioFVM::no_chemical_index ? -1.0 : double(column + offset);
        };
        if (sites.enabled)
        {
            using State = BioFVM::replication_forks;
            field(sites.values, "mcm_phosphorylated_fraction", "none", &State::phosphorylated);
            field(sites.values, "fired_origins", "origins", &State::fired);
            field(sites.values, "active_forks", "forks", &State::active);
            field(sites.values, "stalled_forks", "forks", &State::stalled);
            field(sites.values, "restarted_forks", "forks", &State::restarted);
            field(sites.values, "collapsed_forks", "forks", &State::collapsed);
            field(sites.values, "completed_forks", "forks", &State::completed);
            scalar(visit, [](auto) { return "remaining_template_bp"; }, "bp", [&](auto slot) {
                const auto& p = profile(slot);
                const auto target = snapshot.mitosis.enabled
                    ? snapshot.mitosis.values[slot].target(p.mitosis, p.replication.target) : p.replication.target;
                return p.forks.enabled() ? (target - snapshot.replication[slot].progress) / p.forks.fmol_per_bp : 0;
            });
            field(sites.values, "unresolved_bp", "bp", &State::unresolved_bp);
            field(sites.values, "inherited_bp", "bp", &State::inherited_bp);
            field(sites.values, "gap_filled_bp", "bp", &State::repaired_bp);
            scalar(visit, [](auto) { return "inherited_loci"; }, "loci",
                   [&](auto slot) { return sites.values[slot].inherited_loci(profile(slot).forks); });
            field(sites.values, "origin_firing_time", "min", &State::firing_time);
            field(sites.values, "synthesis_onset_time", "min", &State::synthesis_time);
        }
        if (labels.enabled)
        {
            using State = BioFVM::fork_label;
            field(labels.values, "pulse_labeled", "forks", &State::labeled);
            field(labels.values, "pulse_first_stops", "forks", &State::first_stops);
            field(labels.values, "pulse_first_resumed", "forks", &State::first_resumed);
            field(labels.values, "pulse_repeat_stops", "forks", &State::repeat_stops);
            field(labels.values, "pulse_lost", "forks", &State::lost);
            field(labels.values, "pulse_closed", "forks", &State::closed);
            field(labels.values, "pulse_new_origins", "origins", &State::new_origins);
        }
        if (snapshot.fork_response.enabled)
        {
            using State = BioFVM::fork_response_state;
            field(snapshot.fork_response.values, "fork_engaged", "forks", &State::engaged);
            field(snapshot.fork_response.values, "fork_recruited", "forks", &State::recruited);
            field(snapshot.fork_response.values, "fork_bypasses", "forks", &State::bypasses);
            field(snapshot.fork_response.values, "fork_aborts", "forks", &State::aborts);
            field(snapshot.fork_response.values, "fork_bypass_bp", "bp", &State::bypass_bp);
            field(snapshot.fork_response.values, "fork_reprimed", "forks", &State::reprimed);
            field(snapshot.fork_response.values, "fork_gaps", "bp", &State::gaps);
            field(snapshot.fork_response.values, "fork_inherited", "bp", &State::inherited);
            field(snapshot.fork_response.values, "fork_filled", "bp", &State::filled);
            field(snapshot.fork_response.values, "fork_resynthesized", "bp", &State::resynthesized);
            field(snapshot.fork_response.values, "fork_resected", "bp", &State::resected);
            field(snapshot.fork_response.values, "fork_reversed", "forks", &State::reversed);
            field(snapshot.fork_response.values, "fork_protected_count", "forks", &State::protected_count);
            field(snapshot.fork_response.values, "fork_restored", "forks", &State::restored);
            field(snapshot.fork_response.values, "fork_degraded", "bp", &State::degraded);
            field(snapshot.fork_response.values, "fork_accessible", "bp", &State::accessible);
            field(snapshot.fork_response.values, "fork_nascent", "fmol", &State::nascent);
            field(snapshot.fork_response.values, "fork_nascent_analog", "fmol", &State::nascent_analog);
            field(snapshot.fork_response.values, "fork_released_analog", "fmol", &State::released_analog);
            field(snapshot.fork_response.values, "fork_ordinary_bp", "bp", &State::ordinary_bp);
            field(snapshot.fork_response.values, "fork_cleared", "forks", &State::cleared);
            field(snapshot.fork_response.values, "fork_cleaved", "forks", &State::cleaved);
            field(snapshot.fork_response.values, "fork_pending_extension", "forks", &State::pending);
            field(snapshot.fork_response.values, "fork_masked_total", "forks", &State::masked);
            field(snapshot.fork_response.values, "fork_terminal_repairs", "forks", &State::terminal_repairs);
            field(snapshot.fork_response.values, "fork_progress_remainder", "fmol", &State::progress_low);
            for (unsigned i = 0; i < BioFVM::fork_parameters::auxiliary_count; ++i)
            {
                scalar(visit, [&](auto) { return "fork_aux_index_" + std::to_string(i); }, "none",
                       [&](auto slot) { return index(profile(slot).forks.auxiliary[i]); });
                scalar(visit, [&](auto) { return "fork_aux_remainder_" + std::to_string(i); }, "fmol",
                       [&](auto slot) { return snapshot.fork_response.values[slot].residual[i]; });
            }
        }
        if (snapshot.fork_handoff.enabled)
        {
            using State = BioFVM::fork_handoff_state;
            field(snapshot.fork_handoff.values, "fork_handoff_waiting", "forks", &State::waiting);
            field(snapshot.fork_handoff.values, "fork_handoff_returned", "forks", &State::returned);
        }
        if (snapshot.dormant_origins.enabled)
        {
            scalar(visit, [](auto) { return "fired_dormant_origins"; }, "origins",
                   [&](auto slot) { return snapshot.dormant_origins.values[slot]; });
        }
        if (repair.enabled)
        {
            using State = BioFVM::fork_recovery_state;
            field(repair.values, "nucleotide_starved_forks", "forks", &State::shortage);
            field(repair.values, "analog_blocked_forks", "forks", &State::analog_blocked);
            scalar(visit, [](auto) { return "repair_free_remainder"; }, "fmol",
                   [&](auto slot) { return repair.values[slot].residual.nucleotide; });
            scalar(visit, [](auto) { return "repair_product_remainder"; }, "fmol",
                   [&](auto slot) { return repair.values[slot].residual.product; });
            scalar(visit, [](auto) { return "repair_natural_remainder"; }, "fmol",
                   [&](auto slot) { return repair.values[slot].residual.incorporated; });
            scalar(visit, [](auto) { return "repair_analog_remainder"; }, "fmol",
                   [&](auto slot) { return repair.values[slot].residual.analog; });
            scalar(visit, [](auto) { return "repair_free_index"; }, "none", [&](auto slot) {
                const auto& p = profile(slot).forks.recovery;
                return index(p.free_column, p.membrane_free ? snapshot.pools.names.size() : 0);
            });
            scalar(visit, [](auto) { return "repair_product_index"; }, "none",
                   [&](auto slot) { return index(profile(slot).forks.recovery.product_column); });
        }
    }
};
}
