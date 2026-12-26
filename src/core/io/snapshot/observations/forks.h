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
        const auto index = [](unsigned column, std::size_t offset = 0) {
            return column == BioFVM::no_chemical_index ? -1.0 : double(column + offset);
        };
        if (sites.enabled)
        {
            using State = BioFVM::replication_forks;
            const auto field = member_scalars(visit, sites.values);
            field("mcm_phosphorylated_fraction", "none", &State::phosphorylated);
            field("fired_origins", "origins", &State::fired);
            field("active_forks", "forks", &State::active);
            field("stalled_forks", "forks", &State::stalled);
            field("restarted_forks", "forks", &State::restarted);
            field("collapsed_forks", "forks", &State::collapsed);
            field("completed_forks", "forks", &State::completed);
            scalar(visit, [](auto) { return "remaining_template_bp"; }, "bp", [&](auto slot) {
                const auto& p = profile(slot);
                const auto target = snapshot.mitosis.enabled
                    ? snapshot.mitosis.values[slot].target(p.mitosis, p.replication.target) : p.replication.target;
                return p.forks.enabled() ? (target - snapshot.replication[slot].progress) / p.forks.fmol_per_bp : 0;
            });
            field("unresolved_bp", "bp", &State::unresolved_bp);
            field("inherited_bp", "bp", &State::inherited_bp);
            field("gap_filled_bp", "bp", &State::repaired_bp);
            scalar(visit, [](auto) { return "inherited_loci"; }, "loci",
                   [&](auto slot) { return sites.values[slot].inherited_loci(profile(slot).forks); });
            field("origin_firing_time", "min", &State::firing_time);
            field("synthesis_onset_time", "min", &State::synthesis_time);
        }
        if (labels.enabled)
        {
            using State = BioFVM::fork_label;
            const auto field = member_scalars(visit, labels.values);
            field("pulse_labeled", "forks", &State::labeled);
            field("pulse_first_stops", "forks", &State::first_stops);
            field("pulse_first_resumed", "forks", &State::first_resumed);
            field("pulse_repeat_stops", "forks", &State::repeat_stops);
            field("pulse_lost", "forks", &State::lost);
            field("pulse_closed", "forks", &State::closed);
            field("pulse_new_origins", "origins", &State::new_origins);
        }
        if (snapshot.fork_response.enabled)
        {
            using State = BioFVM::fork_response_state;
            const auto field = member_scalars(visit, snapshot.fork_response.values);
            field("fork_engaged", "forks", &State::engaged);
            field("fork_recruited", "forks", &State::recruited);
            field("fork_bypasses", "forks", &State::bypasses);
            field("fork_aborts", "forks", &State::aborts);
            field("fork_bypass_bp", "bp", &State::bypass_bp);
            field("fork_reprimed", "forks", &State::reprimed);
            field("fork_gaps", "bp", &State::gaps);
            field("fork_inherited", "bp", &State::inherited);
            field("fork_filled", "bp", &State::filled);
            field("fork_resynthesized", "bp", &State::resynthesized);
            field("fork_resected", "bp", &State::resected);
            field("fork_reversed", "forks", &State::reversed);
            field("fork_protected_count", "forks", &State::protected_count);
            field("fork_restored", "forks", &State::restored);
            field("fork_degraded", "bp", &State::degraded);
            field("fork_accessible", "bp", &State::accessible);
            field("fork_nascent", "fmol", &State::nascent);
            field("fork_nascent_analog", "fmol", &State::nascent_analog);
            field("fork_released_analog", "fmol", &State::released_analog);
            field("fork_ordinary_bp", "bp", &State::ordinary_bp);
            field("fork_cleared", "forks", &State::cleared);
            field("fork_cleaved", "forks", &State::cleaved);
            field("fork_pending_extension", "forks", &State::pending);
            field("fork_masked_total", "forks", &State::masked);
            field("fork_terminal_repairs", "forks", &State::terminal_repairs);
            field("fork_progress_remainder", "fmol", &State::progress_low);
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
            const auto field = member_scalars(visit, snapshot.fork_handoff.values);
            field("fork_handoff_waiting", "forks", &State::waiting);
            field("fork_handoff_returned", "forks", &State::returned);
        }
        if (snapshot.dormant_origins.enabled)
        {
            scalar(visit, [](auto) { return "fired_dormant_origins"; }, "origins",
                   [&](auto slot) { return snapshot.dormant_origins.values[slot]; });
        }
        if (repair.enabled)
        {
            using State = BioFVM::fork_recovery_state;
            const auto field = member_scalars(visit, repair.values);
            field("nucleotide_starved_forks", "forks", &State::shortage);
            field("analog_blocked_forks", "forks", &State::analog_blocked);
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
