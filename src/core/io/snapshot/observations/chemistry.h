#pragma once

#include "io/snapshot/observations/scalars.h"

namespace PhysiCell
{
struct chemical_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& pools = schema.snapshot.pools;
        for (std::size_t i = 0; i < pools.names.size(); ++i)
            scalar(visit, [&](const auto&) { return "chemical_pool_" + pools.names[i]; }, "fmol",
                   [&](std::size_t slot) { return pools.values[slot * pools.names.size() + i]; });

        const auto& fluxes = schema.snapshot.fluxes;
        const auto observe = [&](std::size_t index, bool rate, auto name) {
            scalar(visit, name, rate ? "fmol/min" : "fmol", [&](std::size_t slot) {
                const auto& flux = fluxes.values[slot * fluxes.names.size() + index];
                return rate ? flux.rate : flux.extent;
            });
        };
        if (schema.flux.selected)
        {
            for (const auto& column : schema.flux.columns)
                observe(column.index, column.rate, [&](const auto&) -> const auto& { return column.label; });
        }
        else
            for (std::size_t i = 0; i < fluxes.names.size(); ++i)
                for (bool rate : {true, false})
                    observe(i, rate, [&](const auto&) {
                        return (rate ? "chemical_rate_" : "chemical_extent_") + fluxes.names[i];
                    });

        const auto& lesions = schema.snapshot.lesions;
        for (std::size_t i = 0; i < lesions.names.size(); ++i)
            scalar(visit, [&](const auto&) -> const auto& { return lesions.names[i]; },
                   lesions.names[i].starts_with("repair_carrier_") ? "fmol" : "lesions",
                   [&](std::size_t slot) { return lesions.values[slot * lesions.names.size() + i].count; });
    }
};

struct production_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& variation = schema.snapshot.production_variation;
        const auto& pools = schema.snapshot.pools;
        for (std::size_t i = 0; i < variation.targets.size(); ++i)
        {
            const auto& target = variation.targets[i];
            const bool transcript = target.transcript_column != BioFVM::no_chemical_index;
            const auto observe = [&](const char* prefix, const char* suffix, const char* units, auto read) {
                scalar(visit, [&](const auto&) { return prefix + target.name + suffix; }, units,
                       [&](std::size_t slot) { return read(variation.values[slot * variation.targets.size() + i], slot); });
            };
            observe(transcript ? "transcription_active_time_" : "translation_active_time_", "_min", "min",
                    [](const auto& s, auto) { return s.initialized ? BioFVM::real(s.activity.total_active_min) : 0; });
            observe(transcript ? "transcription_requested_" : "translation_requested_", "_fmol", "fmol",
                    [](const auto& s, auto) { return s.initialized ? BioFVM::real(s.requested_fmol) : 0; });
            if (transcript)
            {
                observe("promoter_on_", "", "none", [](const auto& s, auto) { return s.initialized && s.activity.active; });
                observe("transcript_molecules_", "", "molecules", [&](const auto& s, auto slot) {
                    return s.initialized ? std::round(pools.values[slot * pools.names.size() + target.transcript_column] *
                                                      BioFVM::molecules_per_fmol) : 0;
                });
            }
            else
                observe("expression_capacity_", "", "none", [](const auto& s, auto) {
                    return s.initialized ? s.capacity.multiplier : BioFVM::real(1);
                });
        }
    }
};

struct genome_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& snapshot = schema.snapshot;
        if (snapshot.replication.enabled)
        {
            const auto observe = [&](const char* name, const char* units, auto member) {
                scalar(visit, [=](const auto&) { return name; }, units,
                       [&](std::size_t slot) { return snapshot.replication[slot].*member; });
            };
            using State = BioFVM::replication_state;
            observe("replication_progress", "fmol", &State::progress);
            observe("dna_nucleotide", "fmol", &State::incorporated);
            observe("dna_analog", "fmol", &State::analog_incorporated);
            observe("replication_stress", "none", &State::stress);
            observe("replication_arrested", "none", &State::arrested);
        }
        if (snapshot.mitosis.enabled)
        {
            const auto observe = [&](const char* name, const char* units, auto read) {
                scalar(visit, [=](const auto&) { return name; }, units, [&](std::size_t slot) {
                    return read(snapshot.mitosis.values[slot], snapshot.replication_forks.profiles[snapshot.cell(slot).type]);
                });
            };
            observe("chromosome_units", "groups", [](const auto& m, const auto&) { return m.units; });
            observe("unattached_units", "groups", [](const auto& m, const auto&) { return m.unattached; });
            observe("merotelic_units", "groups", [](const auto& m, const auto&) { return m.merotelic; });
            observe("missegregated_units", "groups", [](const auto& m, const auto&) { return m.errors; });
            observe("chromosome_imbalance", "groups", [](const auto& m, const auto& p) { return m.imbalance(p.mitosis); });
            observe("mitotic_outcome", "none", [](const auto& m, const auto&) { return static_cast<unsigned>(m.outcome); });
            observe("replication_target", "fmol", [](const auto& m, const auto& p) {
                return m.target(p.mitosis, p.replication.target);
            });
        }
        if (snapshot.dna_damage.enabled)
            scalar(visit, [](auto) { return "dna_lesions"; }, "lesions",
                   [&](auto slot) { return snapshot.dna_damage.values[slot].lesions; });
        if (snapshot.checkpoints.enabled)
            scalar(visit, [](auto) { return "quiescent"; }, "none",
                   [&](auto slot) { return snapshot.checkpoints.values[slot].quiescent; });
    }
};

struct lifetime_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& apoptosis = schema.snapshot.apoptosis;
        if (apoptosis.enabled)
        {
            scalar(visit, [](auto) { return "cleaved_target_fraction"; }, "none",
                   [&](auto slot) { return apoptosis.values[slot].cleaved_fraction(); });
            scalar(visit, [](auto) { return "apoptosis_commitment_time"; }, "min",
                   [&](auto slot) { return apoptosis.values[slot].commitment_time; });
            scalar(visit, [](auto) { return "apoptosis_pending"; }, "none",
                   [&](auto slot) { return apoptosis.values[slot].pending(); });
        }
        const auto& contacts = schema.snapshot.membrane_contacts;
        if (contacts.enabled)
            scalar(visit, [](auto) { return "membrane_contacts"; }, "cells",
                   [&](auto slot) { return contacts.values[slot]; });
    }
};
}
