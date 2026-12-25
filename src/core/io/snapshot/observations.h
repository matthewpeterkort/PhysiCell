#pragma once

#include "simulation/population/snapshot.h"

namespace PhysiCell
{
// A label pass invokes only name factories. The row pass invokes only
// accessors, including for projected rows and imported type defaults.
struct Snapshot_Observations
{
    const BioFVM::resident_snapshot& snapshot;

    template<class Visit> void metabolic_fluxes(Visit visit) const
    {
        const auto width = snapshot.metabolic_columns.size();
        for (std::size_t i = 0; i < width; ++i)
        {
            const auto& column = snapshot.metabolic_columns[i];
            visit([&](const auto& fields) { return column.name(fields[column.substrate]); }, "fmol/min",
                  [&](std::size_t slot) {
                      return snapshot.metabolic_rates.empty() ? 0 : snapshot.metabolic_rates[slot * width + i];
                  });
        }
    }

    template<class Visit> void chromatin(Visit visit) const
    {
        const auto width = snapshot.locus_names.size();
        for (std::size_t i = 0; i < width; ++i)
        {
            const auto observe = [&](const char* prefix, auto read) {
                visit([&](const auto&) { return prefix + snapshot.locus_names[i]; }, "none",
                      [&](std::size_t slot) { return read(snapshot.chromatin[slot * width + i]); });
            };
            observe("chromatin_accessible_", [](const auto& state) { return state.accessible(); });
            observe("chromatin_reversible_", [](const auto& state) { return state.reversible; });
            observe("chromatin_persistent_", [](const auto& state) { return state.persistent; });
        }
    }

    template<class Visit> void hypoxia(Visit visit) const
    {
        if (snapshot.tracks_hypoxia)
            visit([](const auto&) { return "hypoxia_memory"; }, "none",
                  [&](std::size_t slot) { return snapshot.hypoxia_memory[slot]; });
    }
};
}
