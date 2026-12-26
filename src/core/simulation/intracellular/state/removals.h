#pragma once

#include <span>

#include "simulation/intracellular/state/membrane.h"
#include "simulation/intracellular/state/lesions.h"
#include "simulation/intracellular/state/replication.h"
#include "simulation/intracellular/state/fluxes.h"
#include "simulation/intracellular/state/fork_recovery.h"

#include "simulation/intracellular/snapshots.h"

namespace BioFVM
{
// Population totals persist across compaction. A wash supplies a separate
// destination for each selected cell and never mutates these totals.
struct removal_destination
{
    double* totals{};
    bool distributed{};
};

struct removal_layout
{
    unsigned pools{}, membrane{}, fluxes{};
    bool replicates{}, distributed{};

    PC_HOST_DEVICE unsigned width() const { return pools + membrane + (replicates ? 2 : 0) + fluxes; }
    PC_HOST_DEVICE bool enabled() const { return width() != 0; }
};

class resident_removal_ledger
{
    template<template<class> class> friend struct removal_ledger_binding;
    double* totals{};
    unsigned width{};
    bool distributed{};

  public:
    using snapshot_type = resident_removal_ledger_snapshot;

    PC_HOST_DEVICE bool enabled() const { return width != 0; }
    PC_HOST_DEVICE unsigned columns() const { return width; }
    PC_HOST_DEVICE removal_destination cumulative() const { return {totals, distributed}; }

    template<class Credit>
    PC_HOST_DEVICE void inventory(cell_slot slot, unsigned type, const resident_intracellular_pools& membrane,
                                   const resident_pools& pools, const resident_fluxes& fluxes,
                                   const resident_lesions& lesions, const resident_replication& replication,
                                   const chemical_profile* profiles, const resident_fork_response& response,
                                   const resident_fork_recovery& recovery,
                                   Credit credit_removal) const
    {
        if (!enabled()) return;
        const auto width = pools.columns();
        const auto membrane_width = membrane.columns();
        for (unsigned int i = 0; i < width; ++i)
            if (const auto amount = pools.internal(slot, i); amount > 0)
                credit_removal(i, amount);
        for (unsigned int i = 0; i < membrane_width; ++i)
            if (const auto amount = membrane.row(slot)[i]; amount > 0) credit_removal(width + i, amount);
        if (lesions.enabled())
            lesions.ledger(slot, profiles[type]).carriers([&](unsigned pool, unsigned low) {
                if (const auto extra = lesions.row(slot)[low].count; extra > 0)
                    credit_removal(pool, real(extra));
            });
        auto offset = width + membrane_width;
        if (replication.enabled())
        {
            const auto& state = replication.at(slot);
            response.inventory(slot, profiles[type].forks, credit_removal);
            recovery.inventory(slot, profiles[type].forks, width, offset, credit_removal);
            if (state.incorporated > 0)
                credit_removal(offset, state.incorporated);
            if (state.analog_incorporated > 0)
                credit_removal(offset + 1, state.analog_incorporated);
            offset += 2;
        }
        for (unsigned int i = 0; i < fluxes.columns(); ++i)
            if (const auto extent = fluxes.flux(slot, i).extent; extent > 0)
                credit_removal(offset + i, extent);
    }

    template<class Archive, class Stream, class Upload>
    static void transfer(Archive& archive, Stream& stream, double* totals, unsigned width, Upload upload)
    {
        if constexpr (sizeof(real) == sizeof(float))
        {
            // Old FP32 checkpoints start with an aligned column length. The
            // odd tag distinguishes new double totals without changing FP64.
            constexpr std::uint32_t tag = 0x524d5601;
            if (archive.loading() && !archive.next_is(tag))
            {
                archive.template expect<std::uint64_t>(sizeof(float) * width, "legacy removal totals");
                std::vector<float> previous(width);
                archive.transfer(std::as_writable_bytes(std::span(previous)));
                const std::vector<double> converted(previous.begin(), previous.end());
                upload(totals, converted.data(), width * sizeof(double));
                return;
            }
            archive.expect(tag, "removal totals format");
        }
        stream.column(totals, width);
    }

    template<class Stream> void checkpoint(Stream& stream) const
    {
        if (enabled()) stream.removals(totals, width);
    }

    template<class Download> void capture(snapshot_type& snapshot, Download download) const
    {
        snapshot.values.resize(width);
        if (width) download(snapshot.values.data(), totals, width * sizeof(double));
    }
};
}
