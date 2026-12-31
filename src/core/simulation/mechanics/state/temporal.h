#pragma once

#include "simulation/population/metabolic_snapshot.h"

#include "simulation/contracts/slot_column.h"
#include "simulation/mechanics/motion/temporal.h"
#include "simulation/primitives/stochastic/draw.h"

#include <cstdint>

namespace BioFVM
{
class resident_temporal_adaptation final : public slot_column<real>
{
  public:
    using snapshot_type = metabolic_readout;

    PC_HOST_DEVICE constexpr real value(cell_slot slot) const noexcept { return enabled() ? at(slot) : real(0); }
    PC_HOST_DEVICE void assign(cell_slot slot, real adaptation) const
    {
        if (enabled()) write(slot) = adaptation;
    }
    PC_HOST_DEVICE void seed(cell_slot slot, const gpu_motility_input& motility) const
    {
        if (enabled()) write(slot) = motility.initial_adaptation;
    }
    PC_HOST_DEVICE void change_type(cell_slot slot, const gpu_motility_input& motility) const
    {
        seed(slot, motility);
    }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    template<class Download> void capture(snapshot_type& output, std::size_t rows, Download download) const
    {
        output.capture(data(), rows, download);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (enabled()) stream.column(data(), rows);
    }
};

// Fraction at the start of the current run (last redraw), used by
// the run-start memory rate sensor. Seeded as -1 (unset):
// compute_motility equilibrates it to the local fraction on the
// first evaluation, so the initial condition does not depend on a
// global fraction proxy when the field is not yet at its steady
// state. Updated on redraw only thereafter.
class resident_temporal_memory final : public slot_column<real>
{
  public:
    using snapshot_type = metabolic_readout;

    PC_HOST_DEVICE constexpr real value(cell_slot slot) const noexcept { return enabled() ? at(slot) : real(0); }
    PC_HOST_DEVICE void assign(cell_slot slot, real memory) const
    {
        if (enabled()) write(slot) = memory;
    }
    PC_HOST_DEVICE void seed(cell_slot slot, const gpu_motility_input&) const
    {
        if (enabled()) write(slot) = real(-1); // unset: equilibrate on first evaluation
    }
    PC_HOST_DEVICE void change_type(cell_slot slot, const gpu_motility_input& motility) const
    {
        seed(slot, motility);
    }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    template<class Download> void capture(snapshot_type& output, std::size_t rows, Download download) const
    {
        output.capture(data(), rows, download);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (enabled()) stream.column(data(), rows);
    }
};

// Persistence of the run currently in progress, drawn from the
// mean-preserving lognormal when persistence_time_spread > 0 and
// refreshed only when a new heading is assigned. 0 means unset:
// compute_motility falls back to the type base persistence.
class resident_temporal_persistence final : public slot_column<real>
{
  public:
    using snapshot_type = metabolic_readout;

    PC_HOST_DEVICE constexpr real value(cell_slot slot) const noexcept { return enabled() ? at(slot) : real(0); }
    PC_HOST_DEVICE void assign(cell_slot slot, real persistence) const
    {
        if (enabled()) write(slot) = persistence;
    }
    // Per-cell heterogeneity draws the persistence once here (step 0
    // of the cell's random stream, purpose 1, draws 6/7, matching the
    // per-run redraw indices); per-run mode seeds unset (0) and
    // falls back to the base persistence until the first redraw.
    PC_HOST_DEVICE void seed(cell_slot slot, const gpu_motility_input& motility, unsigned int runtime_seed,
                             gpu_cell_id cell_id) const
    {
        if (!enabled())
            return;
        if (motility.persistence_per_cell && motility.persistence_time_spread > real(0))
        {
            constexpr unsigned int motility_purpose = 1;
            write(slot) = temporal_chemotaxis_persistence_draw(
                primitives::cell_random(runtime_seed, std::uint64_t(0), cell_id, motility_purpose, 6),
                primitives::cell_random(runtime_seed, std::uint64_t(0), cell_id, motility_purpose, 7),
                motility.draw.persistence_time, motility.persistence_time_spread);
        }
        else
            write(slot) = real(0);
    }
    PC_HOST_DEVICE void change_type(cell_slot slot, const gpu_motility_input& motility, unsigned int runtime_seed,
                                   gpu_cell_id cell_id) const
    {
        seed(slot, motility, runtime_seed, cell_id);
    }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    template<class Download> void capture(snapshot_type& output, std::size_t rows, Download download) const
    {
        output.capture(data(), rows, download);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (enabled()) stream.column(data(), rows);
    }
};

// Remaining twiddle time for a temporal-chemotaxis cell; 0 means not
// twiddling. While positive, the cell's velocity is zero and no new
// tumble is sampled; the heading is redrawn when it expires.
class resident_temporal_twiddle final : public slot_column<real>
{
  public:
    using snapshot_type = metabolic_readout;
    PC_HOST_DEVICE constexpr real value(cell_slot slot) const noexcept { return enabled() ? at(slot) : real(0); }
    PC_HOST_DEVICE void assign(cell_slot slot, real remaining) const
    {
        if (enabled()) write(slot) = remaining;
    }
    PC_HOST_DEVICE void seed(cell_slot slot, const gpu_motility_input&) const
    {
        if (enabled()) write(slot) = real(0);
    }
    PC_HOST_DEVICE void change_type(cell_slot slot, const gpu_motility_input&) const
    {
        seed(slot, gpu_motility_input{});
    }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    template<class Download> void capture(metabolic_readout& output, std::size_t rows, Download download) const
    {
        output.capture(data(), rows, download);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (enabled()) stream.column(data(), rows);
    }
};
}
