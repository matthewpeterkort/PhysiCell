#pragma once

#include "simulation/mechanics/plate/parameters.h"
#include "simulation/mechanics/motion/directions.h"
#include "simulation/primitives/stochastic/two_state.h"

namespace BioFVM
{
// Vertical clearance from the support is independent of the cell's biomass.
// Only time after arrival at the surface is available to bind.
struct plate_attachment
{
    real gap_um{};
    bool attached{};

    PC_HOST_DEVICE static plate_attachment seed(const plate_parameters& p)
    {
        return {p.initial_gap_um, p.initially_attached};
    }

    PC_HOST_DEVICE void measure(real gap, real attachment)
    {
        if (gap >= 0) gap_um = gap;
        if (attachment >= 0) attached = attachment != 0;
    }

    PC_HOST_DEVICE void divide(plate_attachment& daughter, const plate_parameters& p)
    {
        if (p.release_at_division) attached = false;
        daughter = *this;
    }

    PC_HOST_DEVICE void on_death(const plate_parameters& p)
    {
        if (p.release_at_death) attached = false;
    }

    PC_HOST_DEVICE void confine(real depth, real half_height)
    {
        gap_um = fmax(real(0), fmin(gap_um, depth - 2 * half_height));
    }

    // Overdamped motion on the mechanical clock. No velocity extrapolation
    // across a change of attachment or contact with a boundary.
    PC_HOST_DEVICE void move(const plate_parameters& p, real velocity, real dt, real depth, real half_height)
    {
        if (!attached) gap_um += dt * p.vertical_mobility * velocity;
        confine(depth, half_height);
    }

    PC_HOST_DEVICE real time_on_floor(const plate_parameters& p, real dt)
    {
        if (gap_um > 0)
        {
            if (p.settling_um_per_min <= 0) return 0;
            const auto arrival = gap_um / p.settling_um_per_min;
            gap_um = fmax(real(0), gap_um - p.settling_um_per_min * dt);
            if (arrival >= dt) return 0;
            gap_um = 0;
            dt -= arrival;
        }
        return dt;
    }

    // Exact two-state transition over the remaining contact interval.
    PC_HOST_DEVICE real transition(const plate_parameters& p, real dt)
    {
        dt = time_on_floor(p, dt);
        return attached ? primitives::switch_probability(p.detachment_per_min, p.attachment_per_min, dt)
                        : primitives::switch_probability(p.attachment_per_min, p.detachment_per_min, dt);
    }

    PC_HOST_DEVICE void advance(const plate_parameters& p, real dt, unsigned int seed,
                                std::uint64_t epoch, gpu_cell_id id)
    {
        if (event_occurs(transition(p, dt), seed, epoch, id, 0x504c4154, 0))
            attached = !attached;
    }

    PC_HOST_DEVICE bool discarded(const plate_wash& wash, unsigned int seed, std::uint64_t epoch, gpu_cell_id id) const
    {
        const auto probability = attached ? wash.remove_attached : gap_um > 0 ? wash.remove_suspended : wash.remove_unbound;
        return event_occurs(probability, seed, epoch, id, 0x57415348, 0);
    }
};
}
