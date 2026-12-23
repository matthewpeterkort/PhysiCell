#pragma once

#include "simulation/cell/fate/cycle/response.h"
#include "simulation/cell/mechanics/plate/attachment.h"

#include <limits>

namespace BioFVM
{
// At the floor, U <-> A -> X with X the first extrusion. Hold the last
// measured pressure fixed over the contact interval. Work in scaled time
// to avoid squaring large rates in the two transient eigenvalues.
struct floor_competition
{
    struct probabilities
    {
        double unbound, extruded;
    };

    double scale, slow, separation, release, unbound_change;

    PC_HOST_DEVICE static floor_competition rates(double on, double off, double trigger, bool attached)
    {
        const auto scale = ::fmax(trigger, ::fmax(on, off));
        on /= scale;
        off /= scale;
        trigger /= scale;
        const auto delta = on - off - trigger;
        const auto separation = ::sqrt(delta * delta + 4 * on * off);
        const auto fast = 0.5 * (on + off + trigger + separation);
        const auto slow = on * trigger / fast;
        return {scale, slow, separation, attached ? trigger : 0, attached ? off : slow - on};
    }

    PC_HOST_DEVICE probabilities at(double minutes, bool attached) const
    {
        const double t = minutes * scale;
        const double decay = ::exp(-slow * t);
        const double weight = separation ? -::expm1(-separation * t) / separation : t;
        return {decay * ((attached ? 0 : 1) + unbound_change * weight),
                -::expm1(-slow * t) + decay * (release - slow) * weight};
    }

    PC_HOST_DEVICE real onset(double quantile, real dt, bool attached) const
    {
        // Only cells starting a stroke need an event time. The bracket
        // shrinks below one ulp of a diffusion step.
        real lo = 0, hi = dt;
        for (int i = 0; i < std::numeric_limits<real>::digits; ++i)
        {
            const auto mid = lo + real(0.5) * (hi - lo);
            if (at(mid, attached).extruded > quantile) hi = mid;
            else lo = mid;
        }
        return hi;
    }
};

struct live_extrusion
{
    real remaining_um{};

    PC_HOST_DEVICE void change_type(const extrusion_parameters& p)
    {
        if (!p.initiation_per_min) remaining_um = 0;
    }

    // Return the time from step start to release, or -1 for no new event.
    // At most one stroke can start in one diffusion step. Once it ends
    // the unused time is available for settling and ordinary reattachment.
    PC_HOST_DEVICE real advance(plate_attachment& state, const plate_parameters& p, real pressure, real dt,
                                unsigned int seed, std::uint64_t epoch, gpu_cell_id id)
    {
        const auto& program = p.extrusion;
        real onset = -1;
        if (!program.initiation_per_min)
        {
            state.advance(p, dt, seed, epoch, id);
            return onset;
        }
        if (!(remaining_um > 0))
        {
            const auto rate = program.initiation_per_min *
                response_curve{program.pressure_half, program.hill}.activation(pressure);
            if (!(rate > 0))
            {
                state.advance(p, dt, seed, epoch, id);
                return onset;
            }
            const auto contact = state.time_on_floor(p, dt);
            if (!(contact > 0)) return onset;
            const auto process = floor_competition::rates(p.attachment_per_min, p.detachment_per_min,
                                                          rate, state.attached);
            const auto end = process.at(contact, state.attached);
            const auto draw = cell_random(seed, epoch, id, 0x45585452, 0);
            if (draw >= end.extruded)
            {
                state.attached = draw >= end.extruded + end.unbound;
                return onset;
            }
            onset = (dt - contact) + process.onset(draw, contact, state.attached);
            dt -= onset;
            remaining_um = program.stroke_um;
            state.attached = false;
        }
        const auto interval = remaining_um / program.speed_um_per_min;
        if (dt < interval)
        {
            const auto lift = dt * program.speed_um_per_min;
            state.gap_um += lift;
            remaining_um -= lift;
        }
        else
        {
            state.gap_um += remaining_um;
            remaining_um = 0;
            if (dt > interval) state.advance(p, dt - interval, seed, epoch, id);
        }
        return onset;
    }
};
}
