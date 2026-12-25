#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"
#include <cmath>

namespace BioFVM
{
// Passive tracer of the moving fronts present at a single pulse. The two
// weights separate original fronts before and after their first restart.
struct fork_label
{
    struct population
    {
        real first{}, repeat{};
        PC_HOST_DEVICE population take(real fraction)
        {
            fraction = fmin(real(1), fmax(real(0), fraction));
            const population moved{first * fraction, repeat * fraction};
            first -= moved.first;
            repeat -= moved.repeat;
            return moved;
        }
        PC_HOST_DEVICE void add(population part)
        {
            first += part.first;
            repeat += part.repeat;
        }
    };

    population moving{}, basal{}, shortage{}, analog{};
    real labeled{}, first_stops{}, first_resumed{}, repeat_stops{}, lost{}, closed{}, new_origins{};

    PC_HOST_DEVICE void pulse(real count)
    {
        labeled = moving.first = count;
    }

    PC_HOST_DEVICE void retire(real count, real total)
    {
        if (total > 0)
        {
            auto moved = moving.take(count / total);
            closed += moved.first + moved.repeat;
        }
    }

    PC_HOST_DEVICE void exit(population& group, real total, real resumed, real failed)
    {
        if (!(total > 0)) return;
        auto part = group.take(resumed / total);
        first_resumed += part.first;
        moving.repeat += part.first + part.repeat;
        if (failed > 0 && total > resumed)
        {
            const auto loss = group.take(failed / (total - resumed));
            lost += loss.first + loss.repeat;
        }
    }

    PC_HOST_DEVICE void stop(population& group, population& opening, real total, real amount)
    {
        if (!(total > 0 && amount > 0)) return;
        const auto part = opening.take(amount / total);
        first_stops += part.first;
        repeat_stops += part.repeat;
        group.add(part);
    }

    PC_HOST_DEVICE void finish()
    {
        closed = labeled - lost;
        moving = basal = shortage = analog = {};
    }
};
}
