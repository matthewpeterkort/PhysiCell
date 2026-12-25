#pragma once

#include <cmath>

#include "simulation/cell/expression/parameters.h"

namespace BioFVM
{
// Intensive occupancy of one locus class. An optional maintenance loss
// acts only on previously unvisited template, never on repair synthesis.
struct chromatin_state
{
    real reversible{}, persistent{}, covered{};
    PC_HOST_DEVICE real accessible() const { return fmax(real(0), 1 - reversible - persistent); }

    PC_HOST_DEVICE real expression(const chromatin_parameters& p) const
    {
        return accessible() * p.accessible_output + reversible * p.reversible_output + persistent * p.persistent_output;
    }

    PC_HOST_DEVICE void advance(const chromatin_parameters& p, real writer, real eraser,
                                real dt, real coverage)
    {
        const real write = accessible() * -expm1(-writer * p.write * dt);
        const real lock = writer * p.lock;
        const real total = p.reopen + lock;
        const real leaving = reversible * -expm1(-total * dt);
        const real erase = persistent * -expm1(-eraser * p.erase * dt);
        reversible = fmax(real(0), reversible - leaving + write);
        persistent = fmin(1 - reversible, fmax(real(0), persistent - erase + (total > 0 ? leaving * lock / total : 0)));
        if (coverage > covered)
        {
            const real dilution = 1 - p.maintenance;
            const real ratio = (1 - dilution * coverage) / (1 - dilution * covered);
            reversible *= ratio;
            persistent *= ratio;
            covered = coverage;
        }
    }
};
}
