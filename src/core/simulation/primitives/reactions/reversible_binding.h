#pragma once

#include "gpu/host_device.h"

#include <cmath>

namespace BioFVM::primitives
{
// Exact change in bound fmol for A + B <-> C with no other reactions.
// Divide the bimolecular rate by the local fmol per mM before calling.
// The coincident-root limit avoids a singularity at equal initial pools.
PC_HOST_DEVICE inline double binding_extent(double a, double b, double c, double on, double off, double dt)
{
    const double driving = on * a * b - off * c;
    if (driving == 0) return 0;
    const double slope = on * (a + b) + off;
    const double split = on * (a - b);
    const double gap = sqrt(split * split + off * (off + 2 * on * (a + b + 2 * c)));
    const double integrated = gap > 0 ? -expm1(-gap * dt) / gap : dt;
    const double extent = 2 * driving * integrated / (2 + (slope - gap) * integrated);
    return fmax(-c, fmin(fmin(a, b), extent));
}
}
