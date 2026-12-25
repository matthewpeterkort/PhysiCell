#pragma once

#include "gpu/host_device.h"

namespace BioFVM
{
// Wall tests and liquid exchange must use the same column even if a motion
// bin width rounded to the working precision differs by a few position ticks.
struct floor_grid
{
    double xmin{}, ymin{}, dx{}, dy{}, center_x{}, center_y{}, radius{};
    unsigned int nx{}, ny{}, wet_columns{};

    PC_HOST_DEVICE bool in_disk(double x, double y) const
    {
        const double u = x - center_x, v = y - center_y;
        return !radius || u*u + v*v <= radius*radius;
    }

    PC_HOST_DEVICE int column(double x, double y) const
    {
        const double a = (x - xmin) / dx, b = (y - ymin) / dy;
        if (!(a >= 0 && b >= 0 && a < nx && b < ny) || !in_disk(x, y)) return -1;
        return static_cast<int>(static_cast<unsigned int>(b) * nx + static_cast<unsigned int>(a));
    }
};
}
