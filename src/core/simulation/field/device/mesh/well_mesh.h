#pragma once

#include "simulation/field/host/floor_grid.h"
#include "gpu/device_buffer.h"
#include "simulation/field/device.h"
#include "simulation/field/records/mesh/wet_column.h"
#include "simulation/coordinates.h"

namespace BioFVM
{
struct well_boundary
{
    well_section section{};
    const unsigned int* sites{};
    const floor_grid* grid{};

    PC_HOST_DEVICE int wet_column(double x, double y) const
    {
        const auto index = grid->column(x, y);
        return index >= 0 && section.columns[index].capacity > 0 ? index : -1;
    }

    // Reject a displacement if any part enters a dry bin, even when a
    // single long step could land on a wet bin beyond a hole in the mask.
    PC_HOST_DEVICE bool permits_move(const position_frame& frame, const coordinate (&from)[3],
                                     const coordinate (&to)[3]) const
    {
        const auto x = frame.world(to[0], 0), y = frame.world(to[1], 1);
        if (wet_column(x, y) < 0) return false;
        const double a = (frame.world(from[0], 0) - grid->xmin) / grid->dx;
        const double b = (frame.world(from[1], 1) - grid->ymin) / grid->dy;
        const double u = (x - grid->xmin) / grid->dx, v = (y - grid->ymin) / grid->dy;
        if (!(a >= 0 && b >= 0 && a <= grid->nx && b <= grid->ny)) return false;
        int i = static_cast<int>(a), j = static_cast<int>(b);
        if (i == static_cast<int>(grid->nx)) --i;
        if (j == static_cast<int>(grid->ny)) --j;
        const int end_x = static_cast<int>(u), end_y = static_cast<int>(v);
        const int sx = u < a ? -1 : 1, sy = v < b ? -1 : 1;
        while (i != end_x || j != end_y)
        {
            const double tx = i == end_x ? 2.0 : (i + (sx > 0) - a) / (u - a);
            const double ty = j == end_y ? 2.0 : (j + (sy > 0) - b) / (v - b);
            if (tx <= ty) i += sx;
            if (ty <= tx) j += sy;
            if (!section.columns[j * grid->nx + i].capacity) return false;
        }
        return true;
    }
};

class well_mesh
{
    struct transport_coefficient
    {
        unsigned int index;
        double displacement, decay;
    };
    std::vector<transport_coefficient> mobile;
    device_buffer<wet_column> sizes;
    device_buffer<unsigned int> wet;
    device_buffer<floor_grid> grid;
    device_buffer<double> incoming;
    double dx{}, dy{}, area_per_site{};
    well_boundary floor{};

public:
    void initialize(const gpu_solver_params& params);
    const well_boundary& boundary() const { return floor; }
    well_section section() const { return floor.section; }
    bool active() const { return floor.grid != nullptr; }
    void diffuse(gpu_field& field) const;
};
}
