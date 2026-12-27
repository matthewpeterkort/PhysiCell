#pragma once

#include "gpu/host_device.h"
#include "simulation/mechanics/voronoi/geometry.h"

#include <cmath>

namespace BioFVM::voronoi
{
PC_HOST_DEVICE inline void rotate(real (&active)[3], auto turn)
{
    const auto c = cos(turn), s = sin(turn);
    const auto old_x = active[0];
    active[0] = c * old_x - s * active[1];
    active[1] = s * old_x + c * active[1];
}

// Relax the shortest signed angle to the provisional velocity. The stochastic
// persistence process still owns redraws, and rotation preserves active speed.
PC_HOST_DEVICE inline void align(real (&active)[3], const real (&passive)[3], real elapsed)
{
    const auto x = active[0] + passive[0];
    const auto y = active[1] + passive[1];
    if ((x == 0 && y == 0) || (active[0] == 0 && active[1] == 0)) return;
    const auto angle = atan2(active[0] * y - active[1] * x, active[0] * x + active[1] * y);
    rotate(active, angle * -expm1(-elapsed));
}

PC_HOST_DEVICE inline void follow_velocity(real (&active)[3], const real (&velocity)[3], double elapsed)
{
    const double cross = double(active[0]) * velocity[1] - double(active[1]) * velocity[0];
    if (cross == 0) return;
    const double along = double(active[0]) * velocity[0] + double(active[1]) * velocity[1];
    const auto scale = hypot(cross, along);
    const auto gain = -expm1(-elapsed);
    rotate(active, 2 * atan2(gain * cross, (2 - gain) * scale + gain * along));
}

template<class Neighborhood, class Index, class Shapes>
PC_HOST_DEVICE void align_to_edge(real (&active)[3], const Neighborhood& cells, Index i,
                                  const Shapes& shapes, const parameters& law, real dt)
{
    if (active[0] == 0 && active[1] == 0) return;
    boundary_normal normal;
    normal.add(shapes[i]);
    double weight = 1;
    cells.each(i, [&](Index j, vector delta) {
        const auto w = neighborhood_weight(delta, law.radius_um);
        normal.add(shapes[j], w);
        weight += w;
        return true;
    });
    const auto along = normal.x * active[1] - normal.y * active[0];
    const auto across = normal.x * active[0] + normal.y * active[1];
    if (along == 0 || across == 0) return;
    const auto exposure = hypot(normal.x, normal.y) / weight;
    const auto decay = exp(-double(law.edge_alignment_per_min) * dt * exposure);
    rotate(active, atan2((1 - decay) * along * across, along * along + decay * across * across));
}

template<class Neighborhood, class Index, class Motion>
PC_HOST_DEVICE real neighbor_turn(Neighborhood nearby, Index i, const Motion& step_start,
                                  neighbor_alignment_parameters law, real dt)
{
    if (!nearby.mobile(i)) return 0;
    const auto own = step_start.motility(i);
    const auto speed = hypot(own.axes[0], own.axes[1]);
    if (speed == 0) return 0;
    const auto x = own.axes[0] / speed, y = own.axes[1] / speed;
    nearby.reach = law.radius_um;
    real torque = 0;
    nearby.each(i, [&](Index j, vector) {
        if (!nearby.mobile(j)) return true;
        const auto other = step_start.motility(j);
        const auto length = hypot(other.axes[0], other.axes[1]);
        if (length > 0)
            torque += x * (other.axes[1] / length) - y * (other.axes[0] / length);
        return true;
    });
    return dt * law.rate_per_min * torque;
}
} // namespace BioFVM::voronoi
