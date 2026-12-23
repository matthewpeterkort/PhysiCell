#include "simulation/mechanics/population/force_dispatch.h"

namespace BioFVM
{
void advance_linked_mechanics(gpu_resident_cells& p, unsigned int blocks, const resident_pair_view& view,
                              const gpu_motion_step& motion, real mechanics_dt)
{
    with_pair_parameters(p.view, [&](auto parameters) {
        if (p.ordered_contacts)
            launch_mechanics<false, true, decltype(parameters)::value>(p, blocks, view, motion, mechanics_dt);
        else
            launch_mechanics<false, false, decltype(parameters)::value>(p, blocks, view, motion, mechanics_dt);
    });
}
} // namespace BioFVM
