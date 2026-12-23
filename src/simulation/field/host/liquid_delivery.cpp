#include "liquid_delivery.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace BioFVM
{
liquid_delivery::liquid_delivery(const fluid_program& program, std::size_t count, const liquid_event& event,
                                 const fluid_transfer& transfer) : voxels(count)
{
    const delivery_ports uniform{};
    const auto& mask = event.ports ? program.ports.at(event.ports - 1) : uniform;
    for (std::size_t i = 0; i < count; ++i)
    {
        auto& v = voxels[i];
        v.fraction = program.share(i, count);
        if (v.fraction == 0) continue;
        const auto portion = [&](const std::vector<double>& shares) {
            return shares.empty() ? v.fraction : shares[i];
        };
        const auto initial = v.fraction * transfer.before_ml;
        const auto target = v.fraction * transfer.after_ml;
        v.removed_ml = event.withdraw_ml * portion(mask.withdrawal);
        const auto vapor = event.evaporate_ml * portion(mask.evaporation);
        const auto added = event.add_ml * portion(mask.addition);
        const auto tolerance = 32 * std::numeric_limits<double>::epsilon() * initial;
        if (v.removed_ml + vapor > initial + tolerance)
            throw std::invalid_argument("well_fluid withdrawal or evaporation exceeds local liquid");
        v.removed_ml = std::min(v.removed_ml, initial);
        if (event.return_sample)
        {
            v.retain = 1;
            continue;
        }
        const auto left = initial - v.removed_ml;
        const auto local = std::max(0.0, left - vapor) + added;
        if (vapor && left && local == 0)
            throw std::invalid_argument("well_fluid evaporation leaves a dry voxel");
        // Local concentration times min(local,target)/target.
        const auto denominator = std::max(target, local);
        v.retain = left / denominator;
        v.add = added / denominator;
        v.surplus_ml = std::max(0.0, local - target);
        v.deficit = std::max(0.0, target - local) / target;
        displaced_ml += v.surplus_ml;
    }
}
}
