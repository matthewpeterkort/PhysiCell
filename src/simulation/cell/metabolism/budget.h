#pragma once

#include "simulation/primitives/inheritance/partition.h"

#include "simulation/cell/expression/parameters.h"

#include <cmath>

namespace BioFVM
{
// ATP and ADP stay in the chemical pools. This budget lasts one substep.
struct atp_budget
{
    real potential{}, usable{}, paid{}, unmet{}, available{};
    real recharged{};

    static PC_HOST_DEVICE atp_budget reserve(real atp, real adp, real potential, real turnover, real maintenance)
    {
        const real usable = fmin(potential, turnover * (atp + adp));
        const real paid = fmin(maintenance, atp + usable);
        return {potential, usable, paid, maintenance - paid, atp + usable - paid};
    }

    PC_HOST_DEVICE bool close(real& atp, real& adp, double hydrolyzed)
    {
        const double spent = paid + hydrolyzed;
        const double recharge = fmin(double(usable), adp + spent);
        const double after = double(atp) + (recharge - spent);
        if (after < -32 * std::numeric_limits<real>::epsilon() * (atp + recharge))
            return false;
        atp = real(fmax(0., after));
        adp = real(fmax(0., double(adp) + (spent - recharge)));
        recharged = real(recharge);
        return std::isfinite(atp) && std::isfinite(adp);
    }
};

struct maintenance_history
{
    real fraction{};

    PC_HOST_DEVICE void advance(const atp_budget& budget, real dt, real memory)
    {
        const auto total = budget.paid + budget.unmet;
        const auto deficit = total > 0 ? budget.unmet / total : real(0);
        fraction += (deficit - fraction) * -expm1(-dt / memory);
    }
};

struct protein_growth_state
{
    real pending{};

    PC_HOST_DEVICE void incorporate(real yield, real residues)
    {
        pending += yield * residues;
    }

    PC_HOST_DEVICE protein_growth_state split()
    {
        return {primitives::split_equally(pending)};
    }

    PC_HOST_DEVICE bool apply(real& nuclear, real& cytoplasm, real fraction)
    {
        const auto before = nuclear + cytoplasm;
        const auto part = pending * fraction;
        nuclear += part;
        cytoplasm += pending - part;
        const auto tolerance = 16 * std::numeric_limits<real>::epsilon() * before;
        if (!std::isfinite(nuclear) || !std::isfinite(cytoplasm) || nuclear < -tolerance || cytoplasm < -tolerance)
            return false;
        nuclear = fmax(real(0), nuclear);
        cytoplasm = fmax(real(0), cytoplasm);
        pending = 0;
        return true;
    }
};

} // namespace BioFVM
