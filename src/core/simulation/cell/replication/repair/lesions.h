#pragma once

#include "simulation/intracellular/records/reaction_inputs.h"

namespace BioFVM
{
// Each class has current, cumulative formed and cumulative repaired counts.
// Each route has a separate lifetime extent. Scratch never carries a request
// across a substep, and all sensors read the same opening counts.
struct lesion_ledger
{
    const lesion_parameters* classes{};
    const repair_parameters* routes{};
    lesion_value* values{};
    unsigned int count{};

    PC_HOST_DEVICE void seed() const
    {
        for (unsigned i = 0; i < count; ++i)
            values[classes[i].column].count = classes[i].kinetics.initial;
    }

    // Store a nonnegative spendable part. Single repair debits can be
    // orders of magnitude below one float spacing of a whole ATP pool.
    PC_HOST_DEVICE void store(real& pool, unsigned int column, double amount) const
    {
        pool = real(amount);
        if constexpr (sizeof(real) == sizeof(float))
            if (pool > amount) pool = nextafterf(pool, 0.0f);
        values[column].count = amount - pool;
    }

    template<class Operation>
    PC_HOST_DEVICE void carriers(Operation op) const
    {
        if (!count) return;
        const auto first = classes[0].route_first;
        for (auto i = first; i < classes[count - 1].route_end; ++i)
        {
            const auto& r = routes[i];
            if (!r.cost) continue;
            bool free = true, spent = true;
            for (auto j = first; j < i; ++j)
            {
                free &= routes[j].energy != r.energy;
                spent &= routes[j].spent != r.spent;
            }
            if (free) op(r.energy, r.free_low);
            if (spent) op(r.spent, r.spent_low);
        }
    }

    PC_HOST_DEVICE void divide(lesion_value* sister, bool reverse) const
    {
        for (unsigned i = 0; i < count; ++i)
        {
            const auto& p = classes[i];
            const auto col = p.column;
            const double initial = values[col].count;
            const double fraction = p.kinetics.daughter_fraction;
            sister[col] = {initial * (reverse ? 1 - fraction : fraction)};
            values[col] = {initial - sister[col].count};
            for (unsigned j = col + 1; j < col + 3; ++j) values[j] = sister[j] = {};
            for (auto j = p.route_first; j < p.route_end; ++j)
                values[routes[j].column] = sister[routes[j].column] = {};
        }
    }

    PC_HOST_DEVICE bool advance(replication_increment dna, const reaction_inputs& opening,
                                const chemical_regulator* signals, real* pools, real dt) const
    {
        if (!count) return true;
        const auto first = classes[0].route_first;
        const auto end = classes[count - 1].route_end;
        for (unsigned i = 0; i < count; ++i)
        {
            const auto& spec = classes[i];
            const auto& p = spec.kinetics;
            auto& current = values[spec.column];
            const real added = dt * p.induction * opening.modulation(signals, p.induction_regulators) +
                dna.synthesized * p.synthesis_yield + dna.analog * p.analog_yield + dna.shortage * p.shortage_yield +
                fmax(real(0), dna.collapsed - dna.cleaved) * p.collapse_yield + dna.cleaved * spec.cleavage_yield;
            current.request = added;
            const real basal = p.repair * opening.modulation(signals, p.repair_regulators);
            real total = basal;
            for (auto j = spec.route_first; j < spec.route_end; ++j)
            {
                const auto& r = routes[j];
                const bool eligible = (r.phase == no_chemical_index || r.phase == opening.phase) &&
                    pools[r.enzyme] > 0 && r.turnover > 0 && (!r.cost || pools[r.energy] > 0);
                auto& flow = values[r.column];
                flow.request = eligible ? r.rate * opening.modulation(signals, r.regulators) : real(0);
                total += flow.request;
            }
            // Exact constant production and competing first-order losses.
            const double exposure = double(total) * dt;
            const double loss = -expm1(-exposure);
            const double unit = total > 0 ? (current.count * loss + added * (1 - loss / exposure)) / total : 0;
            current.funded = real(unit * basal);
            for (auto j = spec.route_first; j < spec.route_end; ++j)
                values[routes[j].column].request *= unit;
        }
        // The same catalyst can serve multiple classes. Share one turnover
        // budget in proportion to demand, then share each energy carrier.
        for (auto j = first; j < end; ++j)
        {
            const auto& r = routes[j];
            double demand = 0;
            for (auto k = first; k < end; ++k)
                if (routes[k].enzyme == r.enzyme) demand += values[routes[k].column].request;
            const double available = pools[r.enzyme] * molecules_per_fmol * r.turnover * dt;
            auto& flow = values[r.column];
            flow.funded = demand > available ? real(flow.request * (available / demand)) : flow.request;
        }
        for (auto j = first; j < end; ++j)
        {
            const auto& r = routes[j];
            if (!r.cost) continue;
            bool leader = true;
            for (auto k = first; k < j; ++k)
                if (routes[k].energy == r.energy) leader = false;
            if (!leader) continue;
            double demand = 0;
            for (auto k = j; k < end; ++k)
                if (routes[k].energy == r.energy)
                    demand += double(values[routes[k].column].funded) * routes[k].cost;
            if (!(demand > 0)) continue;
            const double available = double(pools[r.energy]) + values[r.free_low].count;
            const double charge = fmin(available, demand / molecules_per_fmol);
            const double scale = charge * molecules_per_fmol / demand;
            for (auto k = j; k < end; ++k)
                if (routes[k].energy == r.energy)
                    values[routes[k].column].funded *= scale;
            store(pools[r.energy], r.free_low, available - charge);
            store(pools[r.spent], r.spent_low, double(pools[r.spent]) + values[r.spent_low].count + charge);
        }
        for (unsigned i = 0; i < count; ++i)
        {
            const auto& spec = classes[i];
            auto& current = values[spec.column];
            double paid = current.funded;
            for (auto j = spec.route_first; j < spec.route_end; ++j)
            {
                auto& flow = values[routes[j].column];
                flow.count += flow.funded;
                paid += flow.funded;
            }
            values[spec.column + 1].count += current.request;
            values[spec.column + 2].count += paid;
            current.count = fmax(0.0, current.count + current.request - paid);
            if (!std::isfinite(current.count + paid + current.request)) return false;
        }
        return true;
    }
};
}
