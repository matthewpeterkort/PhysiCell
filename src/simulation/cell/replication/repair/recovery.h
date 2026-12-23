#pragma once

#include "simulation/cell/replication/forks/parameters.h"

#include "simulation/cell/replication/state.h"
#include "simulation/cell/replication/labeling/label.h"

namespace BioFVM
{
struct fork_exits
{
    real restarted{}, collapsed{}, leaving{};

    static PC_HOST_DEVICE fork_exits competing(real count, real restart, real collapse, real dt)
    {
        const real total = restart + collapse;
        if (!(count > 0 && total > 0))
            return {};
        const real leaving = count * -expm1(-total * dt);
        const real resumed = leaving * (restart / total);
        return {resumed, leaving - resumed, leaving};
    }
};

struct fork_recovery_step
{
    real* excised_analog{};
    real repair_activity{1};
    fork_label* label{};
};

// Keep the spendable part rounded down. The positive remainder cannot
// be spent twice by an ordinary reaction reading the high part.
struct repair_balance
{
    real nucleotide{}, product{}, incorporated{}, analog{};

    PC_HOST_DEVICE static void store(real& high, real& low, double total)
    {
        high = real(total);
        if constexpr (sizeof(real) == sizeof(float))
            if (double(high) > total)
                high = nextafterf(high, 0.0f);
        low = real(total - high);
    }

    PC_HOST_DEVICE void refresh(real& free, real& excised)
    {
        if (nucleotide) store(free, nucleotide, double(free) + nucleotide);
        if (product) store(excised, product, double(excised) + product);
    }

    PC_HOST_DEVICE real replace(real requested, replication_state& dna, real& free, real& excised)
    {
        const double supply = double(free) + nucleotide;
        const double bound = double(dna.analog_incorporated) + analog;
        const double amount = fmin(fmin(supply, bound), double(requested) / molecules_per_fmol);
        if (!(amount > 0))
            return 0;
        store(free, nucleotide, supply - amount);
        store(dna.analog_incorporated, analog, bound - amount);
        store(dna.incorporated, incorporated, double(dna.incorporated) + incorporated + amount);
        store(excised, product, double(excised) + product + amount);
        return real(amount * molecules_per_fmol);
    }

    PC_HOST_DEVICE repair_balance split(real free_share, real product_share)
    {
        const repair_balance sister{nucleotide * free_share, product * product_share,
                                    incorporated / 2, analog / 2};
        nucleotide -= sister.nucleotide;
        product -= sister.product;
        incorporated -= sister.incorporated;
        analog -= sister.analog;
        return sister;
    }
};

// Expected numbers within the stalled cohort. Each blocked fork carries one
// blocking analog already counted in the DNA material inventory.
struct fork_recovery_state
{
    real shortage{}, analog_blocked{};
    repair_balance residual{};

    PC_HOST_DEVICE void finish() { shortage = analog_blocked = 0; }

    PC_HOST_DEVICE fork_exits recover(const fork_recovery_parameters& p, fork_recovery_step step,
                                     real supplied, real dt, replication_state& dna, real& nucleotide)
    {
        auto exits = fork_exits::competing(shortage, supplied * p.shortage_restart,
                                          (1 - supplied) * p.shortage_collapse, dt);
        if (step.label) step.label->exit(step.label->shortage, shortage, exits.restarted, exits.collapsed);
        shortage = fmax(real(0), shortage - exits.restarted - exits.collapsed);
        if (!(analog_blocked > 0))
            return exits;

        const auto blocked = fork_exits::competing(analog_blocked,
            step.excised_analog && nucleotide > 0 && supplied ? p.analog_repair * step.repair_activity : 0,
            p.analog_collapse, dt);
        // Represent excision and replacement as a single repair event. A
        // normal nucleotide pays for the replacement, and the excised
        // analog leaves DNA for its named internal product pool.
        const real repaired = blocked.restarted > 0 ?
            residual.replace(blocked.restarted, dna, nucleotide, *step.excised_analog) : real(0);
        if (step.label) step.label->exit(step.label->analog, analog_blocked, repaired, blocked.collapsed);
        analog_blocked = fmax(real(0), analog_blocked - repaired - blocked.collapsed);
        exits.restarted += repaired;
        exits.collapsed += blocked.collapsed;
        exits.leaving += repaired + blocked.collapsed;
        return exits;
    }

    PC_HOST_DEVICE bool finite() const
    {
        return std::isfinite(shortage) && std::isfinite(analog_blocked);
    }
};
}
