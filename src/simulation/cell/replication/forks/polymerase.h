#pragma once

#include "simulation/cell/replication/forks/parameters.h"

#include "simulation/cell/replication/labeling/label.h"

#include <cmath>

namespace BioFVM
{
// One catalytic site per moving front. The reaction competes for a
// primary template base. The helicase independently limits speed in bp/min.
struct polymerase_flux
{
    real bp_per_min{}, analog_fraction{};

    PC_HOST_DEVICE static polymerase_flux compete(const fork_parameters& f, real fronts, real enzyme_fmol,
                                                  real inverse_volume, real nucleotide, real analog)
    {
        const auto& p = f.polymerase;
        const double natural = double(nucleotide) * inverse_volume / p.nucleotide_km;
        const double substitute = double(analog) * inverse_volume / p.analog_km;
        const double normal_rate = natural * p.nucleotide_kcat;
        const double analog_rate = substitute * p.analog_kcat;
        const double total = normal_rate + analog_rate;
        const double sites = fmin(double(fronts), double(enzyme_fmol) * molecules_per_fmol);
        // At depletion keep an attempted tract so the existing withdrawal
        // records a shortage. Neither an empty pool nor an inhibitor can pay.
        if (!(total > 0)) return {real(sites * f.speed), 0};
        const double bp_per_site = total / (1 + natural + substitute) / (f.fmol_per_bp * molecules_per_fmol);
        return {real(sites * fmin(double(f.speed), bp_per_site)), real(analog_rate / total)};
    }
};

// Completed bypass tracts still holding a TLS enzyme. Only the cohort
// present at the opening can return to ordinary synthesis in this substep.
struct fork_handoff_state
{
    real waiting{}, returned{};
    fork_label::population marks{};

    PC_HOST_DEVICE real exchange(real spare, real inverse_volume, real rate, real dt, real extending,
                                 real completed, fork_label::population& incoming, fork_label* pulse)
    {
        const real hazard = real(spare / molecules_per_fmol) * inverse_volume * rate;
        const real resumed = fmin(spare, waiting * -expm1(-hazard * dt));
        if (pulse)
        {
            pulse->exit(marks, waiting, resumed, 0);
            if (completed > 0) marks.add(incoming.take(completed / extending));
        }
        returned += resumed;
        waiting = (waiting - resumed) + completed;
        return resumed;
    }

    PC_HOST_DEVICE void close()
    {
        marks = {};
        waiting = 0;
    }

    PC_HOST_DEVICE bool finite() const
    {
        return waiting >= 0 && std::isfinite(waiting + returned);
    }
};
}
