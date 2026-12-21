#pragma once

#include "chemistry_parameters.h"

#include <cmath>

namespace BioFVM
{
// Protein amounts live in the ordinary chemical columns. Only the cleavage
// history of a specified structural target needs a separate state.
struct intrinsic_apoptosis
{
    double cleavage_exposure{}, last_site_exposure{}, commitment_time{-1};
    bool consumed{};

    PC_HOST_DEVICE real cleaved_fraction() const
    {
        return -expm1(-cleavage_exposure);
    }

    PC_HOST_DEVICE void arm(const apoptosis_parameters& p, double draw)
    {
        if (p.death_model != no_chemical_index)
            last_site_exposure = -log(-expm1(log(draw) / p.sites));
    }

    PC_HOST_DEVICE bool pending() const { return commitment_time >= 0 && !consumed; }

    PC_HOST_DEVICE unsigned int consume(const apoptosis_parameters& p)
    {
        if (!pending())
            return no_chemical_index;
        consumed = true;
        return p.death_model;
    }

    PC_HOST_DEVICE static void activate(real& precursor, real& product, real exposure)
    {
        const auto initial = precursor;
        precursor *= exp(-exposure);
        product += initial - precursor;
    }

    // p maps each role to an internal amount column. Pore conductance is
    // volume per pore per minute. Both compartments exchange down gradient.
    PC_HOST_DEVICE bool advance(const apoptosis_parameters& p, real* pools, real volume,
                                real dt, double time)
    {
        auto& mitochondrial = pools[p.mitochondrial_c];
        auto& cytosolic = pools[p.cytosolic_c];
        auto& free_apaf = pools[p.apaf];
        auto& loaded = pools[p.loaded_apaf];
        const auto starting_c = cytosolic;
        const auto starting_complex = loaded;
        const auto starting_9 = pools[p.active9];
        const auto starting_3 = pools[p.active3];
        const auto vm = volume * p.mitochondrial_fraction;
        const auto vc = volume * p.cytosolic_fraction;
        const auto conductance = pools[p.pore] * real(molecules_per_fmol) * p.conductance;
        const auto equilibrium = (mitochondrial + cytosolic) * (vm / (vm + vc));
        const auto exposure = conductance * (real(1) / vm + real(1) / vc) * dt;
        const real transfer = (mitochondrial - equilibrium) * -expm1(-exposure);
        mitochondrial -= transfer;
        cytosolic += transfer;
        // Loaded Apaf is counted in monomer equivalents containing one cytochrome c each.
        const auto concentration = real(1e3) / vc;
        const real bound = fmin(fmin(cytosolic, free_apaf), p.assembly * starting_c * free_apaf * concentration * dt);
        free_apaf -= bound;
        cytosolic -= bound;
        loaded += bound;
        activate(pools[p.pro9], pools[p.active9], p.activate9 * starting_complex / p.subunits * concentration * dt);
        activate(pools[p.pro3], pools[p.active3], p.activate3 * starting_9 * concentration * dt);

        const double rate = double(p.cleavage) * starting_3 * concentration;
        if (p.death_model != no_chemical_index && rate > 0 && commitment_time < 0)
        {
            // Last cleavage of N independent, equally susceptible sites.
            // P(all cleaved by exposure H) = (1 - exp(-H))^N.
            if (cleavage_exposure + rate * dt >= last_site_exposure)
                commitment_time = time + (last_site_exposure - cleavage_exposure) / rate;
        }
        cleavage_exposure += rate * dt;
        return std::isfinite(cleavage_exposure) && std::isfinite(mitochondrial) && std::isfinite(cytosolic) &&
               std::isfinite(loaded) && std::isfinite(pools[p.active9]) && std::isfinite(pools[p.active3]);
    }
};
}
