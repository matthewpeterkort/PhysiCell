#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace BioFVM
{
// Equations consume one cell's rates and have no access to the population stride.
class metabolic_flux_row
{
    const real* rates;

  public:
    PC_HOST_DEVICE explicit metabolic_flux_row(const real* values) : rates(values) {}

    PC_HOST_DEVICE real operator[](unsigned int column) const
    {
        return rates[column];
    }
};

struct michaelis_menten
{
    real max_rate, half_saturation;
    real hypoxic_max_rate = max_rate;

    PC_HOST_DEVICE real demand(real concentration, real memory = 0) const
    {
        const real maximum = max_rate + memory * (hypoxic_max_rate - max_rate);
        return concentration > 0 ? maximum * (concentration / (half_saturation + concentration)) : real(0);
    }
};

// Mao et al. Eq. S8 membrane mass-transfer coefficients in micron/min and
// initial intracellular concentration in mM.
struct resident_membrane
{
    real inward, outward, initial, release, transfer;
    bool storage_only = false;
};

struct resident_buffer_component
{
    real pka, total, co2;
};

// Explicit proton balance for monoprotic weak-acid/base components and an
// open CO2/HCO3- component. Acid equivalents are supplied by the caller.
PC_HOST_DEVICE inline real buffer_equilibrium_ph(real acid, real initial_ph, real water_p_kw,
                                                  const resident_buffer_component* components,
                                                  unsigned int component_count)
{
    if (acid <= real(0) || !components || component_count == 0)
        return initial_ph;
    const auto h0 = real(1000) * pow(real(10), -initial_ph);
    const auto oh0 = real(1000) * pow(real(10), initial_ph - water_p_kw);
    real low = 0, high = 14;
    for (int iteration = 0; iteration < 60; ++iteration)
    {
        const auto mid = real(0.5) * (low + high);
        const auto h = real(1000) * pow(real(10), -mid);
        const auto oh = real(1000) * pow(real(10), mid - water_p_kw);
        real consumed = (h - h0) - (oh - oh0);
        for (unsigned int i = 0; i < component_count; ++i)
        {
            const auto& component = components[i];
            if (component.total > 0)
            {
                const auto initial_base = component.total / (real(1) + pow(real(10), component.pka - initial_ph));
                const auto current_base = component.total / (real(1) + pow(real(10), component.pka - mid));
                consumed += initial_base - current_base;
            }
            else
            {
                const auto initial_base = component.co2 * pow(real(10), initial_ph - component.pka);
                const auto current_base = component.co2 * pow(real(10), mid - component.pka);
                consumed += initial_base - current_base;
            }
        }
        if (consumed - acid > real(0))
            low = mid;
        else
            high = mid;
    }
    return real(0.5) * (low + high);
}

struct resident_buffer_parameters
{
    bool active = false;
    bool share_voxel_response = false;
    unsigned int acid_substrate = 0, component_count = 0;
    real initial_ph = 0, water_p_kw = 0;
    std::vector<resident_buffer_component> components;
};

static constexpr unsigned int resident_atp_columns = 6;

struct resident_atp
{
    unsigned int oxygen_column, lactate_column;
    real p_to_o2, leak_weight, atp_linked_fraction, leak_fraction, glycolytic_yield;
};

struct atp_flux_values
{
    real oxidative, glycolytic, total, linked, leak, unassigned;
};

// Production rates in fmol/cell/min. The partition fractions are explicit
// inputs; this function does not represent an ATP pool.
PC_HOST_DEVICE inline atp_flux_values atp_production_rates(const resident_atp& accounting,
                                                            real oxygen, real lactate)
{
    const auto o2 = oxygen > real(0) ? oxygen : real(0);
    const auto lac = lactate > real(0) ? lactate : real(0);
    const auto linked = accounting.atp_linked_fraction * o2;
    const auto leak = accounting.leak_fraction * o2;
    const auto oxidative = accounting.p_to_o2 * (linked + accounting.leak_weight * leak);
    const auto glycolytic = accounting.glycolytic_yield * lac;
    return {oxidative, glycolytic, oxidative + glycolytic, linked, leak, o2 - linked - leak};
}

static constexpr unsigned int resident_biosynthesis_columns = 3;

struct resident_biosynthesis_type
{
    unsigned int first = 0, count = 0;
    real requested_rate = 0;
    real volume_per_biomass = 0;
};

struct resident_biosynthesis_term
{
    unsigned int flux_column = 0;
    real coefficient = 0, maintenance = 0;
};

struct biosynthesis_values
{
    real biomass_produced, maintenance_satisfied, maintenance_shortfall;
};

// Conserved allocation of realized substrate supply to maintenance first and
// then biomass synthesis limited by the least-supplied precursor. Column 0 is
// biomass produced (fmol/cell/min), column 1 is maintenance satisfied (0/1),
// column 2 is summed maintenance shortfall (fmol/cell/min).
PC_HOST_DEVICE inline biosynthesis_values allocate_biosynthesis(
    const resident_biosynthesis_type& config, const resident_biosynthesis_term* terms,
    metabolic_flux_row fluxes)
{
    if (config.count == 0)
        return {real(0), real(0), real(0)};
    const auto eps = real(64) * std::numeric_limits<real>::epsilon();
    real shortfall = 0;
    bool satisfied = true;
    for (unsigned int i = 0; i < config.count; ++i)
    {
        const auto& term = terms[config.first + i];
        const auto supply = fluxes[term.flux_column];
        const auto available = supply > real(0) ? supply : real(0);
        const auto consumed = available < term.maintenance ? available : term.maintenance;
        const auto missing = term.maintenance - consumed;
        shortfall += missing;
        if (missing > eps * (term.maintenance > real(1) ? term.maintenance : real(1)))
            satisfied = false;
    }
    if (!satisfied || !(config.requested_rate > real(0)))
        return {real(0), satisfied ? real(1) : real(0), shortfall};
    real maximum = 0;
    bool has_precursor = false;
    for (unsigned int i = 0; i < config.count; ++i)
    {
        const auto& term = terms[config.first + i];
        if (!(term.coefficient > real(0)))
            continue;
        const auto supply = fluxes[term.flux_column];
        const auto available = supply > real(0) ? supply : real(0);
        const auto remaining = available > term.maintenance ? available - term.maintenance : real(0);
        const auto capacity = remaining / term.coefficient;
        if (!has_precursor || capacity < maximum)
            maximum = capacity;
        has_precursor = true;
    }
    if (!has_precursor)
        return {real(0), real(1), shortfall};
    const auto produced = config.requested_rate < maximum ? config.requested_rate : maximum;
    return {produced, real(1), shortfall};
}

struct resident_oxidation_type
{
    bool active = false;
    unsigned int substrate = 0, oxygen = 0, product = 0;
    unsigned int consumption_column = 0, release_column = 0;
    real oxygen_per_substrate = 0, product_per_substrate = 0;
    real max_rate = 0, half_saturation = 0;
    real oxygen_per_fmol = 0, product_per_fmol = 0;
};

struct oxidation_step_values
{
    real oxidation_rate, oxygen_used_rate, product_release_rate, unassigned_rate;
    real remaining_internal_amount, remaining_oxygen_amount, product_amount;
};

// Explicit oxygen- and pool-limited intracellular oxidation allocation.
// Rates are fmol/cell/min; amounts are fmol and stoichiometry is caller-supplied.
PC_HOST_DEVICE inline oxidation_step_values allocate_oxidation(
    real internal_amount, real cell_volume, real max_rate, real half_saturation,
    real oxygen_amount, real oxygen_per_substrate, real product_per_substrate, real dt)
{
    if (!(cell_volume > real(0)) || !(dt > real(0)) || !(half_saturation > real(0)) ||
        !(oxygen_per_substrate > real(0)))
        return {0, 0, 0, 0, 0, 0, 0};
    const auto internal = internal_amount > real(0) ? internal_amount : real(0);
    const auto oxygen = oxygen_amount > real(0) ? oxygen_amount : real(0);
    const auto concentration = internal / (cell_volume * real(1e-3));
    const auto requested = max_rate > real(0) && concentration > real(0) ?
        max_rate * concentration / (half_saturation + concentration) : real(0);
    real rate = requested;
    const auto pool_limit = internal / dt;
    if (pool_limit < rate)
        rate = pool_limit;
    const auto oxygen_limit = oxygen / (oxygen_per_substrate * dt);
    if (oxygen_limit < rate)
        rate = oxygen_limit;
    if (!(rate > real(0)))
        rate = 0;
    const auto oxidized = rate * dt;
    const auto oxygen_used = oxidized * oxygen_per_substrate;
    const auto product = oxidized * product_per_substrate;
    return {rate, oxygen_used / dt, product / dt,
            requested > rate ? requested - rate : real(0),
            internal > oxidized ? internal - oxidized : real(0),
            oxygen > oxygen_used ? oxygen - oxygen_used : real(0), product};
}

struct resident_carbon_entry_type
{
    bool active = false;
    unsigned int first = 0, count = 0;
};

struct resident_carbon_entry_term
{
    unsigned int substrate = 0;
    real coefficient = 0;
};

struct resident_carbon_entry_reaction
{
    unsigned int input_first = 0, input_count = 0, output_first = 0, output_count = 0;
    real requested_rate = 0;
};

// One ordered reaction consumes available intracellular pools over dt, capped
// by its requested rate and available inputs, then produces outputs in place.
// Amounts are fmol, rates are fmol/cell/min and carbon balance is validated at
// configuration. Returns the allocated reaction rate in fmol/cell/min.
PC_HOST_DEVICE inline real carbon_entry_reaction_step(
    const resident_carbon_entry_reaction& reaction, const resident_carbon_entry_term* terms,
    real* amounts, real dt)
{
    if (!(dt > real(0)) || !(reaction.requested_rate > real(0)) || reaction.input_count == 0 ||
        reaction.output_count == 0)
        return real(0);
    real amount_limit = reaction.requested_rate * dt;
    for (unsigned int i = 0; i < reaction.input_count; ++i)
    {
        const auto& term = terms[reaction.input_first + i];
        const auto available = amounts[term.substrate] > real(0) ? amounts[term.substrate] : real(0);
        const auto input_limit = available / term.coefficient;
        if (input_limit < amount_limit)
            amount_limit = input_limit;
    }
    if (!(amount_limit > real(0)))
        return real(0);
    const auto rate = amount_limit / dt;
    for (unsigned int i = 0; i < reaction.input_count; ++i)
    {
        const auto& term = terms[reaction.input_first + i];
        const auto consumed = rate * dt * term.coefficient;
        auto& amount = amounts[term.substrate];
        amount = amount > consumed ? amount - consumed : real(0);
    }
    for (unsigned int i = 0; i < reaction.output_count; ++i)
    {
        const auto& term = terms[reaction.output_first + i];
        amounts[term.substrate] += rate * dt * term.coefficient;
    }
    return rate;
}

// Net product release follows the substrate actually allocated to this cell.
struct product_release
{
    unsigned int source_column{};
    real normal_yield{}, hypoxic_yield{};

    PC_HOST_DEVICE real release(real source_uptake, real memory) const
    {
        return source_uptake * (normal_yield + memory * (hypoxic_yield - normal_yield));
    }
};


struct membrane_flux_eval
{
    real x, flux, consumed, slope;
};

PC_HOST_DEVICE inline membrane_flux_eval membrane_exchange_step(
    real amount, real volume, real inward, real outward, real vmax, real km, real dt, real external)
{
    const real cap = volume * real(1e-3);
    const real surface = pow(volume, real(2.0 / 3.0));
    const real g_in = inward * surface * real(1e-3);
    const real g_out = outward * surface * real(1e-3);
    const real R = amount + dt * g_in * external;
    if (R > 0)
    {
        const real aq = cap + dt * g_out;
        const real bq = aq * km + dt * vmax - R;
        const real disc = bq * bq + real(4) * aq * R * km;
        const real root = sqrt(disc);
        // Use the equivalent positive root that adds like-signed terms.
        // For a concentrated pool bq is negative and bq + root loses precision.
        const real x = bq < 0 ? (root - bq) / (real(2) * aq) :
            (real(2) * R * km) / (bq + root);
        const real consumed = vmax * x / (km + x);
        const real curvature = dt * vmax * km / ((km + x) * (km + x));
        const real denominator_x = cap + dt * g_out + curvature;
        return {x, g_in * external - g_out * x, consumed, g_in * (cap + curvature) / denominator_x};
    }
    const real consumed = 0;
    const real curvature = dt * vmax * km / (km * km);
    const real denominator_x = cap + dt * g_out + curvature;
    return {0, g_in * external, consumed, g_in * (cap + curvature) / denominator_x};
}

PC_HOST_DEVICE inline membrane_flux_eval direct_uptake_step(real vmax, real km, real external)
{
    const real c = external > 0 ? external : real(0);
    const real consumed = vmax * c / (km + c);
    return {c, consumed, consumed, vmax * km / ((km + c) * (km + c))};
}

// Every cell sees the same pre-consumption concentration. A shortage
// scales all requests proportionally, independent of the order of cells.
struct nutrient_balance
{
    real remaining;
    real fraction;
};

PC_HOST_DEVICE
inline nutrient_balance consume_nutrient(real concentration, real requested_rate, real concentration_per_rate)
{
    if (requested_rate <= 0 || concentration <= 0)
        return {concentration, 0};
    const auto requested = requested_rate * concentration_per_rate;
    if (requested >= concentration)
        return {0, (concentration / requested_rate) / concentration_per_rate};
    return {concentration - requested, 1};
}
}
