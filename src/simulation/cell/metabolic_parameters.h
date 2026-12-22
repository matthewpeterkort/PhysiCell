#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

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

    real capacity{}, half{}, competitor_half{};
    unsigned int competitor{};

    PC_HOST_DEVICE bool exchanges() const { return inward > 0 || outward > 0 || capacity > 0; }
};

struct resident_atp
{
    unsigned int oxygen_column, lactate_column;
    real p_to_o2, leak_weight, atp_linked_fraction, leak_fraction, glycolytic_yield;
};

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

struct resident_oxidation_type
{
    bool active = false;
    unsigned int substrate = 0, oxygen = 0, product = 0;
    unsigned int consumption_column = 0, release_column = 0;
    real oxygen_per_substrate = 0, product_per_substrate = 0;
    real max_rate = 0, half_saturation = 0;
    real oxygen_per_fmol = 0, product_per_fmol = 0;
};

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

struct product_release
{
    unsigned int source_column{};
    real normal_yield{}, hypoxic_yield{};

    PC_HOST_DEVICE real release(real source_uptake, real memory) const
    {
        return source_uptake * (normal_yield + memory * (hypoxic_yield - normal_yield));
    }
};
}
