#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace BioFVM
{
struct bath_species
{
    unsigned int field;
    double units_per_mM;
};

struct mobile_pair
{
    unsigned int solute, partner, complex;
    double association, dissociation;
};

struct adsorption_site
{
    unsigned int solute;
    double association, dissociation, loss;
};

struct mobile_product
{
    unsigned int species;
    double coefficient;
};

struct soluble_conversion
{
    unsigned int reactant;
    std::size_t first, end;
    double rate;
};

struct surface_state
{
    double bound{}, lost{};
};

struct extracellular_snapshot
{
    std::vector<surface_state> surface;
    std::vector<double> extent;
};

struct extracellular_program
{
    unsigned int substeps{};
    std::vector<bath_species> species;
    std::vector<mobile_pair> binding;
    std::vector<soluble_conversion> conversions;
    std::vector<mobile_product> products;
    std::vector<adsorption_site> adsorption;
    std::vector<double> capacity, initial_fraction;
    std::vector<std::string> sites, channels;

    bool enabled() const { return substeps != 0; }
    surface_state initial(std::size_t offset, std::size_t plane) const
    {
        return {capacity[offset] * initial_fraction[offset / plane], 0};
    }
};
}
