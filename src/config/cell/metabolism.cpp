#include "cell_config.h"
#include "field/microenvironment.h"

#include <stdexcept>
#include <string>

namespace PhysiCell
{
void configure_metabolism(Cell_Definition& cell, Config_Node metabolism, const BioFVM::Microenvironment& field)
{
    auto& uptake = cell.phenotype.metabolic_uptake;
    if (metabolism)
    {
        const auto entries = metabolism.require("uptake").items();
        if (metabolism.members().size() != 1)
            throw std::invalid_argument("Unknown metabolism setting for " + cell.name);
        uptake.clear();
        for (const auto entry : entries)
        {
            const std::string name = entry.require("substrate").as_string();
            const auto index = field.find_density_index(name);
            if (name.empty() || index < 0)
                throw std::invalid_argument("Unknown metabolic substrate '" + name + "' for " + cell.name);
            const auto substrate = static_cast<unsigned int>(index);
            const auto maximum = entry.require("max_rate").as_double();
            const auto half = entry.require("half_saturation").as_double();
            if (entry.members().size() != 3)
                throw std::invalid_argument("Unknown uptake setting for " + cell.name + " and " + name);
            if (maximum <= 0 || half <= 0)
                throw std::invalid_argument("Metabolic max_rate and half_saturation must be positive for " +
                                            cell.name + " and " + name);
            if (!uptake.emplace(substrate, Michaelis_Menten{maximum, half}).second)
                throw std::invalid_argument("Duplicate metabolic uptake of " + name + " for " + cell.name);
        }
    }
    for (const auto& [substrate, rate] : uptake)
        if (cell.phenotype.secretion.uptake_rates[substrate] != 0)
            throw std::invalid_argument("Cannot combine metabolic uptake and uptake_rate for " +
                                        cell.name + " and " + field.density_names[substrate]);
}
}
