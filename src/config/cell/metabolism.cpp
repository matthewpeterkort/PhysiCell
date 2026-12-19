#include "cell_config.h"
#include "field/microenvironment.h"

#include <stdexcept>
#include <string>

namespace PhysiCell
{
namespace
{
unsigned int metabolic_substrate(const BioFVM::Microenvironment& field, const std::string& name,
                                 const std::string& cell_name)
{
    const auto index = field.find_density_index(name);
    if (name.empty() || index < 0)
        throw std::invalid_argument("Unknown metabolic substrate '" + name + "' for " + cell_name);
    return static_cast<unsigned int>(index);
}

Glycolysis read_glycolysis(const Cell_Definition& cell, Config_Node node, const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
        if (key != "glucose" && key != "lactate" && key != "lactate_per_glucose" &&
            key != "hypoxic_uptake_factor" && key != "hypoxic_lactate_per_glucose")
            throw std::invalid_argument("Unknown glycolysis setting " + key + " for " + cell.name);

    const auto glucose = metabolic_substrate(field, node.get("glucose").as_string("glucose"), cell.name);
    const auto lactate = metabolic_substrate(field, node.get("lactate").as_string("lactate"), cell.name);
    if (glucose == lactate)
        throw std::invalid_argument("Glucose and lactate must be different substrates for " + cell.name);
    if (!cell.phenotype.metabolic_uptake.contains(glucose))
        throw std::invalid_argument("Glycolysis requires uptake of " + field.density_names[glucose] + " for " + cell.name);

    const auto yield = node.require("lactate_per_glucose").as_double();
    const auto hypoxic_yield = node.get("hypoxic_lactate_per_glucose").as_double(yield);
    const auto factor = node.get("hypoxic_uptake_factor").as_double(1);
    if (yield < 0 || yield > 2 || hypoxic_yield < 0 || hypoxic_yield > 2)
        throw std::invalid_argument("Lactate per glucose must be between zero and two for " + cell.name);
    if (factor <= 0)
        throw std::invalid_argument("hypoxic_uptake_factor must be positive for " + cell.name);
    return {glucose, lactate, yield, hypoxic_yield, factor};
}
}

void configure_metabolism(Cell_Definition& cell, Config_Node metabolism, const BioFVM::Microenvironment& field)
{
    auto& uptake = cell.phenotype.metabolic_uptake;
    if (metabolism)
    {
        const auto entries = metabolism.require("uptake").items();
        const auto glycolysis = metabolism.get("glycolysis");
        if (metabolism.members().size() != (glycolysis ? 2u : 1u))
            throw std::invalid_argument("Unknown metabolism setting for " + cell.name);
        uptake.clear();
        cell.phenotype.glycolysis.reset();
        for (const auto entry : entries)
        {
            const std::string name = entry.require("substrate").as_string();
            const auto substrate = metabolic_substrate(field, name, cell.name);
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
        if (glycolysis)
            cell.phenotype.glycolysis = read_glycolysis(cell, glycolysis, field);
    }
    for (const auto& [substrate, rate] : uptake)
        if (cell.phenotype.secretion.uptake_rates[substrate] != 0)
            throw std::invalid_argument("Cannot combine metabolic uptake and uptake_rate for " +
                                        cell.name + " and " + field.density_names[substrate]);
}
}
