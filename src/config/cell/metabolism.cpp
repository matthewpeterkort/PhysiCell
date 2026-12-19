#include "cell_config.h"
#include "field/microenvironment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>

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

Membrane_Exchange read_membrane(const Cell_Definition& cell, Config_Node node,
                                const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
        if (key != "substrate" && key != "kin" && key != "kout" && key != "initial_concentration" &&
            key != "lysis_release_fraction" && key != "ingestion_transfer_fraction")
            throw std::invalid_argument("Unknown membrane setting " + key + " for " + cell.name);
    const auto substrate = metabolic_substrate(field, node.require("substrate").as_string(), cell.name);
    if (!cell.phenotype.metabolic_uptake.contains(substrate))
        throw std::invalid_argument("Membrane exchange requires uptake of " +
                                    field.density_names[substrate] + " for " + cell.name);
    const auto kin = node.require("kin").as_double();
    const auto kout = node.require("kout").as_double();
    const auto initial = node.get("initial_concentration").as_double(0);
    const auto release = node.get("lysis_release_fraction").as_double(0);
    const auto transfer = node.get("ingestion_transfer_fraction").as_double(1);
    for (const auto& [label, value, allow_zero] : std::array{
             std::tuple{"kin", kin, false}, std::tuple{"kout", kout, false},
             std::tuple{"initial_concentration", initial, true},
             std::tuple{"lysis_release_fraction", release, true},
             std::tuple{"ingestion_transfer_fraction", transfer, true}})
    {
        if (!std::isfinite(value) || value < 0 || (!allow_zero && value == 0) ||
            value > BioFVM::largest_real || (value != 0 && !std::isnormal(BioFVM::real(value))))
            throw std::invalid_argument(std::string("Membrane ") + label +
                                        (allow_zero ? " must be finite and nonnegative for " : " must be positive for ") +
                                        cell.name);
    }
    if (release > 1 || transfer > 1)
        throw std::invalid_argument("Membrane release and transfer fractions must be between zero and one for " + cell.name);
    return {substrate, kin, kout, initial, release, transfer};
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

Conversion read_conversion(const Cell_Definition& cell, Config_Node node, const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
        if (key != "substrate" && key != "product" && key != "yield_per_uptake" &&
            key != "hypoxic_yield_per_uptake")
            throw std::invalid_argument("Unknown conversion setting " + key + " for " + cell.name);

    const auto substrate = metabolic_substrate(field, node.require("substrate").as_string(), cell.name);
    const auto product = metabolic_substrate(field, node.require("product").as_string(), cell.name);
    if (substrate == product)
        throw std::invalid_argument("Conversion substrate and product must be different for " + cell.name);
    if (!cell.phenotype.metabolic_uptake.contains(substrate))
        throw std::invalid_argument("Conversion requires uptake of " + field.density_names[substrate] + " for " + cell.name);
    const auto yield = node.require("yield_per_uptake").as_double();
    const auto hypoxic_yield = node.get("hypoxic_yield_per_uptake").as_double(yield);
    if (!std::isfinite(yield) || yield < 0 || yield > BioFVM::largest_real ||
        !std::isfinite(hypoxic_yield) || hypoxic_yield < 0 || hypoxic_yield > BioFVM::largest_real)
        throw std::invalid_argument("Conversion yield_per_uptake must be finite and nonnegative for " + cell.name);
    return {substrate, product, yield, hypoxic_yield};
}
}

void configure_metabolism(Cell_Definition& cell, Config_Node metabolism, const BioFVM::Microenvironment& field)
{
    auto& uptake = cell.phenotype.metabolic_uptake;
    if (metabolism)
    {
        const auto entries = metabolism.require("uptake").items();
        const auto membrane = metabolism.get("membrane");
        const auto glycolysis = metabolism.get("glycolysis");
        const auto conversions = metabolism.get("conversions");
        for (const auto& [key, value] : metabolism.members())
            if (key != "uptake" && key != "membrane" && key != "glycolysis" && key != "conversions")
                throw std::invalid_argument("Unknown metabolism setting for " + cell.name);
        uptake.clear();
        cell.phenotype.membrane.clear();
        cell.phenotype.glycolysis.reset();
        cell.phenotype.conversions.clear();
        for (const auto entry : entries)
        {
            const std::string name = entry.require("substrate").as_string();
            const auto substrate = metabolic_substrate(field, name, cell.name);
            const auto maximum = entry.require("max_rate").as_double();
            const auto half = entry.require("half_saturation").as_double();
            for (const auto& [key, value] : entry.members())
                if (key != "substrate" && key != "max_rate" && key != "half_saturation" &&
                    key != "hypoxic_uptake_factor")
                    throw std::invalid_argument("Unknown uptake setting for " + cell.name + " and " + name);
            const auto factor = entry.get("hypoxic_uptake_factor").as_double(1);
            if (maximum <= 0 || half <= 0)
                throw std::invalid_argument("Metabolic max_rate and half_saturation must be positive for " +
                                            cell.name + " and " + name);
            if (!(factor > 0) || factor > BioFVM::largest_real || !std::isnormal(BioFVM::real(factor)))
                throw std::invalid_argument("hypoxic_uptake_factor must be positive for " +
                                            cell.name + " and " + name);
            if (!uptake.emplace(substrate, Michaelis_Menten{maximum, half, factor}).second)
                throw std::invalid_argument("Duplicate metabolic uptake of " + name + " for " + cell.name);
        }
        if (membrane)
        {
            for (const auto entry : membrane.items())
            {
                const auto exchange = read_membrane(cell, entry, field);
                if (std::any_of(cell.phenotype.membrane.begin(), cell.phenotype.membrane.end(),
                                [&](const auto& existing) { return existing.substrate == exchange.substrate; }))
                    throw std::invalid_argument("Specify membrane exchange only once per substrate for " + cell.name);
                cell.phenotype.membrane.push_back(exchange);
            }
        }
        if (glycolysis)
        {
            cell.phenotype.glycolysis = read_glycolysis(cell, glycolysis, field);
            const auto glucose = cell.phenotype.glycolysis->glucose;
            const auto uptake_rate = uptake.find(glucose);
            if (cell.phenotype.glycolysis->hypoxic_uptake_factor != 1 &&
                uptake_rate != uptake.end() && uptake_rate->second.hypoxic_uptake_factor != 1)
                throw std::invalid_argument("Specify the hypoxic uptake factor once per substrate for " + cell.name);
        }
        if (conversions)
        {
            for (const auto entry : conversions.items())
            {
                const auto conversion = read_conversion(cell, entry, field);
                const bool duplicate =
                    (cell.phenotype.glycolysis &&
                     cell.phenotype.glycolysis->lactate == conversion.product) ||
                    std::any_of(cell.phenotype.conversions.begin(), cell.phenotype.conversions.end(),
                                [&](const auto& pathway) { return pathway.product == conversion.product; });
                if (duplicate)
                    throw std::invalid_argument("Specify metabolic release only once per product and cell type for " +
                                                cell.name);
                cell.phenotype.conversions.push_back(conversion);
            }
        }
    }
    for (const auto& [substrate, rate] : uptake)
        if (cell.phenotype.secretion.uptake_rates[substrate] != 0)
            throw std::invalid_argument("Cannot combine metabolic uptake and uptake_rate for " +
                                        cell.name + " and " + field.density_names[substrate]);
}
}
