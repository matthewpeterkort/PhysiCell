#include "cell_config.h"
#include "field/microenvironment.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace PhysiCell
{
namespace
{
unsigned int substrate_index(const BioFVM::Microenvironment& field, Config_Node node)
{
    const auto name = node.as_string();
    const auto index = field.find_density_index(name);
    if (index < 0)
        throw std::invalid_argument("Unknown biology substrate " + std::string(name));
    return static_cast<unsigned int>(index);
}

BioFVM::real positive(Config_Node node, const char* name, double fallback = 0)
{
    const auto value = node.as_double(fallback);
    if (value <= 0 || value > BioFVM::largest_real || !std::isnormal(BioFVM::real(value)))
        throw std::invalid_argument(std::string(name) + " must be positive in the selected precision");
    return value;
}

BioFVM::response_curve curve(Config_Node node)
{
    return {positive(node.require("half_response"), "half_response"), positive(node.get("power"), "power", 1)};
}
}

void configure_cell_biology(Cell_Definition& cell, Config_Node phenotype, const BioFVM::Microenvironment& field)
{
    auto& p = cell.phenotype;
    if (const auto growth = phenotype.get("growth"))
    {
        for (const auto& [key, value] : growth.members())
            if (key != "nutrient" && key != "crowding" && key != "biomass")
                throw std::invalid_argument("Unknown growth setting " + key + " for " + cell.name);
        p.growth = {};
        if (const auto nutrient = growth.get("nutrient"))
        {
            p.growth.nutrient = curve(nutrient);
            p.growth.input = substrate_index(field, nutrient.require("substrate"));
            const std::string_view source = nutrient.get("source").as_string("concentration");
            if (source == "uptake")
                p.growth.source = BioFVM::supply_source::uptake;
            else if (source == "concentration")
                p.growth.source = BioFVM::supply_source::concentration;
            else
                throw std::invalid_argument("Growth nutrient source must be concentration or uptake");
        }
        if (const auto crowding = growth.get("crowding"))
            p.growth.crowding = curve(crowding);
        if (const auto biomass = growth.get("biomass"))
        {
            p.growth.biomass = curve(biomass);
            if (!p.metabolism.biosynthesis)
                throw std::invalid_argument("Growth biomass control requires biosynthesis for " + cell.name);
        }
    }
    if (p.growth.source == BioFVM::supply_source::uptake && !p.metabolism.uptake.contains(p.growth.input))
        throw std::invalid_argument("Growth control requires metabolic uptake for " + cell.name);
    if (p.growth.nutrient.half || p.growth.crowding.half || p.growth.biomass.half)
    {
        const auto& links = p.cycle.model().phase_links.at(0);
        if (links.size() != 1 || links.front().fixed_duration)
            throw std::invalid_argument("Growth control requires a single stochastic exit from the first live phase");
        const auto rate = p.cycle.data.exit_rate(0);
        if (rate < 0 || rate > BioFVM::largest_real)
            throw std::invalid_argument("Invalid baseline growth rate");
        p.growth.entry_rate = rate;
    }

    if (const auto adaptation = phenotype.get("adaptation"))
    {
        if (adaptation.members().empty())
            p.hypoxia = {};
        else
        {
            const auto initial = adaptation.get("initial").as_double();
            if (initial < 0 || initial > 1)
                throw std::invalid_argument("Initial hypoxia memory must be between zero and one");
            p.hypoxia = {
                .threshold = positive(adaptation.require("threshold"), "threshold"),
                .induction_time = positive(adaptation.require("induction_time"), "induction_time"),
                .recovery_time = positive(adaptation.require("recovery_time"), "recovery_time"),
                .initial = static_cast<BioFVM::real>(initial),
                .substrate = substrate_index(field, adaptation.require("oxygen")),
            };
        }
    }

    if (const auto guidance = phenotype.get("matrix_response"))
    {
        const auto strength = guidance.require("strength").as_double();
        if (strength < 0 || strength > 1)
            throw std::invalid_argument("Contact guidance strength must be between zero and one");
        p.matrix_guidance = strength;
    }
}
}
