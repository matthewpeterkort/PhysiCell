#include "cell_config.h"
#include "simulation/field/host/microenvironment.h"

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

BioFVM::extrusion_parameters read_extrusion(Config_Node node)
{
    for (const auto& [key, value] : node.members())
        if (key != "initiation_per_min" && key != "pressure_half" && key != "hill" && key != "stroke_um" &&
            key != "speed_um_per_min")
            throw std::invalid_argument("Unknown extrusion setting " + key);
    const auto rate = node.require("initiation_per_min");
    return {rate.as_double() == 0 ? BioFVM::real(0) : positive(rate, "extrusion initiation_per_min"),
            positive(node.require("pressure_half"), "extrusion pressure_half"),
            positive(node.require("hill"), "extrusion hill"),
            positive(node.require("stroke_um"), "extrusion stroke_um"),
            positive(node.require("speed_um_per_min"), "extrusion speed_um_per_min")};
}

BioFVM::plate_parameters read_attachment(Config_Node node)
{
    if (node.members().empty()) return {};
    for (const auto& [key, value] : node.members())
        if (key != "initial_gap_um" && key != "settling_um_per_min" && key != "initially_attached" &&
            key != "attachment_per_min" && key != "detachment_per_min" && key != "division" && key != "death" &&
            key != "vertical_mobility" && key != "extrusion")
            throw std::invalid_argument("Unknown plate_attachment setting " + key);
    const auto amount = [&](const char* key) {
        const double value = node.require(key).as_double();
        if (!std::isfinite(value) || value < 0 || value > BioFVM::largest_real || (value && !std::isnormal(BioFVM::real(value))))
            throw std::invalid_argument(std::string("Invalid plate_attachment ") + key);
        return BioFVM::real(value);
    };
    const auto release = [&](const char* key, std::string_view other) {
        const std::string_view policy = node.require(key).as_string();
        if (policy != other && policy != "release")
            throw std::invalid_argument(std::string("Invalid plate_attachment policy for ") + key);
        return policy == "release";
    };
    BioFVM::plate_parameters p{amount("initial_gap_um"), amount("settling_um_per_min"), amount("attachment_per_min"),
                              amount("detachment_per_min"), true, node.require("initially_attached").as_bool(),
                              release("division", "inherit"), release("death", "retain")};
    if (node.get("vertical_mobility"))
    {
        p.vertical = true;
        p.vertical_mobility = amount("vertical_mobility");
    }
    if (const auto block = node.get("extrusion"))
    {
        if (!p.vertical) throw std::invalid_argument("Extrusion requires vertical_mobility");
        p.extrusion = read_extrusion(block);
    }
    if ((p.initial_gap_um > 0 && p.initially_attached) || !std::isfinite(p.attachment_per_min + p.detachment_per_min))
        throw std::invalid_argument("Invalid plate_attachment gap or sum of rates");
    return p;
}

BioFVM::spreading_parameters read_spreading(Config_Node node)
{
    if (node.members().empty()) return {};
    for (const auto& [key, value] : node.members())
        if (key != "initial_area_um2" && key != "target_area_um2" && key != "relaxation_min" &&
            key != "minimum_height_um" && key != "maximum_height_um" && key != "division" &&
            key != "detachment" && key != "traction")
            throw std::invalid_argument("Unknown spreading setting " + key);
    BioFVM::spreading_parameters p;
    p.initial_area = positive(node.require("initial_area_um2"), "initial_area_um2");
    p.target_area = positive(node.require("target_area_um2"), "target_area_um2");
    p.relaxation_min = positive(node.require("relaxation_min"), "relaxation_min");
    p.minimum_height = positive(node.require("minimum_height_um"), "minimum_height_um");
    p.maximum_height = positive(node.require("maximum_height_um"), "maximum_height_um");
    const std::string_view division = node.require("division").as_string();
    const std::string_view detachment = node.require("detachment").as_string();
    p.round_on_division = division == "round";
    p.round_on_release = detachment == "round";
    if (p.minimum_height > p.maximum_height || (!p.round_on_division && division != "split") ||
        (!p.round_on_release && detachment != "relax"))
        throw std::invalid_argument("Invalid spreading height, division or detachment policy");
    if (const auto traction = node.get("traction"))
    {
        for (const auto& [key, value] : traction.members())
            if (key != "cell_modulus_kPa" && key != "contractile_strain" && key != "ligand_half_per_um2" &&
                key != "initial_pN" && key != "relaxation_min")
                throw std::invalid_argument("Unknown traction setting " + key);
        const auto nonnegative = [&](const char* key) {
            const auto x = traction.require(key);
            return x.as_double() == 0 ? BioFVM::real(0) : positive(x, key);
        };
        p.cell_modulus_kPa = positive(traction.require("cell_modulus_kPa"), "cell_modulus_kPa");
        p.ligand_half_per_um2 = positive(traction.require("ligand_half_per_um2"), "ligand_half_per_um2");
        p.contractile_strain = nonnegative("contractile_strain");
        const auto initial = traction.require("initial_pN");
        if (std::string_view(initial.as_string()) == "equilibrium")
            p.initial_traction = BioFVM::initial_traction_mode::equilibrium;
        else
            p.initial_force = nonnegative("initial_pN");
        p.traction_min = positive(traction.require("relaxation_min"), "traction relaxation_min");
    }
    return p;
}

BioFVM::response_curve curve(Config_Node node)
{
    return {positive(node.require("half_response"), "half_response"), positive(node.get("power"), "power", 1)};
}
}

void configure_cell_biology(Cell_Definition& cell, Config_Node phenotype, const BioFVM::Microenvironment& field)
{
    auto& p = cell.phenotype;
    if (const auto plate = phenotype.get("plate_attachment"))
    {
        const auto previous = p.plate.spreading;
        p.plate = read_attachment(plate);
        if (p.plate.enabled) p.plate.spreading = previous;
    }
    if (const auto spreading = phenotype.get("spreading"))
        p.plate.spreading = read_spreading(spreading);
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
