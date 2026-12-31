#include "io/input/model_fields.h"
#include "cell_config.h"
#include "physicell_api/cell_generated.h"
#include "physicell_api/well_generated.h"
#include "simulation/field/host/microenvironment.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace PhysiCell
{
namespace
{
unsigned int substrate_index(const BioFVM::Microenvironment& field, const std::string& name)
{
    const auto index = field.find_density_index(name);
    if (index < 0)
        throw std::invalid_argument("Unknown biology substrate " + name);
    return static_cast<unsigned int>(index);
}

BioFVM::real positive(double value, const char* name)
{
    if (value <= 0 || value > BioFVM::largest_real || !std::isnormal(BioFVM::real(value)))
        throw std::invalid_argument(std::string(name) + " must be positive in the selected precision");
    return value;
}

BioFVM::extrusion_parameters read_extrusion(const physicell_api::LiveExtrusionT& node)
{
    const auto rate = required(node.initiation_per_min, "initiation_per_min");
    return {rate == 0 ? BioFVM::real(0) : positive(rate, "extrusion initiation_per_min"),
            positive(required(node.pressure_half, "pressure_half"), "extrusion pressure_half"),
            positive(required(node.hill, "hill"), "extrusion hill"),
            positive(required(node.stroke_um, "stroke_um"), "extrusion stroke_um"),
            positive(required(node.speed_um_per_min, "speed_um_per_min"), "extrusion speed_um_per_min")};
}

BioFVM::plate_parameters read_attachment(const physicell_api::PlateAttachmentT& node)
{
    if (!node.initial_gap_um && !node.initially_attached && !node.settling_um_per_min &&
        !node.attachment_per_min && !node.detachment_per_min && !node.has_division() &&
        !node.has_death() && !node.vertical_mobility && !node.extrusion) return {};

    const auto amount = [](std::optional<double> input, const char* key) {
        const double value = required(input, key);
        if (!std::isfinite(value) || value < 0 || value > BioFVM::largest_real || (value && !std::isnormal(BioFVM::real(value))))
            throw std::invalid_argument(std::string("Invalid plate_attachment ") + key);
        return BioFVM::real(value);
    };
    const auto release = [](const std::string& input, const char* key, std::string_view other) {
        const std::string_view policy = required(input, key);
        if (policy != other && policy != "release")
            throw std::invalid_argument(std::string("Invalid plate_attachment policy for ") + key);
        return policy == "release";
    };
    BioFVM::plate_parameters p{amount(node.initial_gap_um, "initial_gap_um"), amount(node.settling_um_per_min, "settling_um_per_min"), amount(node.attachment_per_min, "attachment_per_min"),
                              amount(node.detachment_per_min, "detachment_per_min"), true, required(node.initially_attached, "initially_attached"),
                              release(node.division, "division", "inherit"), release(node.death, "death", "retain")};
    if (node.vertical_mobility)
    {
        p.vertical = true;
        p.vertical_mobility = amount(node.vertical_mobility, "vertical_mobility");
    }
    if (const auto& block = node.extrusion)
    {
        if (!p.vertical) throw std::invalid_argument("Extrusion requires vertical_mobility");
        p.extrusion = read_extrusion(*block);
    }
    if ((p.initial_gap_um > 0 && p.initially_attached) || !std::isfinite(p.attachment_per_min + p.detachment_per_min))
        throw std::invalid_argument("Invalid plate_attachment gap or sum of rates");
    return p;
}

BioFVM::spreading_parameters read_spreading(const physicell_api::CellSpreadingT& node)
{
    if (!node.initial_area_um2 && !node.target_area_um2 && !node.relaxation_min &&
        !node.minimum_height_um && !node.maximum_height_um && !node.has_division() &&
        !node.has_detachment() && !node.traction) return {};

    BioFVM::spreading_parameters p;
    p.initial_area = positive(required(node.initial_area_um2, "initial_area_um2"), "initial_area_um2");
    p.target_area = positive(required(node.target_area_um2, "target_area_um2"), "target_area_um2");
    p.relaxation_min = positive(required(node.relaxation_min, "relaxation_min"), "relaxation_min");
    p.minimum_height = positive(required(node.minimum_height_um, "minimum_height_um"), "minimum_height_um");
    p.maximum_height = positive(required(node.maximum_height_um, "maximum_height_um"), "maximum_height_um");
    const std::string_view division = required(node.division, "division");
    const std::string_view detachment = required(node.detachment, "detachment");
    if (division == "round") p.division = BioFVM::footprint_division::round;
    else if (division == "bisect") p.division = BioFVM::footprint_division::bisect;
    else if (division != "split") throw std::invalid_argument("Invalid spreading division policy");
    p.round_on_release = detachment == "round";
    if (p.minimum_height > p.maximum_height || (!p.round_on_release && detachment != "relax"))
        throw std::invalid_argument("Invalid spreading height or detachment policy");
    if (const auto& traction = node.traction)
    {
        const auto nonnegative = [](std::optional<double> input, const char* key) {
            const auto x = required(input, key);
            return x == 0 ? BioFVM::real(0) : positive(x, key);
        };
        p.cell_modulus_kPa = positive(required(traction->cell_modulus_kpa, "cell_modulus_kpa"), "cell_modulus_kpa");
        p.ligand_half_per_um2 = positive(required(traction->ligand_half_per_um2, "ligand_half_per_um2"), "ligand_half_per_um2");
        p.contractile_strain = nonnegative(traction->contractile_strain, "contractile_strain");
        if (const auto& turnover = traction->turnover)
        {
            auto& rates = p.turnover;
            rates.assembly_per_min = nonnegative(turnover->assembly_per_min, "assembly_per_min");
            rates.disassembly_per_min = nonnegative(turnover->disassembly_per_min, "disassembly_per_min");
            const auto total = rates.assembly_per_min + rates.disassembly_per_min;
            if (!std::isfinite(total) || total == 0)
                throw std::invalid_argument("Fiber turnover requires a positive finite sum of rates");
            if (required(turnover->resting_fraction, "resting_fraction") > 1)
                throw std::invalid_argument("resting_fraction must be between 0 and 1");
            rates.resting_fraction = nonnegative(turnover->resting_fraction, "resting_fraction");
            rates.initially_assembled = required(turnover->initially_assembled, "initially_assembled");
        }
        const bool equilibrium = traction->initial_equilibrium.value_or(false);
        if (equilibrium == traction->initial_pn.has_value())
            throw std::invalid_argument("Traction requires exactly one of initial_pn or initial_equilibrium: true");
        if (equilibrium)
            p.initial_traction = BioFVM::initial_traction_mode::equilibrium;
        else
            p.initial_force = nonnegative(traction->initial_pn, "initial_pn");
        p.traction_min = positive(required(traction->relaxation_min, "relaxation_min"), "traction relaxation_min");
    }
    return p;
}

BioFVM::response_curve curve(const auto& node)
{
    return {positive(required(node.half_response, "half_response"), "half_response"), positive(node.power.value_or(1), "power")};
}
}

void configure_cell_biology(Cell_Definition& cell, const physicell_api::CellTraitsT& phenotype, const BioFVM::Microenvironment& field)
{
    auto& p = cell.phenotype;
    if (const auto& plate = phenotype.plate_attachment)
    {
        const auto previous = p.plate.spreading;
        p.plate = read_attachment(*plate);
        if (p.plate.enabled) p.plate.spreading = previous;
    }
    if (const auto& spreading = phenotype.spreading)
        p.plate.spreading = read_spreading(*spreading);
    if (const auto& growth = phenotype.growth)
    {
        p.growth = {};
        if (const auto& nutrient = growth->nutrient)
        {
            p.growth.nutrient = curve(*nutrient);
            p.growth.input = substrate_index(field, required(nutrient->substrate, "substrate"));
            const auto source = nutrient->has_source() ? std::string_view(nutrient->source) : "concentration";
            if (source == "uptake")
                p.growth.source = BioFVM::supply_source::uptake;
            else if (source == "concentration")
                p.growth.source = BioFVM::supply_source::concentration;
            else
                throw std::invalid_argument("Growth nutrient source must be concentration or uptake");
        }
        if (const auto& crowding = growth->crowding)
        {
            p.growth.crowding = curve(*crowding);
        }
        if (const auto& biomass = growth->biomass)
        {
            p.growth.biomass = curve(*biomass);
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

    if (const auto& adaptation = phenotype.adaptation)
    {
        if (!adaptation->threshold && !adaptation->induction_time && !adaptation->recovery_time &&
            !adaptation->initial && !adaptation->has_oxygen())
            p.hypoxia = {};
        else
        {
            const auto initial = adaptation->initial.value_or(0);
            if (initial < 0 || initial > 1)
                throw std::invalid_argument("Initial hypoxia memory must be between zero and one");
            p.hypoxia = {
                .threshold = positive(required(adaptation->threshold, "threshold"), "threshold"),
                .induction_time = positive(required(adaptation->induction_time, "induction_time"), "induction_time"),
                .recovery_time = positive(required(adaptation->recovery_time, "recovery_time"), "recovery_time"),
                .initial = static_cast<BioFVM::real>(initial),
                .substrate = substrate_index(field, required(adaptation->oxygen, "oxygen")),
            };
        }
    }

    if (const auto& guidance = phenotype.matrix_response)
    {
        const auto strength = required(guidance->strength, "strength");
        if (strength < 0 || strength > 1)
            throw std::invalid_argument("Contact guidance strength must be between zero and one");
        p.matrix_guidance = strength;
    }
}
}
