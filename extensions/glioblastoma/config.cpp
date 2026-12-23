#include "model.h"

#include "extensions/model.h"

#include "simulation/cell/model/cell_definitions.h"
#include "simulation/cell/model/standard_models.h"
#include "simulation/field/host/microenvironment.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace BioFVM::extensions::glioblastoma
{
using PhysiCell::Cell_Definitions;
using PhysiCell::Config_Node;
using PhysiCell::Custom_Cell_Data;
using PhysiCell::standard_models;

namespace
{
real nonnegative(double value, std::string_view key)
{
    const auto result = static_cast<real>(value);
    if (value < 0 || !std::isfinite(result))
        throw std::invalid_argument("Glioblastoma " + std::string(key) + " must be finite and nonnegative");
    return result;
}

real parameter(Config_Node node, std::string_view key)
{
    return nonnegative(node.require(key).as_double(), key);
}

unsigned int cell_type(Config_Node node, const Cell_Definitions& definitions)
{
    const std::string name = node.as_string();
    const auto match = std::find_if(definitions.ordered.begin(), definitions.ordered.end(),
        [&](const auto& type) { return type->name == name; });
    if (match == definitions.ordered.end())
        throw std::invalid_argument("Unknown glioblastoma cell type " + name);
    return std::distance(definitions.ordered.begin(), match);
}

unsigned int substrate(Config_Node node, const BioFVM::Microenvironment& field)
{
    const std::string name = node.as_string();
    const auto index = field.find_density_index(name);
    if (index < 0)
        throw std::invalid_argument("Unknown glioblastoma substrate " + name);
    return index;
}

unsigned int scalar(Config_Node node, const Custom_Cell_Data& data)
{
    const std::string name = node.as_string();
    const auto index = data.find_variable_index(name);
    if (index < 0)
        throw std::invalid_argument("Missing glioblastoma tumor scalar " + name);
    if (data.scalar_metadata(index).conserved_quantity)
        throw std::invalid_argument("Glioblastoma tumor scalar must be inherited without splitting: " + name);
    return index;
}
}

Model Model::configure(const Inputs& inputs, Requirements& needs)
{
    const auto& [node, definitions, field] = inputs;
    Model model;
    auto& tumor = model.tumor;
    const auto config = node.require("tumor");
    tumor.type = cell_type(config.require("type"), definitions);
    const auto& definition = *definitions.ordered[tumor.type];
    tumor.oxygen = substrate(config.require("oxygen"), field);
    tumor.stimulant = substrate(config.require("stimulant"), field);
    if (tumor.oxygen == tumor.stimulant)
        throw std::invalid_argument("Glioblastoma oxygen and stimulant must be distinct substrates");
    tumor.oncoprotein = scalar(config.require("oncoprotein"), definition.custom_data);
    const auto& death = definition.phenotype.death;
    const auto death_model = [&](int code) -> unsigned int {
        for (std::size_t index = 0; index < death.rates.size(); ++index)
            if (death.model(index).code == code)
                return index;
        throw std::invalid_argument("Glioblastoma requires standard apoptosis and necrosis");
    };
    tumor.apoptosis = death_model(standard_models().apoptosis.code);
    tumor.necrosis = death_model(standard_models().necrosis.code);
    tumor.oncoprotein_default = nonnegative(definition.custom_data[tumor.oncoprotein], "oncoprotein");
    tumor.proliferation_threshold = parameter(config, "proliferation_threshold");
    tumor.proliferation_saturation = parameter(config, "proliferation_saturation");
    tumor.necrosis_threshold = parameter(config, "necrosis_threshold");
    tumor.necrosis_max = parameter(config, "necrosis_max");
    tumor.necrosis_rate = parameter(config, "necrosis_rate");
    tumor.deterministic_necrosis = config.get("deterministic_necrosis").as_bool();
    tumor.secretion = nonnegative(config.get("stimulant_secretion").as_double(10), "stimulant_secretion");
    const std::string_view exchange = config.get("exchange_after_kill").as_string("immediate");
    if (exchange != "immediate" && exchange != "phenotype_refresh")
        throw std::invalid_argument("Glioblastoma exchange_after_kill must be immediate or phenotype_refresh");
    tumor.defer_exchange_after_kill = exchange == "phenotype_refresh";
    tumor.break_distance = parameter(node, "break_distance");
    if (tumor.proliferation_threshold >= tumor.proliferation_saturation ||
        tumor.necrosis_max >= tumor.necrosis_threshold || tumor.break_distance == 0)
        throw std::invalid_argument("Invalid glioblastoma oxygen range or spring break distance");

    needs.own_contacts(16);
    needs.can_die.at(tumor.apoptosis) = true;
    needs.write_death_rate(tumor.necrosis);
    needs.write_secretion(tumor.stimulant);
    needs.nuclear_target = true;

    const auto cars = node.require("car_t_cells").items();
    if (cars.empty())
        throw std::invalid_argument("Glioblastoma requires at least one CAR T-cell type");
    model.cars.resize(definitions.ordered.size());
    for (const auto car : cars)
    {
        const auto type = cell_type(car.require("type"), definitions);
        auto& parameters = model.cars[type];
        if (type == tumor.type || parameters.antigen >= 0)
            throw std::invalid_argument("Glioblastoma CAR T-cell types must be distinct from each other and the tumor");
        needs.deferred_motility.push_back(type);
        parameters.antigen = scalar(car.require("antigen"), definition.custom_data);
        parameters.antigen_default = nonnegative(definition.custom_data[parameters.antigen], "antigen");
        parameters.threshold = parameter(car, "antigen_threshold");
        parameters.saturation = parameter(car, "antigen_saturation");
        parameters.min_distance = parameter(car, "min_attachment_distance");
        parameters.max_distance = parameter(car, "max_attachment_distance");
        parameters.attach_rate = parameter(car, "attachment_rate");
        parameters.kill_rate = parameter(car, "kill_rate");
        parameters.lifetime = parameter(car, "attachment_lifetime");
        if (const auto limit = car.get("max_motile_occupancy"))
        {
            const auto count = limit.as_int();
            if (count <= 0)
                throw std::invalid_argument("Glioblastoma max_motile_occupancy must be positive");
            parameters.max_motile_occupancy = count;
        }
        const std::string_view directions = car.get("direction_distribution").as_string("uniform_sphere");
        if (directions == "uniform_polar_angle")
            parameters.directions = BioFVM::direction_distribution::uniform_polar_angle;
        else if (directions != "uniform_sphere")
            throw std::invalid_argument("Glioblastoma direction_distribution must be uniform_sphere or uniform_polar_angle");
        if (parameters.threshold >= parameters.saturation || parameters.min_distance >= parameters.max_distance ||
            parameters.lifetime == 0)
            throw std::invalid_argument("Invalid glioblastoma antigen range, attachment range or lifetime");
        const auto& immune = *definitions.ordered[type];
        const auto& motility = immune.phenotype.motility;
        if (!motility.is_motile || immune.behavior.motility_bias != PhysiCell::Motility_Bias::single ||
            motility.chemotaxis_index != static_cast<int>(tumor.stimulant) || motility.chemotaxis_direction != 1)
            throw std::invalid_argument("Glioblastoma CAR T-cell types must chemotax toward the stimulant");
    }
    return model;
}
}
