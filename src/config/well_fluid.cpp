#include "well_fluid.h"
#include "yaml_config.h"
#include "engine/run_settings.h"
#include "field/microenvironment.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace PhysiCell
{
namespace
{
double concentration_units(std::string_view units)
{
    if (units == "mM") return 1;
    if (units == "uM" || units == "µM" || units == "μM") return 1e3;
    if (units == "nM") return 1e6;
    throw std::invalid_argument("well_fluid requires mM, uM or nM substrates");
}

void check_keys(Config_Node node, std::initializer_list<std::string_view> keys)
{
    for (const auto& [key, value] : node.members())
        if (std::find(keys.begin(), keys.end(), key) == keys.end())
            throw std::invalid_argument("Unknown well_fluid setting " + key);
}
}

void configure_well_fluid(Config_Node node, BioFVM::Microenvironment& field, const PhysiCell_Settings& settings)
{
    if (!node) return;
    check_keys(node, {"initial_ml", "events", "layers", "surface_gases"});
    if (!field.options.simulate_2D || !field.options.medium_schedule.empty() ||
        !field.options.fixed_faces.empty() || settings.time_units != "min" ||
        (settings.space_units != "micron" && settings.space_units != "um" && settings.space_units != "µm"))
        throw std::invalid_argument("well_fluid requires a planar well in minutes and microns without other medium sources");
    auto& program = field.options.fluid;
    const auto& mesh = field.mesh;
    const auto amount = node.require("initial_ml").as_double();
    const double volume = mesh.dV * mesh.voxel_count() / 1e12;
    if (!(amount > 0) || !std::isfinite(amount) || std::abs(volume - amount) > amount * 1e-8)
        throw std::invalid_argument("well_fluid initial_ml disagrees with grid capacity");
    program.initial_ml = amount;
    program.area_um2 = mesh.dx * mesh.dy * mesh.x_coordinates.size() * mesh.y_coordinates.size();
    for (const auto& units : field.density_units)
        program.field_units_per_mM.push_back(concentration_units(units));
    if (mesh.z_coordinates.size() != program.layers)
        throw std::invalid_argument("well_fluid layer count differs from the mesh");
    for (const auto entry : node.get("surface_gases").items())
    {
        check_keys(entry, {"substrate", "velocity_um_per_min", "equilibrium_mM"});
        const auto field_id = field.find_density_index(entry.require("substrate").as_string());
        if (field_id < 0 || std::any_of(program.gases.begin(), program.gases.end(),
            [field_id](const auto& item) { return item.substrate == static_cast<unsigned int>(field_id); }))
            throw std::invalid_argument("Unknown or duplicate well_fluid gas field");
        const auto speed = entry.require("velocity_um_per_min").as_double();
        const auto target = entry.require("equilibrium_mM").as_double() * program.field_units_per_mM[field_id];
        if (speed < 0 || !std::isfinite(speed) || !std::isfinite(target) || target < 0 || target > BioFVM::largest_real ||
            (target && !std::isnormal(BioFVM::real(target))))
            throw std::invalid_argument("Invalid well_fluid gas velocity or equilibrium");
        program.gases.push_back({static_cast<unsigned int>(field_id), BioFVM::real(target), speed});
    }
    const double dt = settings.time_steps.diffusion;
    double current = amount;
    for (const auto row : node.require("events").items())
    {
        check_keys(row, {"time", "withdraw_ml", "evaporate_ml", "add_ml", "fresh_mM", "return_sample"});
        const double time = row.require("time").as_double();
        const auto step = std::round(time / dt);
        if (time < 0 || time > settings.max_time || !std::isfinite(step) || std::abs(time / dt - step) > 1e-7 ||
            (!program.events.empty() && step <= program.events.back().step))
            throw std::invalid_argument("well_fluid events require ordered, distinct diffusion boundaries");
        BioFVM::liquid_event event{step, row.require("withdraw_ml").as_double(), row.require("evaporate_ml").as_double(),
                                   row.require("add_ml").as_double(), row.get("return_sample").as_bool(), {}};
        const auto transfer = BioFVM::fluid_transfer::prepare(current, event);
        const auto mixture = row.require("fresh_mM").members();
        event.incoming.resize(field.number_of_densities());
        if (mixture.size() != (event.add_ml > 0 ? event.incoming.size() : 0))
            throw std::invalid_argument("well_fluid fresh_mM must specify all and only added substrates");
        for (const auto& [name, value] : mixture)
        {
            const auto index = field.find_density_index(name);
            if (index < 0) throw std::invalid_argument("Unknown well_fluid substrate " + name);
            const auto c = value.as_double() * program.field_units_per_mM[index];
            if (c < 0 || !std::isfinite(c) || c > BioFVM::largest_real || (c && !std::isnormal(BioFVM::real(c))))
                throw std::invalid_argument("Invalid well_fluid incoming concentration");
            event.incoming[index] = BioFVM::real(c);
        }
        current = transfer.after_ml;
        if (!std::isnormal(BioFVM::real(current * 1e12 / mesh.voxel_count())) ||
            !std::isnormal(BioFVM::real(amount / current)) ||
            !std::isfinite(BioFVM::real(transfer.retained_scale)))
            throw std::invalid_argument("well_fluid fill exceeds selected precision");
        program.events.push_back(std::move(event));
    }
}
}
