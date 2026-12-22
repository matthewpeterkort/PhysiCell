#include "well_fluid.h"
#include "yaml_config.h"
#include "engine/run_settings.h"
#include "field/microenvironment.h"
#include "field/liquid_delivery.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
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
std::vector<double> delivery_shares(Config_Node mask, double amount, const BioFVM::fluid_program& program,
                                    std::size_t count)
{
    if (!mask) return {};
    const auto values = mask.items();
    if (!(amount > 0) || values.size() != count)
        throw std::invalid_argument("well_fluid mask needs a positive volume and one entry per voxel");
    std::vector<double> shares(count);
    double total{}, correction{};
    for (std::size_t i = 0; i < count; ++i)
    {
        const double weight = values[i].as_double();
        if (weight < 0) throw std::invalid_argument("Negative well_fluid mask weight");
        shares[i] = weight * program.share(i, count);
        const auto term = shares[i] - correction;
        const auto sum = total + term;
        correction = (sum - total) - term;
        total = sum;
    }
    if (!std::isfinite(total) || !(total > 0))
        throw std::invalid_argument("well_fluid mask must cover wet voxels");
    for (auto& value : shares) value /= total;
    return shares;
}

void configure_flow(Config_Node links, BioFVM::fluid_program& program, std::size_t count)
{
    struct region
    {
        double outgoing{}, incoming{};
        std::vector<BioFVM::liquid_inlet> inlets;
    };
    std::map<unsigned int, region> regions;
    for (const auto link : links.items())
    {
        check_keys(link, {"from_voxel", "to_voxel", "flux_um3_per_min"});
        const auto source = link.require("from_voxel").as_size();
        const auto target = link.require("to_voxel").as_size();
        const auto flux = link.require("flux_um3_per_min").as_double();
        if (source >= count || target >= count || source == target || !(flux > 0) ||
            program.share(source, count) == 0 || program.share(target, count) == 0)
            throw std::invalid_argument("A well circulation link requires positive flux between distinct wet voxels");
        auto& receiver = regions[static_cast<unsigned int>(target)];
        receiver.incoming += flux;
        receiver.inlets.push_back({static_cast<unsigned int>(source), flux});
        regions[static_cast<unsigned int>(source)].outgoing += flux;
    }
    for (auto& [voxel, region] : regions)
    {
        const double rate = region.incoming / (program.initial_ml * 1e12 * program.share(voxel, count));
        if (!std::isfinite(rate) || !(rate > 0) ||
            std::abs(region.incoming - region.outgoing) > region.incoming * 1e-12)
            throw std::invalid_argument("Well circulation must balance incoming and outgoing flux at every voxel");
        const auto start = program.inlets.size();
        for (const auto& inlet : region.inlets)
            program.inlets.push_back({inlet.source, inlet.fraction / region.incoming});
        program.regions.push_back({voxel, start, program.inlets.size(), rate});
    }
}
}

void configure_well_fluid(Config_Node node, BioFVM::Microenvironment& field, const PhysiCell_Settings& settings)
{
    if (!node) return;
    check_keys(node, {"initial_ml", "events", "layers", "surface_gases", "circulation"});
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
    configure_flow(node.get("circulation"), program, mesh.voxel_count());
    const double dt = settings.time_steps.diffusion;
    double current = amount;
    for (const auto row : node.require("events").items())
    {
        check_keys(row, {"time", "withdraw_ml", "evaporate_ml", "add_ml", "fresh_mM", "return_sample",
                         "withdrawal_mask", "addition_mask", "evaporation_mask", "duration_min"});
        const double time = row.require("time").as_double();
        const auto step = std::round(time / dt);
        if (time < 0 || time > settings.max_time || !std::isfinite(step) || std::abs(time / dt - step) > 1e-7 ||
            (!program.events.empty() && step <= program.events.back().step))
            throw std::invalid_argument("well_fluid events require ordered, distinct diffusion boundaries");
        BioFVM::liquid_event event{step, row.require("withdraw_ml").as_double(), row.require("evaporate_ml").as_double(),
                                   row.require("add_ml").as_double(), row.get("return_sample").as_bool(), {}};
        const auto duration = row.get("duration_min").as_double();
        const double ticks = duration ? std::round(duration / dt) : 1;
        if (!(ticks >= 1) || ticks > std::numeric_limits<unsigned int>::max() ||
            (duration && std::abs(duration / dt - ticks) > 1e-7) ||
            (step + ticks - 1) * dt > settings.max_time + 1e-7 * dt)
            throw std::invalid_argument("well_fluid duration must cover whole steps within the run");
        if (row.get("withdrawal_mask") || row.get("addition_mask") || row.get("evaporation_mask"))
        {
            program.ports.push_back({
                delivery_shares(row.get("withdrawal_mask"), event.withdraw_ml, program, mesh.voxel_count()),
                delivery_shares(row.get("addition_mask"), event.add_ml, program, mesh.voxel_count()),
                delivery_shares(row.get("evaporation_mask"), event.evaporate_ml, program, mesh.voxel_count())});
            event.ports = program.ports.size();
        }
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
        event.withdraw_ml /= ticks;
        event.add_ml /= ticks;
        event.evaporate_ml /= ticks;
        for (unsigned int tick = 0; tick < static_cast<unsigned int>(ticks); ++tick)
        {
            event.step = step + tick;
            const auto transfer = BioFVM::fluid_transfer::prepare(current, event);
            if (event.ports)
                (void)BioFVM::liquid_delivery(program, mesh.voxel_count(), event, transfer);
            current = transfer.after_ml;
            if (!std::isnormal(BioFVM::real(current * 1e12 / mesh.voxel_count())) ||
                !std::isnormal(BioFVM::real(amount / current)) ||
                !std::isfinite(BioFVM::real(transfer.retained_scale)))
                throw std::invalid_argument("well_fluid fill exceeds selected precision");
            program.events.push_back(event);
        }
    }
}
}
