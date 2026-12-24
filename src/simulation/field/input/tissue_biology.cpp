#include "tissue_biology.h"
#include "well_fluid.h"
#include "io/input/yaml_config.h"
#include "simulation/run/run_settings.h"
#include "simulation/field/host/microenvironment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace PhysiCell
{
namespace
{
template<std::size_t N, class Read>
void read_csv(Config_Node config, const char* header, const auto& before_read, Read read)
{
    const std::filesystem::path path = config.require("geometry").as_string();
    before_read(path);
    std::ifstream stream(path);
    std::string line;
    auto next_line = [&] {
        if (!std::getline(stream, line))
            return false;
        if (line.ends_with('\r'))
            line.pop_back();
        return true;
    };
    if (!next_line() || line != header)
        throw std::invalid_argument("Expected CSV header " + std::string(header) + " in " + path.string());
    for (std::size_t row = 2; next_line(); ++row)
    {
        std::istringstream record(line);
        std::array<double, N> values{};
        char delimiter;
        for (std::size_t i = 0; i < N; ++i)
            if ((i && (!(record >> delimiter) || delimiter != ',')) ||
                !(record >> values[i]) || !std::isfinite(values[i]))
                throw std::invalid_argument("Invalid CSV row " + std::to_string(row) + " in " + path.string());
        if (!(record >> std::ws).eof())
            throw std::invalid_argument("Extra CSV columns in " + path.string());
        read(values);
    }
    if (!stream.eof())
        throw std::runtime_error("Could not read " + path.string());
}

void load_fibers(Config_Node config, BioFVM::Microenvironment& field, const auto& before_read)
{
    const auto& mesh = field.mesh;
    auto& fibers = field.options.fibers;
    fibers.resize(mesh.voxel_count());
    std::vector<bool> filled(fibers.size());
    read_csv<7>(config, "x,y,z,ux,uy,uz,alignment", before_read, [&](const auto& row) {
        const auto [x, y, z, ux, uy, uz, alignment] = row;
        if (!mesh.is_position_valid(x, y, z) || alignment < 0 || alignment > 1 ||
            (field.options.simulate_2D && uz != 0))
            throw std::invalid_argument("Invalid fiber position, alignment or planar orientation");
        const auto index = mesh.nearest_voxel_index(x, y, z);
        const auto center = mesh.voxel_center(index);
        if (filled[index] || std::abs(x - center[0]) > mesh.dx * 1e-6 ||
            std::abs(y - center[1]) > mesh.dy * 1e-6 || std::abs(z - center[2]) > mesh.dz * 1e-6)
            throw std::invalid_argument("Fiber rows must identify unique voxel centers");
        const auto norm = std::hypot(ux, uy, uz);
        if (alignment && (!(norm > 0) || !std::isfinite(norm)))
            throw std::invalid_argument("An aligned fiber requires a nonzero axis");
        filled[index] = true;
        auto& fiber = fibers[index];
        fiber.alignment = alignment;
        if (alignment)
        {
            fiber.axis[0] = ux / norm;
            fiber.axis[1] = uy / norm;
            fiber.axis[2] = uz / norm;
        }
    });
}

BioFVM::coating_disk read_coating(Config_Node node)
{
    if (!node) return {};
    for (const auto& [key, value] : node.members())
        if (key != "center_x_um" && key != "center_y_um" && key != "radius_um" && key != "exterior_fraction")
            throw std::invalid_argument("Unknown coating_disk setting " + key);
    const auto x = node.require("center_x_um").as_double();
    const auto y = node.require("center_y_um").as_double();
    const auto radius = node.require("radius_um").as_double();
    const auto exterior = node.require("exterior_fraction").as_double();
    if (!std::isfinite(x) || !std::isfinite(y) || !(radius > 0) || radius > BioFVM::largest_real ||
        !std::isnormal(BioFVM::real(radius)) || !(exterior >= 0 && exterior <= 1) ||
        (exterior && !std::isnormal(BioFVM::real(exterior))))
        throw std::invalid_argument("Invalid coating_disk center, radius or exterior_fraction");
    return {x, y, radius, BioFVM::real(exterior)};
}

std::vector<BioFVM::plate_wash> read_washes(Config_Node schedule, const BioFVM::Microenvironment& field,
                                                const PhysiCell_Settings& settings)
{
    std::vector<BioFVM::plate_wash> result;
    const double dt = settings.time_steps.diffusion;
    const auto& changes = field.options.medium_schedule;
    for (const auto row : schedule.items())
    {
        for (const auto& [key, value] : row.members())
            if (key != "time" && key != "remove_attached" && key != "remove_unbound" && key != "remove_suspended")
                throw std::invalid_argument("Unknown plate_washes setting " + key);
        const auto time = row.require("time").as_double();
        const auto step = std::round(time / dt);
        if (!settings.track_lineage || !std::isfinite(step) || time < 0 || time > settings.max_time ||
            std::abs(time / dt - step) > 1e-7 || (!result.empty() && step <= result.back().step))
            throw std::invalid_argument("Plate washes require track_lineage and distinct, ordered diffusion boundaries");
        const auto first = std::lower_bound(changes.begin(), changes.end(), step,
            [](const auto& change, double t) { return change.step < t; });
        const auto last = std::find_if(first, changes.end(), [step](const auto& change) { return change.step != step; });
        const auto& fluid = field.options.fluid;
        if (fluid.enabled())
        {
            if (std::none_of(fluid.events.begin(), fluid.events.end(), [step](const auto& e) {
                return e.step == step && e.withdraw_ml > 0;
            })) throw std::invalid_argument("Plate wash requires a physical well_fluid withdrawal");
        }
        else if (first == last || std::size_t(last - first) != field.number_of_densities() ||
            first->action == BioFVM::Medium_Action::evaporate || !(first->fraction > 0) ||
            std::any_of(first, last, [&](const auto& change) {
                return change.action != first->action || change.fraction != first->fraction;
            }))
            throw std::invalid_argument("Plate wash requires a single positive withdrawal across all substrates");
        const auto probability = [&](const char* name) {
            const auto x = row.require(name).as_double();
            if (!std::isfinite(x) || x < 0 || x > 1)
                throw std::invalid_argument(std::string("Invalid plate wash probability ") + name);
            return BioFVM::real(x);
        };
        result.push_back({step, probability("remove_suspended"), probability("remove_unbound"), probability("remove_attached")});
    }
    return result;
}

BioFVM::Vascular_Supply read_vascular_supply(Config_Node config, const BioFVM::Microenvironment& field,
                                             const auto& before_read)
{
    const auto& mesh = field.mesh;
    BioFVM::Vascular_Supply supply;
    std::set<double> ids;
    read_csv<8>(config, "id,x0,y0,z0,x1,y1,z1,radius", before_read, [&](const auto& row) {
        const auto [id, x, y, z, x1, y1, z1, radius] = row;
        if (id < 0 || id > 9007199254740991.0 || std::trunc(id) != id || !ids.insert(id).second ||
            radius <= 0 || !mesh.is_position_valid(x, y, z) || !mesh.is_position_valid(x1, y1, z1) ||
            (field.options.simulate_2D && (z != 0 || z1 != 0)))
            throw std::invalid_argument("Invalid vessel segment ID, radius or position");
        if (x == x1 && y == y1 && z == z1)
            throw std::invalid_argument("Vessel segment has zero length");
        supply.segments.push_back({{x, y, z}, {x1, y1, z1}, radius});
    });
    if (supply.segments.empty())
        throw std::invalid_argument("Vascular supply needs at least one segment");

    std::set<unsigned int> substrates;
    for (const auto node : config.require("exchange").items())
    {
        const auto substrate = field.find_density_index(node.require("substrate").as_string());
        const auto blood = node.require("blood_concentration").as_double();
        const auto permeability = node.require("permeability").as_double();
        if (substrate < 0 || !substrates.insert(substrate).second || blood < 0 ||
            blood > BioFVM::largest_real || permeability <= 0)
            throw std::invalid_argument("Invalid or duplicate vessel exchange");
        supply.permeabilities.push_back({static_cast<unsigned int>(substrate), static_cast<BioFVM::real>(blood),
                                         permeability});
    }
    if (supply.permeabilities.empty())
        throw std::invalid_argument("Vascular supply requires substrate exchange");
    return supply;
}
}

std::optional<BioFVM::Vascular_Supply> configure_tissue_biology(
    Config_Node model, BioFVM::Microenvironment& field, PhysiCell_Settings& settings,
    const std::function<void(const std::filesystem::path&)>& before_read)
{
    settings.track_lineage = model.get("track_lineage").as_bool();
    settings.track_medium = model.get("track_medium").as_bool();
    if (const auto matrix = model.get("matrix"))
        load_fibers(matrix, field, before_read);
    const auto dt = settings.time_steps.diffusion;
    std::optional<BioFVM::Vascular_Supply> vascular_supply;
    if (const auto vessels = model.get("vascular_supply"))
    {
        if (settings.time_units != "min" || settings.space_units != "micron")
            throw std::invalid_argument("Vascular supply requires min and micron units");
        vascular_supply = read_vascular_supply(vessels, field, before_read);
    }

    constexpr std::array<std::string_view, 6> faces{"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"};
    std::set<std::pair<double, std::size_t>> occupied;
    auto& schedule = field.options.boundary_schedule;
    for (const auto node : model.get("boundary_schedule").items())
    {
        const auto time = node.require("time").as_double();
        const auto step = std::round(time / dt);
        const auto value = node.require("concentration").as_double();
        const auto substrate = field.find_density_index(node.require("substrate").as_string());
        const std::string_view face = node.get("face").as_string("all");
        if (time < 0 || time > settings.max_time || std::abs(time / dt - step) > 1e-7 ||
            !std::isfinite(step) || value < 0 || value > BioFVM::largest_real || substrate < 0)
            throw std::invalid_argument("Boundary changes require a valid substrate, concentration and diffusion step");
        const auto old_size = schedule.size();
        for (std::size_t i = 0; i < field.options.fixed_faces.size(); ++i)
        {
            const auto& fixed = field.options.fixed_faces[i];
            if (fixed.substrate != static_cast<unsigned int>(substrate) ||
                (face != "all" && face != faces[static_cast<unsigned int>(fixed.face)]))
                continue;
            if (!occupied.emplace(step, i).second)
                throw std::invalid_argument("Overlapping boundary changes at the same step");
            schedule.push_back({step, i, static_cast<BioFVM::real>(value)});
        }
        if (schedule.size() == old_size)
            throw std::invalid_argument("Boundary change requires an already fixed face");
    }
    std::sort(schedule.begin(), schedule.end(), [](const auto& a, const auto& b) { return a.step < b.step; });

    auto& medium = field.options.medium_schedule;
    std::set<std::pair<double, unsigned int>> occupied_medium;
    for (const auto node : model.get("medium_schedule").items())
    {
        for (const auto& [key, value] : node.members())
            if (key != "time" && key != "substrate" && key != "action" && key != "fraction" && key != "concentration")
                throw std::invalid_argument("Unknown medium schedule setting " + key);
        const auto time = node.require("time").as_double();
        const auto step = std::round(time / dt);
        const auto substrate = field.find_density_index(node.require("substrate").as_string());
        const std::string_view action_text = node.get("action").as_string("replace");
        const auto fraction = node.require("fraction").as_double();
        const auto fresh_node = node.get("concentration");
        if (time < 0 || time > settings.max_time || std::abs(time / dt - step) > 1e-7 ||
            !std::isfinite(step) || substrate < 0 || !std::isfinite(fraction) ||
            fraction < 0 || fraction > 1 || !occupied_medium.emplace(step, substrate).second)
            throw std::invalid_argument("Invalid medium schedule time, substrate, fraction or duplicate");
        BioFVM::Medium_Action action;
        BioFVM::real fresh = 0;
        if (action_text == "replace")
        {
            action = BioFVM::Medium_Action::replace;
            const auto value = fresh_node.as_double(0);
            if (!std::isfinite(value) || value < 0 || value > BioFVM::largest_real)
                throw std::invalid_argument("Medium replace concentration must be finite and nonnegative");
            fresh = static_cast<BioFVM::real>(value);
        }
        else if (action_text == "return")
        {
            if (fresh_node || fraction == 0)
                throw std::invalid_argument("Returning conditioned medium requires a positive fraction and no concentration");
            action = BioFVM::Medium_Action::return_sample;
        }
        else if (action_text == "evaporate")
        {
            action = BioFVM::Medium_Action::evaporate;
            if (fresh_node || static_cast<BioFVM::real>(fraction) >= 1)
                throw std::invalid_argument("Medium evaporation requires fraction below one and no concentration");
        }
        else
            throw std::invalid_argument(std::string("Unknown medium schedule action ") + std::string(action_text));
        medium.push_back({step, static_cast<unsigned int>(substrate), action,
                          static_cast<BioFVM::real>(fraction), fresh});
    }
    std::sort(medium.begin(), medium.end(), [](const auto& a, const auto& b) { return a.step < b.step; });

    configure_well_fluid(model.get("well_fluid"), field, settings);
    settings.dynamic_fill = field.options.fluid.enabled();
    settings.spatial_fill = field.options.fluid.spatial();
    if (settings.dynamic_fill && vascular_supply)
        throw std::invalid_argument("well_fluid cannot share a fixed vascular volume");
    if (const auto surface = model.get("plate_surface"))
    {
        for (const auto& [key, value] : surface.members())
            if (key != "stiffness_kPa" && key != "ligand_sites_per_um2" && key != "coating_disk")
                throw std::invalid_argument("Unknown plate_surface setting " + key);
        const auto read = [&](const char* key) {
            const auto x = surface.require(key).as_double();
            if (!std::isfinite(x) || x < 0 || x > BioFVM::largest_real || (x && !std::isnormal(BioFVM::real(x))))
                throw std::invalid_argument(std::string("Invalid plate_surface ") + key);
            return BioFVM::real(x);
        };
        settings.surface = {read("stiffness_kPa"), read("ligand_sites_per_um2"), true,
                            read_coating(surface.get("coating_disk"))};
    }
    settings.plate_washes = read_washes(model.get("plate_washes"), field, settings);
    if (const auto buffer_node = model.get("buffer_model"))
    {
        for (const auto& [key, value] : buffer_node.members())
            if (key != "acid_field" && key != "initial_ph" && key != "water_p_kw" &&
                key != "components" && key != "share_voxel_response")
                throw std::invalid_argument("Unknown buffer_model setting " + key);
        const auto acid = field.find_density_index(buffer_node.require("acid_field").as_string());
        if (acid < 0)
            throw std::invalid_argument("Unknown buffer_model acid_field");
        const auto initial_ph = buffer_node.require("initial_ph").as_double();
        const auto water_p_kw = buffer_node.require("water_p_kw").as_double();
        if (!std::isfinite(initial_ph) || initial_ph < 0 || initial_ph > 14 ||
            !std::isfinite(water_p_kw) || water_p_kw <= 0 || water_p_kw > BioFVM::largest_real)
            throw std::invalid_argument("Invalid buffer_model initial_ph or water_p_kw");
        auto& destination = field.options.buffer;
        destination = {};
        destination.active = true;
        destination.share_voxel_response = buffer_node.get("share_voxel_response").as_bool(false);
        destination.acid_substrate = static_cast<unsigned int>(acid);
        destination.initial_ph = initial_ph;
        destination.water_p_kw = water_p_kw;
        std::set<std::string> names;
        for (const auto node : buffer_node.require("components").items())
        {
            for (const auto& [key, value] : node.members())
                if (key != "name" && key != "kind" && key != "pka" && key != "total_mM" && key != "co2_mM")
                    throw std::invalid_argument("Unknown buffer component setting " + key);
            const std::string name = node.require("name").as_string();
            const std::string_view kind = node.get("kind").as_string("closed");
            const auto pka = node.require("pka").as_double();
            const auto total = node.get("total_mM").as_double(0);
            const auto co2 = node.get("co2_mM").as_double(0);
            if (name.empty() || !names.insert(name).second || !std::isfinite(pka) || pka <= 0 ||
                pka > BioFVM::largest_real || !std::isfinite(total) || total < 0 || total > BioFVM::largest_real ||
                !std::isfinite(co2) || co2 < 0 || co2 > BioFVM::largest_real)
                throw std::invalid_argument("Invalid buffer component name, pka or concentration");
            if (kind == "closed")
            {
                if (!(total > 0) || co2 != 0)
                    throw std::invalid_argument("Closed buffer requires positive total_mM and zero co2_mM");
            }
            else if (kind == "open_co2")
            {
                if (!(co2 > 0) || total != 0)
                    throw std::invalid_argument("Open CO2 buffer requires positive co2_mM and zero total_mM");
            }
            else
                throw std::invalid_argument("Unknown buffer component kind");
            if (destination.components.size() >= 8)
                throw std::invalid_argument("At most eight buffer components are supported");
            destination.components.push_back({pka, total, co2});
        }
        if (destination.components.empty())
            throw std::invalid_argument("At least one buffer component is required");
    }
    return vascular_supply;
}
}
