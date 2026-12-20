#include "tissue_biology.h"
#include "yaml_config.h"
#include "engine/run_settings.h"
#include "field/microenvironment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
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

void load_vessels(Config_Node config, BioFVM::Microenvironment& field, double dt, const auto& before_read)
{
    const auto& mesh = field.mesh;
    const auto& bounds = mesh.bounding_box;
    const std::array spacing{mesh.dx, mesh.dy, mesh.dz};
    const std::array dimensions{mesh.x_coordinates.size(), mesh.y_coordinates.size(), mesh.z_coordinates.size()};
    std::map<unsigned int, double> area;
    std::set<double> ids;
    read_csv<8>(config, "id,x0,y0,z0,x1,y1,z1,radius", before_read, [&](const auto& row) {
        const auto [id, x, y, z, x1, y1, z1, radius] = row;
        if (id < 0 || id > 9007199254740991.0 || std::trunc(id) != id || !ids.insert(id).second ||
            radius <= 0 || !mesh.is_position_valid(x, y, z) || !mesh.is_position_valid(x1, y1, z1) ||
            (field.options.simulate_2D && (z != 0 || z1 != 0)))
            throw std::invalid_argument("Invalid vessel segment ID, radius or position");
        const std::array start{x, y, z};
        const std::array delta{x1 - x, y1 - y, z1 - z};
        const auto length = std::hypot(delta[0], delta[1], delta[2]);
        if (!(length > 0))
            throw std::invalid_argument("Vessel segment has zero length");
        std::vector<double> cuts{0, 1};
        for (int axis = 0; axis < 3; ++axis)
            if (delta[axis] != 0)
            {
                const auto lo = std::min(start[axis], start[axis] + delta[axis]);
                const auto hi = std::max(start[axis], start[axis] + delta[axis]);
                const auto first = static_cast<std::size_t>(std::max(0.0, std::floor((lo - bounds[axis]) / spacing[axis]))) + 1;
                for (auto i = first; i < dimensions[axis]; ++i)
                {
                    const auto plane = bounds[axis] + i * spacing[axis];
                    if (plane >= hi)
                        break;
                    cuts.push_back((plane - start[axis]) / delta[axis]);
                }
            }
        std::sort(cuts.begin(), cuts.end());
        for (std::size_t i = 1; i < cuts.size(); ++i)
        {
            if (cuts[i] - cuts[i - 1] < 1e-14)
                continue;
            const auto mid = (cuts[i] + cuts[i - 1]) * .5;
            const auto voxel = mesh.nearest_voxel_index(x + mid * delta[0], y + mid * delta[1], z + mid * delta[2]);
            area[voxel] += 2 * std::acos(-1.0) * radius * length * (cuts[i] - cuts[i - 1]);
        }
    });
    if (area.empty())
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
        for (const auto& [voxel, surface] : area)
        {
            const std::array<std::size_t, 3> index{
                voxel % dimensions[0], voxel / dimensions[0] % dimensions[1], voxel / dimensions[0] / dimensions[1]};
            for (const auto& fixed : field.options.fixed_faces)
            {
                const auto face = static_cast<unsigned int>(fixed.face);
                if (fixed.substrate == static_cast<unsigned int>(substrate) &&
                    index[face / 2] == (face % 2 ? dimensions[face / 2] - 1 : 0))
                    throw std::invalid_argument("Vessel exchange overlaps a fixed face for the same substrate");
            }
            const auto fraction = -std::expm1(-permeability * surface * dt / mesh.dV);
            if (!std::isfinite(surface) || !std::isfinite(fraction) || fraction <= 0)
                throw std::invalid_argument("Invalid vessel transfer coefficient");
            field.options.vessels.push_back({static_cast<std::size_t>(substrate) * mesh.voxel_count() + voxel,
                                            static_cast<BioFVM::real>(blood), static_cast<BioFVM::real>(fraction)});
        }
    }
    if (substrates.empty())
        throw std::invalid_argument("Vascular supply requires substrate exchange");
}
}

void configure_tissue_biology(Config_Node model, BioFVM::Microenvironment& field, PhysiCell_Settings& settings,
                              const std::function<void(const std::filesystem::path&)>& before_read)
{
    settings.track_lineage = model.get("track_lineage").as_bool();
    if (const auto matrix = model.get("matrix"))
        load_fibers(matrix, field, before_read);
    const auto dt = settings.time_steps.diffusion;
    if (const auto vessels = model.get("vascular_supply"))
    {
        if (settings.time_units != "min" || settings.space_units != "micron")
            throw std::invalid_argument("Vascular supply requires min and micron units");
        load_vessels(vessels, field, dt, before_read);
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
}
}
