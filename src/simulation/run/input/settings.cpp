/*
###############################################################################
# If you use PhysiCell in your project, please cite PhysiCell and the version #
# number, such as below:                                                      #
#                                                                             #
# We implemented and solved the model using PhysiCell (Version x.y.z) [1].    #
#                                                                             #
# [1] A Ghaffarizadeh, R Heiland, SH Friedman, SM Mumenthaler, and P Macklin, #
#     PhysiCell: an Open Source Physics-Based Cell Simulator for Multicellu-  #
#     lar Systems, PLoS Comput. Biol. 14(2): e1005991, 2018                   #
#     DOI: 10.1371/journal.pcbi.1005991                                       #
#                                                                             #
# See VERSION.txt or call get_PhysiCell_version() to get the current version  #
#     x.y.z. Call display_citations() to get detailed information on all cite-#
#     able software used in your PhysiCell application.                       #
#                                                                             #
# Because PhysiCell extensively uses BioFVM, we suggest you also cite BioFVM  #
#     as below:                                                               #
#                                                                             #
# We implemented and solved the model using PhysiCell (Version x.y.z) [1],    #
# with BioFVM [2] to solve the transport equations.                           #
#                                                                             #
# [1] A Ghaffarizadeh, R Heiland, SH Friedman, SM Mumenthaler, and P Macklin, #
#     PhysiCell: an Open Source Physics-Based Cell Simulator for Multicellu-  #
#     lar Systems, PLoS Comput. Biol. 14(2): e1005991, 2018                   #
#     DOI: 10.1371/journal.pcbi.1005991                                       #
#                                                                             #
# [2] A Ghaffarizadeh, SH Friedman, and P Macklin, BioFVM: an efficient para- #
#     llelized diffusive transport solver for 3-D biological simulations,     #
#     Bioinformatics 32(8): 1256-8, 2016. DOI: 10.1093/bioinformatics/btv730  #
#                                                                             #
###############################################################################
#                                                                             #
# BSD 3-Clause License (see https://opensource.org/licenses/BSD-3-Clause)     #
#                                                                             #
# Copyright (c) 2015-2025, Paul Macklin and the PhysiCell Project             #
# All rights reserved.                                                        #
#                                                                             #
# Redistribution and use in source and binary forms, with or without          #
# modification, are permitted provided that the following conditions are met: #
#                                                                             #
# 1. Redistributions of source code must retain the above copyright notice,   #
# this list of conditions and the following disclaimer.                       #
#                                                                             #
# 2. Redistributions in binary form must reproduce the above copyright        #
# notice, this list of conditions and the following disclaimer in the         #
# documentation and/or other materials provided with the distribution.        #
#                                                                             #
# 3. Neither the name of the copyright holder nor the names of its            #
# contributors may be used to endorse or promote products derived from this   #
# software without specific prior written permission.                         #
#                                                                             #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" #
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE   #
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE  #
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE   #
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR         #
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF        #
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS    #
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN     #
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)     #
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE  #
# POSSIBILITY OF SUCH DAMAGE.                                                 #
#                                                                             #
###############################################################################
*/
 
#include "settings.h"
#include "io/input/model_fields.h"

#include "simulation/population/setup/host_random.h"
#include "io/input/yaml_config.h"

#include "simulation/field/host/microenvironment.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <limits>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>

namespace PhysiCell
{
namespace
{
// Extra parameters still undergo type checking and appear in the run log.
// Only the initial population and legacy seed override have engine readers.
void check_model_keys(Config_Node node, std::span<const std::string_view> allowed, std::string_view path)
{
    for (const auto& [key, value] : node.members())
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
            throw std::invalid_argument(std::string(path) + ": unknown setting " + key);
}

static auto sheet_number(Config_Node node, const char* key, bool allow_zero = false)
{
    const auto value = node.require(key).as_double();
    if (value < 0 || value > BioFVM::largest_real ||
        (!(allow_zero && value == 0) && !std::isnormal(BioFVM::real(value))))
        throw std::invalid_argument(std::string("Invalid finite_voronoi.") + key);
    return BioFVM::real(value);
}

static auto sheet_fraction(Config_Node node, const char* key)
{
    if (node.require(key).as_double() > 1)
        throw std::invalid_argument(std::string("finite_voronoi.") + key + " cannot exceed one");
    return sheet_number(node, key, true);
}

static BioFVM::voronoi::parameters read_sheet(Config_Node node)
{
    check_model_keys(node, model_fields::finiteVoronoi, "finite_voronoi");
    const auto read = [&](const char* key, bool allow_zero = false) {
        return sheet_number(node, key, allow_zero);
    };
    const auto edge = node.get("edge_propulsion_fraction") ? sheet_fraction(node, "edge_propulsion_fraction") : BioFVM::real(0);
    const auto drag = node.get("normal_drag_pN_min_per_um") ? read("normal_drag_pN_min_per_um", true) : BioFVM::real(0);
    BioFVM::voronoi::fiber_parameters fibers{};
    if (const auto f = node.get("basal_fibers"))
    {
        check_model_keys(f, model_fields::basalFibers, "finite_voronoi.basal_fibers");
        fibers = {sheet_number(f, "half_area_um2"), sheet_number(f, "area_hill"),
                  sheet_fraction(f, "basal_fraction"), sheet_fraction(f, "polar_fraction"),
                  sheet_fraction(f, "aligned_fraction")};
    }
    const auto tension = node.get("area_tension_pN_per_um") ? read("area_tension_pN_per_um", true) : BioFVM::real(0);
    BioFVM::voronoi::anchorage_parameters anchor{};
    const auto substrate_drag = read("drag_pN_min_per_um");
    if (const auto a = node.get("anchorage"))
    {
        check_model_keys(a, model_fields::sheetAnchorage, "finite_voronoi.anchorage");
        anchor = {sheet_number(a, "half_area_um2"), sheet_number(a, "area_hill"),
                  sheet_number(a, "crowded_drag_ratio", true), sheet_number(a, "edge_drag_ratio", true)};
        if ((1. + anchor.crowded_drag_ratio) * (1. + anchor.edge_drag_ratio) * substrate_drag > BioFVM::largest_real)
            throw std::invalid_argument("finite_voronoi.anchorage drag is out of range");
    }
    return {read("radius_um"), read("preferred_height_um"), read("area_modulus_pN_per_um3", true),
            read("perimeter_modulus_pN_per_um", true), read("preferred_shape_index"),
            substrate_drag, read("alignment_per_min", true), edge, drag, fibers, tension, anchor};
}

std::size_t read_user_parameters(Config_Node root, Host_Random& random)
{
    std::optional<std::size_t> count;
    std::optional<int> seed;
    std::ostringstream booleans, integers, numbers, strings;
    for (const auto& [name, node] : root.get("user_parameters").members())
    {
        const std::string_view type = node.get("type").as_string();
        const std::string_view units = node.get("units").as_string();
        const auto value = node.get("value");
        const auto log = [&](std::ostream& stream, const auto& data) {
            stream << name << ": " << data << " [" << (units.empty() ? "dimensionless" : units) << "]\n";
        };
        if (type == "int")
        {
            if (name == "number_of_cells")
            {
                const auto number = value.as_size();
                count = number;
                log(integers, number);
            }
            else if (name == "random_seed")
            {
                seed = value.as_int();
                log(integers, *seed);
            }
            else
                log(integers, value.as_int());
        }
        else if (type == "bool")
            log(booleans, value.as_bool());
        else if (type == "string")
            log(strings, value.as_string());
        else
            log(numbers, value.as_double());
    }
    std::cout << "User parameters in YAML config file: \n"
              << "Bool parameters:: \n" << booleans.str() << '\n'
              << "Int parameters:: \n" << integers.str() << '\n'
              << "Double parameters:: \n" << numbers.str() << '\n'
              << "String parameters:: \n" << strings.str() << "\n\n";
    if (!count)
        throw std::invalid_argument("Unknown parameter number_of_cells");
    if (seed)
        random.set_seed(static_cast<unsigned int>(*seed));
    return *count;
}

void configure_options(Config_Node options, PhysiCell_Settings& settings, Host_Random& random)
{
    if (!options)
        return;
    check_model_keys(options, model_fields::options, "options");
    if (const auto layout = options.get("gpu_mechanics_work"); layout &&
        std::string_view(layout.as_string()) != "spatial")
        throw std::invalid_argument("Mechanics layout is automatic. Remove options.gpu_mechanics_work.");
    const auto width = options.get("gpu_mechanics_bin_width").as_int(10);
    if (width != 10 && width != 15 && width != 30)
        throw std::invalid_argument("options.gpu_mechanics_bin_width must be 10, 15, or 30");
    settings.gpu_mechanics_bin_width = static_cast<unsigned int>(width);
    if (const auto degree = options.get("gpu_spring_degree"))
    {
        const int value = degree.as_int();
        if (value <= 0)
            throw std::invalid_argument("options.gpu_spring_degree must be positive");
        settings.gpu_spring_degree = static_cast<unsigned int>(value);
    }
    if (options.get("legacy_random_points_on_sphere_in_divide").as_bool())
        throw std::invalid_argument("Legacy random division orientation is unsupported in resident CUDA mode");
    settings.disable_automated_spring_adhesions = options.get("disable_automated_spring_adhesions").as_bool();
    if (settings.disable_automated_spring_adhesions)
        std::cout << "Disabling automated spring adhesions and detachments!\n";

    const std::string_view text = options.get("random_seed").as_string();
    if (text.empty() || text == "random" || text == "system_clock")
    {
        std::cout << "Using system clock for random seed\n";
        random.set_seed(static_cast<unsigned int>(std::chrono::system_clock::now().time_since_epoch().count()));
        return;
    }
    unsigned int seed{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), seed);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("options.random_seed must be a nonnegative integer or random");
    random.set_seed(seed);
}

void configure_domain(Config_Node domain, BioFVM::Microenvironment_Options& field)
{
    check_model_keys(domain, model_fields::domain, "domain");
    field.X_range = {domain.require("x_min").as_double(), domain.require("x_max").as_double()};
    field.Y_range = {domain.require("y_min").as_double(), domain.require("y_max").as_double()};
    field.Z_range = {domain.require("z_min").as_double(), domain.require("z_max").as_double()};
    field.dx = domain.require("dx").as_double();
    field.dy = domain.require("dy").as_double();
    field.dz = domain.require("dz").as_double();
    field.simulate_2D = domain.get("use_2D").as_bool();
    if (field.simulate_2D)
        field.Z_range = {-0.5 * field.dz, 0.5 * field.dz};
    if (field.dx <= 0 || field.dy <= 0 || field.dz <= 0 ||
        field.X_range[1] <= field.X_range[0] || field.Y_range[1] <= field.Y_range[0] ||
        field.Z_range[1] <= field.Z_range[0])
        throw std::invalid_argument("Domain spacing must be positive and each maximum must exceed its minimum");
    if (field.simulate_2D && field.dx != field.dy)
        throw std::invalid_argument("Planar diffusion requires equal dx and dy");
    if (!field.simulate_2D && (field.dx != field.dy || field.dy != field.dz))
        throw std::invalid_argument("3D diffusion requires equal dx, dy, and dz");
}

void configure_microenvironment(Config_Node root, BioFVM::Microenvironment& field)
{
    const auto model = root.get("microenvironment_setup");
    if (!model)
        throw std::invalid_argument("Model configuration requires microenvironment_setup");
    check_model_keys(model, model_fields::microenvironment, "microenvironment_setup");

    auto& options = field.options;
    const auto substrates = model.get("substrates").items();
    if (substrates.empty())
        throw std::invalid_argument("microenvironment_setup.substrates must contain at least one substrate");

    constexpr std::array<std::string_view, 6> faces{"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"};
    options.initial_condition_vector.clear();
    options.fixed_faces.clear();
    for (const auto substrate : substrates)
    {
        check_model_keys(substrate, model_fields::substrate, "microenvironment_setup.substrates");
        const auto name = substrate.get("name").as_string();
        const auto units = substrate.get("units").as_string();
        if (options.initial_condition_vector.empty())
            field.set_density(0, name, units);
        else
            field.add_density(name, units);
        const auto physical = substrate.get("physical_parameter_set");
        check_model_keys(physical, model_fields::physical, "substrates.physical_parameter_set");
        field.diffusion_coefficients.back() = physical.get("diffusion_coefficient").as_double();
        field.decay_rates.back() = physical.get("decay_rate").as_double();
        options.initial_condition_vector.push_back(substrate.get("initial_condition").as_double());

        const auto boundary = substrate.get("Dirichlet_boundary_condition");
        check_model_keys(boundary, model_fields::fixedBoundary, "substrates.Dirichlet_boundary_condition");
        const auto default_value = boundary.get("value").as_double();
        std::array<bool, faces.size()> enabled;
        std::array<double, faces.size()> values;
        enabled.fill(boundary.get("enabled").as_bool());
        values.fill(default_value);
        for (const auto override : substrate.get("Dirichlet_options").items())
        {
            check_model_keys(override, model_fields::fixedBoundary, "substrates.Dirichlet_options");
            const std::string_view id = override.get("ID").as_string();
            const auto found = std::find(faces.begin(), faces.end(), id);
            if (found == faces.end())
                throw std::invalid_argument("Unknown fixed field face: " + std::string(id));
            const auto face = found - faces.begin();
            enabled[face] = override.get("enabled").as_bool();
            values[face] = override.get("value").as_double(default_value);
        }
        const auto face_count = options.simulate_2D ? std::size_t{4} : faces.size();
        for (std::size_t face = 0; face < face_count; ++face)
            if (enabled[face])
            {
                if (values[face] < 0 || values[face] > BioFVM::largest_real)
                    throw std::invalid_argument("Fixed field concentration is outside the supported range");
                options.fixed_faces.push_back({field.number_of_densities() - 1,
                    static_cast<BioFVM::Field_Face>(face), static_cast<BioFVM::real>(values[face])});
            }
    }

    const auto field_options = model.get("options");
    check_model_keys(field_options, model_fields::fieldOptions, "microenvironment_setup.options");
    if (field_options.get("dirichlet_nodes").get("enabled").as_bool())
        throw std::invalid_argument("Resident CUDA does not support fixed interior field nodes");
    options.track_internalized_substrates_in_each_agent =
        field_options.get("track_internalized_substrates_in_each_agent").as_bool();

    const auto initial = field_options.get("initial_condition");
    if (initial.get("enabled").as_bool())
    {
        const std::string_view format = initial.get("type").as_string();
        if (format != "matlab" && format != "csv" && format != "CSV")
            throw std::invalid_argument("Unsupported initial field format " + std::string(format));
        options.initial_field_file = BioFVM::Initial_Field_File{
            format == "matlab" ? BioFVM::Initial_Field_Format::matlab : BioFVM::Initial_Field_Format::csv,
            initial.get("filename").as_string()
        };
    }
}
} // namespace

void configure_run(Config_Node root, PhysiCell_Settings& settings,
                   BioFVM::Microenvironment& field, Host_Random& random)
{
    check_model_keys(root, model_fields::settings, "model");
    const auto overall = root.require("overall");
    check_model_keys(overall, model_fields::overall, "overall");
    settings.max_time = overall.require("max_time").as_double();
    settings.time_units = overall.get("time_units").as_string();
    settings.space_units = overall.get("space_units").as_string();
    auto& dt = settings.time_steps;
    dt.diffusion = overall.get("dt_diffusion").as_double(dt.diffusion);
    dt.mechanics = overall.get("dt_mechanics").as_double(dt.mechanics);
    dt.phenotype = overall.get("dt_phenotype").as_double(dt.phenotype);

    const auto save = root.get("save");
    const auto full = save.get("full_data");
    check_model_keys(save, model_fields::save, "save");
    check_model_keys(full, model_fields::fullData, "save.full_data");
    settings.folder = save.get("folder").as_string("output");
    settings.full_save_interval = full.get("interval").as_double(settings.full_save_interval);
    settings.enable_full_saves = full.get("enable").as_bool();

    if (const auto columns = full.get("flux_columns"))
    {
        auto& names = settings.flux_columns.emplace();
        for (const auto entry : columns.items())
            names.emplace_back(entry.as_string());
    }

    configure_options(root.get("options"), settings, random);
    configure_domain(root.require("domain"), field.options);
    if (const auto sheet = root.get("finite_voronoi"))
    {
        if (!field.options.simulate_2D || settings.gpu_mechanics_bin_width == 30 ||
            settings.time_units != "min" || (settings.space_units != "micron" && settings.space_units != "um" &&
                                             settings.space_units != "µm"))
            throw std::invalid_argument("finite_voronoi requires 2D, minutes, microns and 10 or 15 micron bins");
        settings.sheet = read_sheet(sheet);
        if ((settings.sheet.edge_propulsion_fraction > 0 || settings.sheet.basal_fibers.half_area_um2 > 0) &&
            !root.get("plate_surface"))
            throw std::invalid_argument("finite_voronoi active forces require plate_surface and spreading traction");
    }
    if (root.get("well_fluid").get("geometry"))
    {
        // A shaped well requires whole pixels. Keep the existing Cartesian
        // ceiling from adding a dry row when a width rounds up by one ulp.
        const auto pitch = field.options.dx;
        for (const auto* axis : {&field.options.X_range, &field.options.Y_range})
        {
            const auto width = axis->back() - axis->front();
            const auto n = std::round(width / pitch);
            if (!(n > 0) || std::abs(width - n * pitch) > pitch * 1e-8)
                throw std::invalid_argument("Well geometry needs whole lateral voxels");
            if (width / field.options.dx > n)
                field.options.dx = std::nextafter(width / n, std::numeric_limits<double>::infinity());
        }
        field.options.dy = field.options.dx;
    }
    if (const auto layers = root.get("well_fluid").get("layers"))
    {
        const auto n = layers.as_int();
        if (!field.options.simulate_2D || n < 1) throw std::invalid_argument("well_fluid layers require a planar well and positive count");
        field.options.fluid.layers = static_cast<unsigned int>(n);
        if (n > 1)
        {
            field.options.Z_range = {0, field.options.dz};
            field.options.dz /= n;
        }
    }
    configure_microenvironment(root, field);
    settings.cells_per_type = read_user_parameters(root, random);

    // Scalar conversion has already rejected non-finite numbers.
    if (dt.diffusion <= 0 || dt.mechanics <= 0 || dt.phenotype <= 0 || settings.max_time < 0)
        throw std::invalid_argument("Invalid simulation time, step, or snapshot interval");
}

} // namespace PhysiCell
