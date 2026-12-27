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
 
#include "io/input/model_fields.h"
#include "settings.h"
#include "physicell_api/model_generated.h"
#include "physicell_api/run_generated.h"

#include "simulation/model/host_random.h"

#include "simulation/field/host/microenvironment.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <iostream>
#include <stdexcept>

namespace PhysiCell
{
namespace
{
static auto sheet_number(std::optional<double> node, const char* key, bool allow_zero = false)
{
    const auto value = required(node, key);
    if (value < 0 || value > BioFVM::largest_real ||
        (!(allow_zero && value == 0) && !std::isnormal(BioFVM::real(value))))
        throw std::invalid_argument(std::string("Invalid finite_voronoi.") + key);
    return BioFVM::real(value);
}

static auto sheet_fraction(std::optional<double> node, const char* key)
{
    if (required(node, key) > 1)
        throw std::invalid_argument(std::string("finite_voronoi.") + key + " cannot exceed one");
    return sheet_number(node, key, true);
}

static BioFVM::voronoi::parameters read_sheet(const physicell_api::FiniteVoronoiT& node)
{
    const auto edge = node.edge_propulsion_fraction ? sheet_fraction(node.edge_propulsion_fraction, "edge_propulsion_fraction") : BioFVM::real(0);
    const auto drag = node.normal_drag_pn_min_per_um ? sheet_number(node.normal_drag_pn_min_per_um, "normal_drag_pn_min_per_um", true) : BioFVM::real(0);
    BioFVM::voronoi::fiber_parameters fibers{};
    if (const auto& f = node.basal_fibers)
    {
        fibers = {sheet_number(f->half_area_um2, "half_area_um2"), sheet_number(f->area_hill, "area_hill"),
                  sheet_fraction(f->basal_fraction, "basal_fraction"), sheet_fraction(f->polar_fraction, "polar_fraction"),
                  sheet_fraction(f->aligned_fraction, "aligned_fraction"),
                  f->edge_band_um ? sheet_number(f->edge_band_um, "basal_fibers.edge_band_um") : BioFVM::real(0),
                  f->edge_force_limit_pn_per_um ?
                      sheet_number(f->edge_force_limit_pn_per_um, "basal_fibers.edge_force_limit_pn_per_um") : BioFVM::real(0)};
        if (const auto& g = f->shape_guidance)
            fibers.shape_guidance = {sheet_number(g->half_area_um2, "basal_fibers.shape_guidance.half_area_um2"),
                                     sheet_number(g->area_hill, "basal_fibers.shape_guidance.area_hill"),
                                     sheet_number(g->edge_weight.value_or(0), "basal_fibers.shape_guidance.edge_weight", true)};
        if (const auto& sites = f->traction_sites)
        {
            const auto count = required(sites->isotropic_pairs, "basal_fibers.traction_sites.isotropic_pairs");
            if (count < 2 || count >= std::numeric_limits<int>::max() / 8)
                throw std::invalid_argument("Invalid finite_voronoi.basal_fibers.traction_sites.isotropic_pairs");
            const auto reach = sheet_number(sites->reach_fraction, "basal_fibers.traction_sites.reach_fraction");
            if (*sites->reach_fraction > 1)
                throw std::invalid_argument("finite_voronoi.basal_fibers.traction_sites.reach_fraction cannot exceed one");
            fibers.traction_sites = {count, reach};
        }
    }
    const auto tension = node.area_tension_pn_per_um ? sheet_number(node.area_tension_pn_per_um, "area_tension_pn_per_um", true) : BioFVM::real(0);
    BioFVM::voronoi::anchorage_parameters anchor{};
    const auto substrate_drag = sheet_number(node.drag_pn_min_per_um, "drag_pn_min_per_um");
    if (const auto& a = node.anchorage)
    {
        anchor = {sheet_number(a->half_area_um2, "half_area_um2"), sheet_number(a->area_hill, "area_hill"),
                  sheet_number(a->crowded_drag_ratio, "crowded_drag_ratio", true), sheet_number(a->edge_drag_ratio, "edge_drag_ratio", true)};
        if ((1. + anchor.crowded_drag_ratio) * (1. + anchor.edge_drag_ratio) * substrate_drag > BioFVM::largest_real)
            throw std::invalid_argument("finite_voronoi.anchorage drag is out of range");
    }
    BioFVM::voronoi::crowding_tension_parameters crowding_tension{};
    if (const auto& c = node.crowding_tension)
    {
        crowding_tension = {sheet_number(c->half_area_um2, "half_area_um2"),
                            sheet_number(c->area_hill, "area_hill"),
                            sheet_number(c->maximum_pn_per_um, "maximum_pn_per_um", true)};
    }
    BioFVM::voronoi::neighbor_alignment_parameters alignment{};
    if (const auto& a = node.neighbor_alignment)
    {
        alignment = {sheet_number(a->radius_um, "neighbor_alignment.radius_um"),
                     sheet_number(a->rate_per_min, "neighbor_alignment.rate_per_min", true)};
    }
    BioFVM::voronoi::free_edge_tension_parameters boundary{};
    if (const auto& f = node.free_edge_tension)
    {
        boundary = {sheet_number(f->tension_pn, "free_edge_tension.tension_pn", true),
                    sheet_number(f->junction_force_limit_pn, "free_edge_tension.junction_force_limit_pn")};
    }
    return {sheet_number(node.radius_um, "radius_um"), sheet_number(node.preferred_height_um, "preferred_height_um"),
            sheet_number(node.area_modulus_pn_per_um3, "area_modulus_pn_per_um3", true),
            sheet_number(node.perimeter_modulus_pn_per_um, "perimeter_modulus_pn_per_um", true), sheet_number(node.preferred_shape_index, "preferred_shape_index"),
            substrate_drag, sheet_number(node.alignment_per_min, "alignment_per_min", true),
            edge, drag, fibers, tension, anchor, crowding_tension, alignment,
            sheet_number(node.edge_alignment_per_min.value_or(0), "edge_alignment_per_min", true),
            sheet_number(node.velocity_alignment_per_min.value_or(0), "velocity_alignment_per_min", true),
            sheet_number(node.nuclear_repulsion_pn.value_or(0), "nuclear_repulsion_pn", true), boundary};
}

// Experiment metadata is validated without changing simulation settings.
void validate_parameters(const physicell_api::ModelT& root)
{
    for (const auto& entry : root.parameters)
    {
        const auto& name = entry->key;
        const auto& value = *entry->value;
        const auto choices = value.integer.has_value() + value.number.has_value() +
                             value.flag.has_value() + value.has_text();
        if (choices != 1)
            throw std::invalid_argument("parameters." + name + " requires one of integer, number, flag, or text");
    }
}

void configure_options(const physicell_api::OptionsT* options, PhysiCell_Settings& settings, Host_Random& random)
{
    if (!options)
        return;

    const auto width = checked_integer(options->gpu_mechanics_bin_width.value_or(10));
    if (width != 10 && width != 15 && width != 30)
        throw std::invalid_argument("options.gpu_mechanics_bin_width must be 10, 15, or 30");
    settings.gpu_mechanics_bin_width = static_cast<unsigned int>(width);
    if (const auto degree = options->gpu_spring_degree)
    {
        const int value = checked_integer(*degree);
        if (value <= 0)
            throw std::invalid_argument("options.gpu_spring_degree must be positive");
        settings.gpu_spring_degree = static_cast<unsigned int>(value);
    }
    settings.disable_automated_spring_adhesions = !options->automated_spring_adhesions.value_or(true);
    if (settings.disable_automated_spring_adhesions)
        std::cout << "Disabling automated spring adhesions and detachments!\n";

    if (options->clock_seed.value_or(false))
    {
        if (options->seed)
            throw std::invalid_argument("options.seed and clock_seed: true are mutually exclusive");
        std::cout << "Using system clock for random seed\n";
        random.set_seed(static_cast<unsigned int>(std::chrono::system_clock::now().time_since_epoch().count()));
    }
    else if (options->seed)
        random.set_seed(*options->seed);
}

void configure_domain(const physicell_api::DomainT& domain, BioFVM::Microenvironment_Options& field)
{
    const auto bounds = [](const std::vector<double>& range, std::string_view axis) {
        if (range.size() != 2 || !std::isfinite(range[0]) || !std::isfinite(range[1]) || range[1] <= range[0])
            throw std::invalid_argument("Domain " + std::string(axis) + " requires two finite ordered coordinates");
        return range;
    };
    field.X_range = bounds(domain.x, "x");
    field.Y_range = bounds(domain.y, "y");
    field.dx = field.dy = required(domain.spacing, "domain.spacing");
    field.simulate_2D = !domain.has_z();
    if (field.simulate_2D)
    {
        field.dz = required(domain.thickness, "domain.thickness");
        field.Z_range = {-0.5 * field.dz, 0.5 * field.dz};
    }
    else
    {
        if (domain.thickness)
            throw std::invalid_argument("Domain thickness is only valid for planar simulation");
        field.dz = field.dx;
        field.Z_range = bounds(domain.z, "z");
    }
    if (!(field.dx > 0) || !(field.dz > 0))
        throw std::invalid_argument("Domain spacing and thickness must be positive");
}

void configure_microenvironment(const physicell_api::ModelT& root, BioFVM::Microenvironment& field)
{
    auto& options = field.options;
    const auto& substrates = root.substrates;
    if (substrates.empty())
        throw std::invalid_argument("substrates must contain at least one substrate");

    constexpr std::array<std::string_view, 6> faces{"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"};
    options.initial_condition_vector.clear();
    options.fixed_faces.clear();
    for (const auto& substrate : substrates)
    {
        const auto& name = substrate->name;
        const std::string units = substrate->units.empty() ? "dimensionless" : substrate->units;
        if (options.initial_condition_vector.empty())
            field.set_density(0, name, units);
        else
            field.add_density(name, units);
        field.diffusion_coefficients.back() = substrate->diffusion_coefficient.value_or(0);
        field.decay_rates.back() = substrate->decay_rate.value_or(0);
        options.initial_condition_vector.push_back(substrate->initial_condition.value_or(0));

        const auto& boundary = or_empty(substrate->boundary);
        const auto default_value = boundary.value.value_or(0);
        std::array<bool, faces.size()> enabled;
        std::array<double, faces.size()> values;
        enabled.fill(boundary.enabled.value_or(false));
        values.fill(default_value);
        for (const auto& override : substrate->faces)
        {
            const std::string_view id = override->face;
            const auto found = std::find(faces.begin(), faces.end(), id);
            if (found == faces.end())
                throw std::invalid_argument("Unknown fixed field face: " + std::string(id));
            const auto face = found - faces.begin();
            enabled[face] = override->enabled.value_or(false);
            values[face] = override->value.value_or(default_value);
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

    const auto& field_options = or_empty(root.field_options);
    const auto& nodes = or_empty(field_options.dirichlet_nodes);
    if (nodes.enabled.value_or(!nodes.filename.empty()))
        throw std::invalid_argument("Resident CUDA does not support fixed interior field nodes");
    options.track_internalized_substrates_in_each_agent =
        field_options.track_internalized_substrates.value_or(false);

    const auto& initial = or_empty(field_options.initial_condition);
    if (initial.enabled.value_or(!initial.filename.empty()))
    {
        const std::string_view format = initial.type;
        if (format != "matlab" && format != "csv")
            throw std::invalid_argument("Unsupported initial field format " + std::string(format));
        options.initial_field_file = BioFVM::Initial_Field_File{
            format == "matlab" ? BioFVM::Initial_Field_Format::matlab : BioFVM::Initial_Field_Format::csv,
            initial.filename
        };
    }
}
} // namespace

void configure_run(const physicell_api::ModelT& root, PhysiCell_Settings& settings,
                   BioFVM::Microenvironment& field, Host_Random& random)
{
    configure_schedule(root, settings);
    configure_options(root.options.get(), settings, random);
    configure_domain(required(root.domain, "domain"), field.options);
    if (const auto& sheet = root.finite_voronoi)
    {
        if (!field.options.simulate_2D || settings.gpu_mechanics_bin_width == 30 ||
            settings.time_units != "min" || (settings.space_units != "micron" && settings.space_units != "um" &&
                                             settings.space_units != "µm"))
            throw std::invalid_argument("finite_voronoi requires 2D, minutes, microns and 10 or 15 micron bins");
        settings.sheet = read_sheet(*sheet);
        if ((settings.sheet.edge_propulsion_fraction > 0 || settings.sheet.basal_fibers.half_area_um2 > 0) &&
            !root.plate_surface)
            throw std::invalid_argument("finite_voronoi active forces require plate_surface and spreading traction");
    }
    if (or_empty(root.well_fluid).geometry)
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
    if (const auto layers = or_empty(root.well_fluid).layers)
    {
        const auto n = checked_integer(*layers);
        if (!field.options.simulate_2D || n < 1) throw std::invalid_argument("well_fluid layers require a planar well and positive count");
        field.options.fluid.layers = static_cast<unsigned int>(n);
        if (n > 1)
        {
            field.options.Z_range = {0, field.options.dz};
            field.options.dz /= n;
        }
    }
    configure_microenvironment(root, field);
    validate_parameters(root);
    const auto cells_per_type = or_empty(root.initial).random_per_type.value_or(0);
    if (!std::in_range<std::size_t>(cells_per_type))
        throw std::invalid_argument("initial.random_per_type exceeds the supported population range");
    settings.cells_per_type = static_cast<std::size_t>(cells_per_type);
}

} // namespace PhysiCell
