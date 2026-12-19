#include "metabolism.h"
#include "cell_model/cell_definitions.h"
#include "engine/run_settings.h"
#include "field/microenvironment.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace PhysiCell
{
using BioFVM::real;

static double concentration_scale(const std::string& units, const std::string& name)
{
    // One fmol in one cubic micron is 1 M.
    if (units == "mM")
        return 1e3;
    if (units == "uM" || units == "µM" || units == "μM")
        return 1e6;
    throw std::invalid_argument("Metabolic substrate " + name + " requires units of mM or uM");
}

static real positive_value(double value, const std::string& name)
{
    if (!(value > 0 && value <= BioFVM::largest_real) || !std::isnormal(real(value)))
        throw std::invalid_argument("Metabolic value for " + name + " is outside the selected precision");
    return real(value);
}

BioFVM::metabolic_program pack_metabolism(const Cell_Definitions& definitions, const BioFVM::Microenvironment& field,
                                         const PhysiCell_Settings& settings)
{
    BioFVM::metabolic_program program;
    for (unsigned int s = 0; s < field.number_of_densities(); ++s)
    {
        if (std::none_of(definitions.ordered.begin(), definitions.ordered.end(), [s](const auto& cell) {
                return cell->phenotype.metabolic_uptake.contains(s);
            }))
            continue;
        if (settings.time_units != "min" || (settings.space_units != "micron" && settings.space_units != "µm" &&
                                            settings.space_units != "um" && settings.space_units != "μm"))
            throw std::invalid_argument("Metabolism requires time_units min and space_units micron");
        const auto& name = field.density_names[s];
        const auto scale = concentration_scale(field.density_units[s], name);
        const std::size_t count = field.has_spatial_initial_field() ? field.number_of_voxels() : 1;
        const auto initial = field.initial_concentrations().subspan(s * count, count);
        if (std::any_of(initial.begin(), initial.end(), [](real c) { return c < 0; }))
            throw std::invalid_argument("Negative initial concentration for metabolic substrate " + name);
        const auto label = "metabolic_uptake_" + name;
        const auto per_fmol = positive_value(scale / field.mesh.dV, name);
        positive_value(per_fmol * settings.time_steps.diffusion, name);
        program.nutrients.push_back({s, per_fmol});
        for (const auto& cell : definitions.ordered)
        {
            const auto& custom = cell->custom_data;
            if (custom.find_variable_index(label) >= 0 || custom.find_vector_variable_index(label) >= 0)
                throw std::invalid_argument("Metabolic output conflicts with custom data: " + label);
            const auto& rates = cell->phenotype.metabolic_uptake;
            auto& packed = program.kinetics.emplace_back();
            if (const auto it = rates.find(s); it != rates.end())
                packed = {positive_value(it->second.max_rate, name), positive_value(it->second.half_saturation, name)};
        }
    }
    return program;
}
}
