#include "io/input/model_fields.h"
#include "settings.h"
#include "physicell_api/model_generated.h"

#include <stdexcept>

namespace PhysiCell
{
void configure_schedule(const physicell_api::ModelT& root, PhysiCell_Settings& settings)
{
    const auto& overall = required(root.overall, "overall");

    settings.max_time = required(overall.max_time, "max_time");
    if (overall.has_time_units()) settings.time_units = overall.time_units;
    if (overall.has_space_units()) settings.space_units = overall.space_units;
    auto& dt = settings.time_steps;
    dt.diffusion = overall.dt_diffusion.value_or(dt.diffusion);
    dt.mechanics = overall.dt_mechanics.value_or(dt.mechanics);
    dt.phenotype = overall.dt_phenotype.value_or(dt.phenotype);

    const auto& save = or_empty(root.save);
    const auto& full = or_empty(save.full_data);
    settings.folder = save.has_folder() ? save.folder : "output";
    settings.full_save_interval = full.interval.value_or(settings.full_save_interval);
    settings.enable_full_saves = full.enabled.value_or(false);
    if (full.has_flux_columns())
        settings.flux_columns = full.flux_columns;

    // Scalar conversion has already rejected non-finite numbers.
    if (dt.diffusion <= 0 || dt.mechanics <= 0 || dt.phenotype <= 0 || settings.max_time < 0)
        throw std::invalid_argument("Invalid simulation time, step, or snapshot interval");
}
}
